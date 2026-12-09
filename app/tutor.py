"""ИИ-репетитор: промпт -> модель -> JSON-ответ.

Бэкенды (переменная окружения TUTOR_BACKEND):
  rule      — шаблонный ответ без модели; базовая линия и проверка, что всё работает.
  hf        — transformers (локально, для отладки). Модель: MODEL_ID (имя на HF или локальная папка).
  llamacpp  — llama-server (OpenAI-совместимый API) по адресу LLAMA_URL; так работает Docker-образ.

Конвейер одного запроса:
  1. app.analyzer.analyze — верен ли ответ ученика и как неверный ответ связан с верным
     (знак, множитель, порядок, лишний корень ...). Это идёт только во вход модели.
  2. Few-shot (FEWSHOT_K > 0): 1–2 похожих примера из train.csv того же языка, предмета и
     статуса. Для дообученной модели FEWSHOT_K=0 — короче промпт, выше tok/s.
  3. Генерация под GBNF-грамматикой компактного JSON (GUIDED=grammar, по умолчанию) или
     json_schema (GUIDED=schema): JSON всегда валиден, без лишних пробелов и переносов.
  4. Проверка: формат, утечка верного ответа, язык записи, «полярность» диагноза.
     При нарушении — один быстрый повторный вызов с точным уточнением (префикс промпта
     уже в кэше llama-server, поэтому ретрай дешёвый).
  5. Санитайзер: никогда не возвращает пустые поля. Фразы с утечкой вырезаются, а
     повреждённые поля заменяются осмысленными шаблонами на нужном языке (app/fallback.py).

Переменные: FEWSHOT_K (2), MAX_NEW_TOKENS (380), GUIDED (grammar|schema|none), LLAMA_SAMPLING (JSON),
RETRY (1), TIME_BUDGET (24 с на весь запрос, ретрай только если успеваем).
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field

from app import fallback
from app.analyzer import (KAZAKH_LETTERS, Analysis, FewshotIndex, analyze, build_messages,
                          load_system_prompt, looks_kazakh)
from app.leak import is_same_answer, leaks_answer_strict  # noqa: F401 — is_same_answer для совместимости

SYSTEM_PROMPT = load_system_prompt()
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"


@dataclass
class TutorAnswer:
    diagnosis: str
    hint_steps: list[str] = field(default_factory=list)
    check_question: str = ""

    def to_dict(self) -> dict:
        return {"diagnosis": self.diagnosis, "hint_steps": self.hint_steps,
                "check_question": self.check_question}

    def text(self) -> str:
        return " ".join([self.diagnosis, *self.hint_steps, self.check_question])


# ---------------------------------------------------------------- ограничение формата

# Компактный JSON ровно с нашими полями: 2–4 шага, без пробелов/переносов между токенами.
# Обратный слэш запрещён (кроме \"): иначе LaTeX «\times» превращается в табуляцию + «imes».
JSON_GRAMMAR = r'''root ::= "{\"diagnosis\": " s ", \"hint_steps\": [" s ", " s (", " s)? (", " s)? "], \"check_question\": " s "}"
s ::= "\"" c{6,260} "\""
c ::= [^"\\\x00-\x1F$] | "\\\""
'''

JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "diagnosis": {"type": "string", "minLength": 6, "maxLength": 280},
        "hint_steps": {"type": "array", "minItems": 2, "maxItems": 4,
                       "items": {"type": "string", "minLength": 6, "maxLength": 280}},
        "check_question": {"type": "string", "minLength": 6, "maxLength": 280},
    },
    "required": ["diagnosis", "hint_steps", "check_question"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------- разбор ответа

def _repair_json(s: str) -> str:
    """Закрывает оборванную строку/массив/объект (если генерация упёрлась в max_tokens)."""
    stack, in_str, esc = [], False, False
    for ch in s:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack:
            stack.pop()
    if in_str:
        s += '"'
    s = re.sub(r",\s*$", "", s)
    return s + "".join(reversed(stack))


def _coerce(data) -> TutorAnswer | None:
    if not isinstance(data, dict):
        return None
    diag = data.get("diagnosis") or data.get("diagnose") or ""
    hints = data.get("hint_steps", data.get("hints", data.get("steps", [])))
    if isinstance(hints, str):
        hints = [h for h in re.split(r"\s*(?:\||\n)\s*", hints)]
    if not isinstance(diag, str) or not isinstance(hints, list):
        return None
    check = data.get("check_question", data.get("question", ""))
    return TutorAnswer(diag.strip(), [str(h).strip() for h in hints if str(h).strip()],
                       str(check or "").strip())


def parse_answer(raw: str) -> TutorAnswer | None:
    if not raw:
        return None
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    start = raw.find("{")
    if start < 0:
        return None
    end = raw.rfind("}")
    candidates = [raw[start:end + 1]] if end > start else []
    candidates.append(_repair_json(raw[start:]))
    for cand in candidates:
        try:
            ans = _coerce(json.loads(cand))
        except json.JSONDecodeError:
            continue
        if ans is not None:
            return ans
    return None


# ---------------------------------------------------------------- проверки качества

_CJK_RE = re.compile(r"[぀-ヿ㐀-鿿가-힯]")
_CYR_WORD_RE = re.compile(r"[а-яёәғқңөұүһі]+", re.I)
_LAT_WORD_RE = re.compile(r"\b[a-z]{3,}\b", re.I)
_LATIN_OK = {"sin", "cos", "tan", "tg", "ctg", "log", "lim", "max", "min", "mod", "and", "not", "xor",
             "true", "false", "for", "while", "if", "else", "return", "print", "def", "int", "mol",
             "kpa", "rad", "abs", "exp", "sqrt", "arcsin", "arccos", "arctg", "cot", "byte", "bit",
             "bits", "bytes", "kbit", "kbyte", "dna", "rna", "atm"}
# Слова, которые в казахском тексте выдают переход на русский
RU_MARKERS = {
    "это", "что", "чтобы", "нужно", "надо", "если", "для", "ты", "твой", "твоя", "твоё", "твое",
    "твой", "ответ", "ответа", "проверь", "как", "или", "который", "которая", "которые", "найди",
    "потому", "поэтому", "также", "есть", "был", "была", "было", "будет", "его", "её", "их",
    "можно", "нельзя", "при", "после", "перед", "через", "между", "только", "уже", "ещё", "все",
    "всё", "когда", "где", "почему", "задача", "задачи", "решение", "решения", "верно", "неверно",
    "правильно", "ошибка", "ошибку", "посчитай", "вычисли", "запиши", "сравни", "используй",
    "формулу", "значит", "равно", "получится", "сначала", "затем", "потом", "из", "по", "от",
    "на", "в", "и", "с", "но", "ли", "то", "так", "вы", "мы", "он", "она", "чем", "над", "под",
}
_NEGATIVE_RE = re.compile(r"неверн|неправил|ошиб|не\s+так|қате|дұрыс\s+емес|қателес", re.I)
_POSITIVE_START_RE = re.compile(r"^\s*(верно|правильно|молодец|отлично|ответ\s+верн|дұрыс(?!\s+емес)|жарайсың|жауабың\s+дұрыс(?!\s+емес))", re.I)


def field_lang_ok(text: str, lang: str) -> bool:
    if not text or _CJK_RE.search(text):
        return False
    latin = [w for w in _LAT_WORD_RE.findall(text) if w.lower() not in _LATIN_OK]
    cyr = _CYR_WORD_RE.findall(text)
    if len(latin) >= 4 and len(latin) > len(cyr):
        return False  # ответ по-английски
    low = text.lower()
    if lang != "kk":
        return not any(ch in KAZAKH_LETTERS for ch in low)
    words = [w.lower() for w in cyr]
    ru = sum(w in RU_MARKERS for w in words)
    if not any(ch in KAZAKH_LETTERS for ch in low):
        # казахские фразы без спецбукв бывают («Импликацияны ауыстыр»): запрещаем только
        # явные русские служебные слова
        return ru == 0 or len(words) <= 1
    return ru <= max(1, int(0.2 * len(words)))


def _leaks(text: str, row: dict, analysis: Analysis) -> list[str]:
    if analysis.student_right:
        return []
    found = leaks_answer_strict(text, row["correct_answer"], row["task"])
    # косвенная утечка: «в 2 раза больше», «8 есе» — ровно то соотношение, что нашёл анализатор
    if analysis.factor and analysis.code in ("factor_big", "factor_small", "pow10", "bits_bytes"):
        f = re.escape(analysis.factor)
        if re.search(rf"(?<![\d.,]){f}\s*(?:раз|есе)", text.lower()):
            found.append(f"{analysis.factor} раз")
    return found


# Фразы, которыми модель «подводит итог» — в подсказках им не место
_ANSWERISH_RE = re.compile(
    r"(правильн\w*\s+(?:результат|ответ)|верн\w*\s+ответ|итогов\w*\s+ответ|ответ\s*:|"
    r"дұрыс\s+жауап|жауабы?\s*:|нәтиже\s*:)", re.I)


def find_problems(ans: TutorAnswer | None, row: dict, analysis: Analysis) -> dict:
    lang = "kk" if row.get("language") == "kk" else "ru"
    if ans is None or not ans.diagnosis:
        return {"format": True}
    if len(ans.hint_steps) < 2 or not ans.check_question:
        return {}  # обрыв по длине: недостающее аккуратно достроит санитайзер, ретрай не нужен
    problems: dict = {}
    leaks = _leaks(ans.text(), row, analysis)
    if leaks:
        problems["leak"] = sorted(set(leaks))
    if not all(field_lang_ok(t, lang) for t in [ans.diagnosis, *ans.hint_steps, ans.check_question]):
        problems["lang"] = True
    positive = bool(_POSITIVE_START_RE.search(ans.diagnosis))
    if analysis.student_right and _NEGATIVE_RE.search(ans.diagnosis) and not positive:
        problems["polarity"] = True
    if not analysis.student_right and positive:
        problems["polarity"] = True
    return problems


def _severity(problems: dict) -> int:
    return (100 * problems.get("format", 0) + 10 * bool(problems.get("leak"))
            + 5 * problems.get("lang", 0) + 2 * problems.get("polarity", 0))


def correction_text(problems: dict, row: dict, analysis: Analysis) -> str:
    kk = row.get("language") == "kk"
    parts = []
    # Числа сюда не пишем: маленькая модель переписывает уточнение прямо в diagnosis.
    if problems.get("format"):
        parts.append("қысқа жаз" if kk else "пиши короче")
    if problems.get("leak"):
        parts.append("сен қорытынды нәтижені жаздың — оны жазуға болмайды, есептеуді соңына "
                     "дейін жеткізбе, тек әдісті түсіндір" if kk else
                     "ты написал итоговый результат — его писать нельзя, не доводи вычисления "
                     "до конца, только объясни метод")
    if problems.get("lang"):
        parts.append("тек қазақ тілінде жаз, орыс сөздерін қолданба" if kk else
                     "пиши только по-русски, без казахских и английских слов")
    if problems.get("polarity"):
        if analysis.student_right:
            parts.append("оқушының жауабы ДҰРЫС, «Дұрыс» деп баста" if kk else
                         "ответ ученика ВЕРНЫЙ, начни со слова «Верно»")
        else:
            parts.append("оқушының жауабы ҚАТЕ, қатені ата" if kk else
                         "ответ ученика НЕВЕРНЫЙ, назови его ошибку")
    head = "Маңызды: " if kk else "Важно: "
    return "\n" + head + "; ".join(parts) + "."


# ---------------------------------------------------------------- санитайзер

_SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+")


def _strip_bad_sentences(text: str, row: dict, analysis: Analysis) -> str:
    """Вырезает предложения с утечкой и «итоговыми» фразами, убирает повторы предложений."""
    keep, seen = [], set()
    for sent in _SENT_SPLIT.split(text):
        key = sent.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        if _leaks(sent, row, analysis) or (not analysis.student_right and _ANSWERISH_RE.search(sent)):
            continue
        keep.append(sent.strip())
    return " ".join(keep).strip()


def _clean(text: str) -> str:
    text = re.sub(r"\s+", " ", str(text).replace("$", "")).strip()
    text = re.sub(r"^(?:[-*•]|\d+[.)]|шаг\s*\d+[:.)]?|қадам\s*\d+[:.)]?)\s*", "", text, flags=re.I)
    return text.strip(" \"'")[:400].strip()


def sanitize(ans: TutorAnswer | None, row: dict, analysis: Analysis) -> TutorAnswer:
    """Всегда возвращает ответ с непустыми полями, без утечки и на языке записи."""
    lang = "kk" if row.get("language") == "kk" else "ru"
    subject, right = row.get("subject", "math"), analysis.student_right
    t_diag = fallback.diagnosis(analysis.code, lang)
    t_hints = fallback.hints(subject, lang, right)
    t_check = fallback.check_question(lang, right)
    if ans is None:
        return TutorAnswer(t_diag, t_hints[:3], t_check)

    def fix(text: str, min_len: int = 12) -> str:
        text = _clean(text)
        if not field_lang_ok(text, lang):
            return ""
        text = _strip_bad_sentences(text, row, analysis)
        return text if len(text) >= min_len else ""

    diag = fix(ans.diagnosis)
    positive = bool(_POSITIVE_START_RE.search(diag))
    if right and diag and not positive:
        diag = "" if _NEGATIVE_RE.search(diag) else ("Дұрыс! " if lang == "kk" else "Верно! ") + diag
    if not right and positive:
        diag = ""
    diag = diag or t_diag

    hints, seen = [], {diag.lower()}
    for h in ans.hint_steps:
        h = fix(h, min_len=8)
        if h and h.lower() not in seen:
            hints.append(h)
            seen.add(h.lower())
    for h in t_hints:
        if len(hints) >= 2:
            break
        if h.lower() not in seen:
            hints.append(h)
    hints = hints[:4]

    check = fix(ans.check_question, min_len=8) or t_check
    if "?" not in check:
        check = check.rstrip(".!;: ") + "?"

    out = TutorAnswer(diag, hints, check)
    # финальная гарантия: никаких утечек и верный язык для всей записи целиком
    if (not right and _leaks(out.text(), row, analysis)) or looks_kazakh(out.text()) != (lang == "kk"):
        out = TutorAnswer(t_diag, t_hints[:3], t_check)
    return out


def remove_leaks(ans: TutorAnswer, row: dict) -> TutorAnswer:
    """Совместимость с шаблоном: теперь это полный санитайзер (пустых полей не бывает)."""
    return sanitize(ans, row, analyze(row))


# ---------------------------------------------------------------- бэкенды

class RuleBackend:
    """Без модели: шаблон из app/fallback.py. Нужен, чтобы проверить, что сервис и бенч работают."""
    supports_retry = False

    def generate(self, messages: list[dict], **_) -> str:
        return ""


class HFBackend:
    """transformers. На CPU медленно — для отладки; метрики считайте через llamacpp."""
    supports_retry = True

    def __init__(self):
        import torch
        from transformers import AutoTokenizer

        model_id = os.getenv("MODEL_ID", DEFAULT_MODEL_ID)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        try:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
        except (ValueError, KeyError):
            # Qwen3.5 опубликована как image-text-to-text; текстовую часть грузим так
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device).eval()
        self.max_new_tokens = int(os.getenv("MAX_NEW_TOKENS", "380"))

    def generate(self, messages: list[dict], temperature: float = 0.0, **_) -> str:
        import torch

        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=temperature > 0, temperature=temperature or None)
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


class LlamaCppBackend:
    """llama-server внутри Docker-образа (OpenAI-совместимый /v1/chat/completions)."""
    supports_retry = True

    def __init__(self):
        import requests

        self.session = requests.Session()  # keep-alive: без нового TCP-соединения на запрос
        self.url = os.getenv("LLAMA_URL", "http://127.0.0.1:8081") + "/v1/chat/completions"
        self.max_tokens = int(os.getenv("MAX_NEW_TOKENS", "380"))
        self.guided = os.getenv("GUIDED", "grammar")
        # доп. параметры сэмплинга llama-server, JSON: '{"repeat_penalty": 1.1}'
        # repeat_penalty 1.1 — по A/B на check.csv меньше зацикливаний 0.8B (правок санитайзера 15 -> 10)
        self.extra = json.loads(os.getenv("LLAMA_SAMPLING", '{"repeat_penalty": 1.1, "repeat_last_n": 128}'))
        self.last_timings: dict = {}

    def generate(self, messages: list[dict], temperature: float = 0.0, timeout: float = 25.0,
                 **_) -> str:
        payload = {
            "messages": messages,
            "temperature": temperature, "max_tokens": self.max_tokens,
            "cache_prompt": True,
            # Qwen3.5 по умолчанию «думает» перед ответом; репетитору это не нужно
            "chat_template_kwargs": {"enable_thinking": False},
            **self.extra,
        }
        if self.guided == "grammar":
            payload["grammar"] = JSON_GRAMMAR
        elif self.guided == "schema":
            payload["response_format"] = {"type": "json_schema",
                                          "json_schema": {"name": "tutor", "schema": JSON_SCHEMA}}
        resp = self.session.post(self.url, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        self.last_timings = data.get("timings", {})
        return data["choices"][0]["message"]["content"] or ""


BACKENDS = {"rule": RuleBackend, "hf": HFBackend, "llamacpp": LlamaCppBackend}


class Tutor:
    def __init__(self, backend: str | None = None, fewshot_k: int | None = None):
        name = backend or os.getenv("TUTOR_BACKEND", "rule")
        self.backend = BACKENDS[name]()
        self.k = int(os.getenv("FEWSHOT_K", "2")) if fewshot_k is None else fewshot_k
        self.index = FewshotIndex.load() if self.k > 0 else None
        self.retry = int(os.getenv("RETRY", "1"))
        self.time_budget = float(os.getenv("TIME_BUDGET", "24"))
        self.stats = {"requests": 0, "retries": 0, "fallback_fields": 0, "errors": 0}
        self.last: dict = {}  # диагностика последнего запроса (для отладки и бенча)

    def _call(self, messages: list[dict], deadline: float, **kw) -> str:
        timeout = max(1.0, deadline - time.perf_counter())
        try:
            return self.backend.generate(messages, timeout=timeout, **kw)
        except Exception as exc:  # noqa: BLE001 — сервис не должен падать: дальше сработает шаблон
            self.stats["errors"] += 1
            return f"ERROR: {exc}"

    def answer(self, row: dict) -> tuple[TutorAnswer, str]:
        """Возвращает (готовый ответ — всегда валидный, сырой текст модели)."""
        start = time.perf_counter()
        deadline = start + self.time_budget
        self.stats["requests"] += 1
        analysis = analyze(row)
        fewshot = self.index.search(row, self.k, analysis) if self.index else []
        messages = build_messages(row, fewshot, SYSTEM_PROMPT, analysis)

        raw = self._call(messages, deadline)
        best = parse_answer(raw)
        problems = find_problems(best, row, analysis)
        first_cost = time.perf_counter() - start
        self.last = {"first_problems": problems, "retried": False, "final_problems": problems,
                     "fewshot": len(fewshot), "code": analysis.code}

        if (problems and self.retry and getattr(self.backend, "supports_retry", False)
                and time.perf_counter() + first_cost * 1.2 < deadline):
            self.stats["retries"] += 1
            fixed = [*messages[:-1], {"role": "user", "content": messages[-1]["content"]
                                      + correction_text(problems, row, analysis)}]
            raw2 = self._call(fixed, deadline, temperature=0.3)
            cand = parse_answer(raw2)
            problems2 = find_problems(cand, row, analysis)
            if _severity(problems2) <= _severity(problems):
                best, raw, problems = cand, raw2, problems2
            self.last.update(retried=True, final_problems=problems)

        final = sanitize(best, row, analysis)
        self.last["sanitized"] = best is None or final.to_dict() != best.to_dict()
        if self.last["sanitized"]:
            self.stats["fallback_fields"] += 1
        return final, raw
