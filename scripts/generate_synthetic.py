"""Синтетические задачи по НОВЫМ темам (нет среди 45 тем train.csv) для дообучения.

Источники типов задач — как у организаторов: OpenStax (Calculus, University Physics,
Chemistry 2e; CC BY 4.0), набор MATH (MIT) и формат ЕНТ. Условия сочиняет фронтир-модель,
поровну ru/kk, ~70% с типичной ошибкой ученика и ~30% верных ответов.

Провайдеры (SYNTH_PROVIDER):
  anthropic (по умолчанию) — официальный SDK `anthropic`, модель SYNTH_MODEL (claude-opus-5-5),
            structured outputs (output_config.format) + серверный fallback при отказе.
            Ключ: `ant auth login` или ANTHROPIC_API_KEY.
  openai    — любой OpenAI-совместимый /chat/completions (OpenAI, Gemini через
            https://generativelanguage.googleapis.com/v1beta/openai, vLLM ...):
            SYNTH_BASE_URL, SYNTH_API_KEY, SYNTH_MODEL.

Каждая запись проходит автоматическую валидацию, иначе отбрасывается:
  * верный ответ пересчитан безопасным калькулятором из выражения `answer_expr`;
  * is_correct согласован с app.analyzer.is_same_answer;
  * в эталоне нет утечки верного ответа (app.leak.leaks_answer_strict) при неверном ответе;
  * язык каждого поля: kk — казахский (app.tutor.field_lang_ok), ru — без казахских букв;
  * 2–4 шага, непустые поля, нет дублей условий.

Пример:
  pip install anthropic httpx
  python scripts/generate_synthetic.py --target 4000 --concurrency 8 --out data/synthetic.jsonl
  python scripts/generate_synthetic.py --target 40 --dry-run      # только план, без запросов

Запуск возобновляемый: уже сгенерированные пакеты (тема × язык × номер) пропускаются.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import csv
import json
import math
import operator
import os
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.analyzer import is_same_answer, looks_kazakh, parse_answer_value  # noqa: E402
from app.leak import leaks_answer_strict  # noqa: E402
from app.tutor import field_lang_ok  # noqa: E402

# ---------------------------------------------------------------- 100+ новых тем

NEW_TOPICS: dict[str, list[tuple[str, str]]] = {
    "math": [
        ("производная произведения и частного", "OpenStax Calculus 1"),
        ("уравнение касательной к графику", "OpenStax Calculus 1"),
        ("наибольшее и наименьшее значение функции на отрезке", "ЕНТ"),
        ("площадь фигуры между кривыми", "OpenStax Calculus 1"),
        ("объём тела вращения", "OpenStax Calculus 2"),
        ("правило Лопиталя", "OpenStax Calculus 1"),
        ("коэффициент ряда Маклорена", "OpenStax Calculus 2"),
        ("сумма бесконечно убывающей геометрической прогрессии", "ЕНТ"),
        ("арифметическая прогрессия", "ЕНТ"),
        ("квадратное неравенство методом интервалов", "ЕНТ"),
        ("показательное уравнение", "ЕНТ"),
        ("иррациональное уравнение с посторонним корнем", "MATH"),
        ("система линейных уравнений", "MATH"),
        ("определитель матрицы 3×3", "MATH"),
        ("скалярное произведение и угол между векторами", "ЕНТ"),
        ("площадь треугольника по координатам вершин", "MATH"),
        ("перестановки с повторениями", "MATH"),
        ("математическое ожидание дискретной случайной величины", "MATH"),
        ("дисперсия случайной величины", "MATH"),
        ("теорема сложения вероятностей", "ЕНТ"),
        ("НОД и НОК, алгоритм Евклида", "MATH"),
        ("остаток от деления степени", "MATH"),
        ("значение тригонометрического выражения", "ЕНТ"),
        ("деление комплексных чисел", "MATH"),
        ("дифференциальное уравнение с разделяющимися переменными", "OpenStax Calculus 2"),
        ("неопределённый интеграл заменой переменной", "OpenStax Calculus 1"),
        ("уравнение окружности и расстояние между точками", "ЕНТ"),
    ],
    "physics": [
        ("равноускоренное движение", "OpenStax University Physics 1"),
        ("свободное падение", "OpenStax University Physics 1"),
        ("наклонная плоскость с трением", "OpenStax University Physics 1"),
        ("первая космическая скорость", "OpenStax University Physics 1"),
        ("работа и мощность", "ЕНТ"),
        ("упругий центральный удар", "OpenStax University Physics 1"),
        ("гидростатическое давление", "ЕНТ"),
        ("сила Архимеда", "ЕНТ"),
        ("количество теплоты и теплоёмкость", "ЕНТ"),
        ("плавление и парообразование", "ЕНТ"),
        ("первый закон термодинамики", "OpenStax University Physics 2"),
        ("закон Кулона", "OpenStax University Physics 2"),
        ("ёмкость плоского конденсатора", "OpenStax University Physics 2"),
        ("закон Ома для полной цепи", "ЕНТ"),
        ("закон Джоуля — Ленца", "ЕНТ"),
        ("радиус движения заряда в магнитном поле", "OpenStax University Physics 2"),
        ("ЭДС электромагнитной индукции", "OpenStax University Physics 2"),
        ("энергия магнитного поля катушки", "OpenStax University Physics 2"),
        ("период колебательного контура (формула Томсона)", "ЕНТ"),
        ("математический маятник", "ЕНТ"),
        ("длина, частота и скорость волны", "ЕНТ"),
        ("закон преломления света", "OpenStax University Physics 3"),
        ("дифракционная решётка", "OpenStax University Physics 3"),
        ("длина волны де Бройля", "OpenStax University Physics 3"),
        ("релятивистское замедление времени", "OpenStax University Physics 3"),
        ("момент инерции и вращательное движение", "OpenStax University Physics 1"),
    ],
    "chemistry": [
        ("молярная концентрация раствора", "OpenStax Chemistry 2e"),
        ("массовая доля вещества в растворе", "ЕНТ"),
        ("выход продукта реакции", "OpenStax Chemistry 2e"),
        ("вывод формулы по массовым долям элементов", "ЕНТ"),
        ("плотность газа по водороду", "ЕНТ"),
        ("степень окисления", "ЕНТ"),
        ("коэффициенты в окислительно-восстановительной реакции", "OpenStax Chemistry 2e"),
        ("число неспаренных электронов", "OpenStax Chemistry 2e"),
        ("правило Вант-Гоффа", "ЕНТ"),
        ("уравнение Аррениуса", "OpenStax Chemistry 2e"),
        ("pH буферного раствора", "OpenStax Chemistry 2e"),
        ("произведение растворимости", "OpenStax Chemistry 2e"),
        ("pH раствора сильного основания", "OpenStax Chemistry 2e"),
        ("гидролиз солей", "ЕНТ"),
        ("титрование и нейтрализация", "OpenStax Chemistry 2e"),
        ("осмотическое давление", "OpenStax Chemistry 2e"),
        ("понижение температуры замерзания раствора", "OpenStax Chemistry 2e"),
        ("закон Дальтона о парциальных давлениях", "OpenStax Chemistry 2e"),
        ("энергия Гиббса и самопроизвольность", "OpenStax Chemistry 2e"),
        ("ЭДС гальванического элемента", "OpenStax Chemistry 2e"),
        ("число структурных изомеров алкана", "ЕНТ"),
        ("степень полимеризации", "ЕНТ"),
        ("теплота реакции по термохимическому уравнению", "ЕНТ"),
        ("альфа- и бета-распад: массовое и зарядовое число", "OpenStax Chemistry 2e"),
        ("массовая доля воды в кристаллогидрате", "ЕНТ"),
    ],
    "informatics": [
        ("упрощение логических выражений (законы де Моргана)", "ЕНТ"),
        ("формула Хартли", "ЕНТ"),
        ("время передачи файла по каналу", "ЕНТ"),
        ("перевод из десятичной в двоичную систему", "ЕНТ"),
        ("арифметика в восьмеричной системе", "ЕНТ"),
        ("число сравнений в сортировке выбором", "MATH"),
        ("сортировка вставками", "MATH"),
        ("значение рекурсивной функции", "ЕНТ"),
        ("число путей в сетке (динамическое программирование)", "MATH"),
        ("число компонент связности графа", "MATH"),
        ("минимальное остовное дерево", "MATH"),
        ("высота и число листьев двоичного дерева", "MATH"),
        ("широковещательный адрес сети", "ЕНТ"),
        ("длина кода Хаффмана", "MATH"),
        ("побитовые операции и сдвиги", "ЕНТ"),
        ("стек и очередь: результат операций", "ЕНТ"),
        ("значение переменной после цикла while", "ЕНТ"),
        ("число цветов при заданной глубине цвета", "ЕНТ"),
        ("объём оцифрованного звука", "ЕНТ"),
        ("число паролей заданной длины", "MATH"),
        ("таблица истинности с эквиваленцией и XOR", "ЕНТ"),
        ("число записей после SQL-запроса с WHERE", "ЕНТ"),
        ("представление числа с плавающей точкой", "MATH"),
        ("сложность алгоритма: число итераций вложенных циклов", "MATH"),
        ("коллизии в хеш-таблице", "MATH"),
    ],
}

# ---------------------------------------------------------------- безопасный калькулятор

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
        ast.FloorDiv: operator.floordiv, ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {name: getattr(math, name) for name in (
    "sqrt", "exp", "log", "log10", "log2", "sin", "cos", "tan", "asin", "acos", "atan",
    "factorial", "comb", "perm", "floor", "ceil", "gcd", "lcm", "radians", "degrees")}
_FUNCS.update(abs=abs, round=round, min=min, max=max)
_CONSTS = {"pi": math.pi, "e": math.e}


def safe_eval(expr: str) -> float:
    """Только арифметика и функции math — никакого произвольного кода из ответа модели."""
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 64:
                raise ValueError("слишком большая степень")
            return _OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Name) and node.id in _CONSTS:
            return _CONSTS[node.id]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS \
                and not node.keywords:
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ValueError(f"недопустимый узел {type(node).__name__}")
    if len(expr) > 300:
        raise ValueError("слишком длинное выражение")
    return float(ev(ast.parse(expr.replace("^", "**"), mode="eval")))


def answer_matches_expr(answer: str, expr: str) -> bool:
    v = parse_answer_value(answer)
    try:
        val = safe_eval(expr)
    except Exception:  # noqa: BLE001
        return False
    if v.kind != "num" or not math.isfinite(val):
        return False
    a = float(v.num)
    if v.num.denominator != 1 and v.decimals == 0:      # обыкновенная дробь — точное совпадение
        tol = 1e-6 * max(1.0, abs(val))
    else:                                               # округление «до сотых», «до целых» ...
        tol = 0.5 * 10 ** -v.decimals + 1e-9 * max(1.0, abs(val))
    return abs(a - val) <= tol


# ---------------------------------------------------------------- промпт генерации

ITEM_SCHEMA = {
    "type": "object",
    "properties": {
        "level": {"type": "string", "enum": ["старшая школа", "вуз"]},
        "task": {"type": "string"},
        "answer_expr": {"type": "string"},
        "correct_answer": {"type": "string"},
        "student_answer": {"type": "string"},
        "is_correct": {"type": "boolean"},
        "error_type": {"type": "string"},
        "ref_diagnosis": {"type": "string"},
        "ref_hints": {"type": "array", "items": {"type": "string"}},
        "ref_check": {"type": "string"},
    },
    "required": ["level", "task", "answer_expr", "correct_answer", "student_answer", "is_correct",
                 "error_type", "ref_diagnosis", "ref_hints", "ref_check"],
    "additionalProperties": False,
}
BATCH_SCHEMA = {"type": "object", "properties": {"items": {"type": "array", "items": ITEM_SCHEMA}},
                "required": ["items"], "additionalProperties": False}

SYSTEM = """Ты составляешь обучающие данные для ИИ-репетитора по {subject_ru} (11 класс / ЕНТ и первый курс вуза).
Каждая запись: условие задачи с одним числовым ответом, верный ответ, ответ ученика и эталонный ответ репетитора.
Требования:
- Тема: «{topic}» (тип задач как в {source}). Условия придумай заново, числа разные, задачи не повторяются.
- Язык записи: {lang_name}. ВСЕ текстовые поля (task, ref_diagnosis, ref_hints, ref_check) — только на этом языке.{kk_rule}
- correct_answer — одно число (десятичная запятая, минус «−»), округлённое так, как сказано в условии.
- answer_expr — арифметическое выражение на Python (только числа, + − * / **, sqrt, log, exp, sin, cos, tan, pi, factorial, comb), которое вычисляет точный ответ до округления. По нему ответ будет перепроверен программой.
- {n_wrong} записей с НЕВЕРНЫМ ответом ученика: ответ получен типичной ошибкой по теме (error_type — короткий snake_case код ошибки на английском, например lost_coefficient). {n_right} записей с ВЕРНЫМ ответом (student_answer = correct_answer, is_correct=true, error_type="").
- ref_diagnosis: при неверном ответе — 1–2 предложения, конкретно какую ошибку сделал ученик, обращение на «ты»; при верном — начинается с «{ok_word}:» и коротко объясняет, почему метод правильный.
- ref_hints: 2–3 шага к решению (при верном ответе — 2 ключевые идеи). НИКОГДА не называй верный ответ ни в каком виде (ни числом, ни округлённо, ни промежуточным результатом, равным ответу).
- ref_check: вопрос, по которому ученик сам проверит себя, без верного ответа.
Стиль и длина — как в примерах (диагноз ~90 символов, шаг ~50 символов)."""

LANG_INFO = {
    "ru": {"name": "русский", "ok": "Верно", "kk_rule": ""},
    "kk": {"name": "казахский (қазақ тілі)", "ok": "Дұрыс",
           "kk_rule": " Пиши на правильном академическом казахском, используй термины: {terms}. "
                      "Не вставляй русские слова."},
}
SUBJECT_RU = {"math": "математике", "physics": "физике", "chemistry": "химии", "informatics": "информатике"}


def load_examples(lang: str, subject: str, k: int = 3) -> list[dict]:
    with (ROOT / "data" / "train.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["language"] == lang and r["subject"] == subject]
    random.Random(f"{lang}{subject}").shuffle(rows)
    wrong = [r for r in rows if r["is_correct"] == "false"][:k - 1]
    right = [r for r in rows if r["is_correct"] == "true"][:1]
    return [{key: r[key] for key in ("task", "correct_answer", "student_answer", "is_correct",
                                       "error_type", "ref_diagnosis", "ref_hints", "ref_check")}
            for r in wrong + right]


def build_prompt(subject: str, topic: str, source: str, lang: str, n: int, terms: list[str]) -> tuple[str, str]:
    n_right = max(1, round(n * 0.3))
    info = LANG_INFO[lang]
    system = SYSTEM.format(subject_ru=SUBJECT_RU[subject], topic=topic, source=source,
                           lang_name=info["name"], ok_word=info["ok"], n_wrong=n - n_right,
                           n_right=n_right, kk_rule=info["kk_rule"].format(terms=", ".join(terms[:40])))
    user = ("Примеры записей из открытых данных (другие темы, только для стиля):\n"
            + json.dumps(load_examples(lang, subject), ensure_ascii=False, indent=1)
            + f"\n\nСоставь {n} новых записей по теме «{topic}». Верни JSON {{\"items\": [...]}}.")
    return system, user


# ---------------------------------------------------------------- провайдеры

class AnthropicClient:
    def __init__(self, model: str, effort: str):
        import anthropic  # официальный SDK
        self.anthropic = anthropic
        self.client = anthropic.AsyncAnthropic(max_retries=4)
        self.model, self.effort = model, effort

    async def __call__(self, system: str, user: str) -> str:
        resp = await self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": self.effort,
                           "format": {"type": "json_schema", "schema": BATCH_SCHEMA}},
            # при отказе классификатора запрос повторяется на рекомендованной модели на сервере
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if resp.stop_reason == "refusal":
            raise RuntimeError("refusal")
        return next((b.text for b in resp.content if b.type == "text"), "")


class OpenAICompatClient:
    def __init__(self, model: str):
        import httpx
        self.url = os.environ.get("SYNTH_BASE_URL", "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
        self.headers = {"Authorization": f"Bearer {os.environ['SYNTH_API_KEY']}"}
        self.http = httpx.AsyncClient(timeout=300)
        self.model = model

    async def __call__(self, system: str, user: str) -> str:
        for attempt in range(5):
            resp = await self.http.post(self.url, headers=self.headers, json={
                "model": self.model, "temperature": 0.9,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "response_format": {"type": "json_object"}})
            if resp.status_code in (429, 500, 502, 503):
                await asyncio.sleep(2 ** attempt * 3)
                continue
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        raise RuntimeError("rate limited")


# ---------------------------------------------------------------- валидация

def validate(item: dict, subject: str, lang: str, topic: str, seen: set) -> tuple[dict | None, str]:
    hints = [str(h).strip() for h in item.get("ref_hints", []) if str(h).strip()]
    fields = [item.get("task", ""), item.get("ref_diagnosis", ""), *hints, item.get("ref_check", "")]
    if not all(fields) or not 2 <= len(hints) <= 4:
        return None, "empty"
    if parse_answer_value(item["correct_answer"]).kind != "num":
        return None, "answer_format"
    if not answer_matches_expr(item["correct_answer"], item.get("answer_expr", "")):
        return None, "answer_check"
    same = is_same_answer(item["student_answer"], item["correct_answer"])
    if same != bool(item["is_correct"]):
        return None, "is_correct"
    if not same:
        text = " ".join([item["ref_diagnosis"], *hints, item["ref_check"]])
        if leaks_answer_strict(text, item["correct_answer"], item["task"]):
            return None, "leak"
    if any(not field_lang_ok(t, lang) for t in fields[1:]) or looks_kazakh(" ".join(fields)) != (lang == "kk"):
        return None, "lang"
    key = re.sub(r"\W+", "", item["task"].lower())
    if key in seen:
        return None, "duplicate"
    seen.add(key)
    return {"subject": subject, "language": lang, "level": item.get("level", "старшая школа"),
            "topic": topic, "task": item["task"].strip(), "correct_answer": item["correct_answer"].strip(),
            "student_answer": item["student_answer"].strip(),
            "is_correct": "true" if same else "false", "error_type": "" if same else item.get("error_type", ""),
            "ref_diagnosis": item["ref_diagnosis"].strip(), "ref_hints": " | ".join(hints),
            "ref_check": item["ref_check"].strip(), "source": "synthetic"}, "ok"


# ---------------------------------------------------------------- главный цикл

async def main_async(args) -> None:
    train_topics = set()
    with (ROOT / "data" / "train.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            train_topics.add(r["topic"].lower())
    taxonomy_path = ROOT / "data" / "taxonomy.json"
    terms = json.loads(taxonomy_path.read_text(encoding="utf-8"))["kk_terms"] if taxonomy_path.exists() else {}

    jobs = []
    all_topics = [(s, t, src) for s, lst in NEW_TOPICS.items() for t, src in lst
                  if t.lower() not in train_topics]
    per_topic_lang = max(1, math.ceil(args.target / (len(all_topics) * 2)))
    batches = max(1, math.ceil(per_topic_lang / args.batch))
    for subject, topic, source in all_topics:
        for lang in ("ru", "kk"):
            for b in range(batches):
                jobs.append((subject, topic, source, lang, b))
    print(f"Новых тем: {len(all_topics)}; пакетов: {len(jobs)} по {args.batch} записей "
          f"(цель ≈ {len(jobs) * args.batch}, после валидации меньше)")
    if args.dry_run:
        s, l = build_prompt("math", all_topics[0][1], all_topics[0][2], "kk", args.batch, terms.get("math", []))
        print(s[:1500])
        return

    out = Path(args.out)
    done, seen = set(), set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            done.add(rec.get("job", ""))
            seen.add(re.sub(r"\W+", "", rec["task"].lower()))
    provider = os.environ.get("SYNTH_PROVIDER", "anthropic")
    model = os.environ.get("SYNTH_MODEL", "claude-opus-5-5" if provider == "anthropic" else "gpt-4.1")
    call = AnthropicClient(model, args.effort) if provider == "anthropic" else OpenAICompatClient(model)

    sem = asyncio.Semaphore(args.concurrency)
    stats: dict[str, int] = {}
    lock = asyncio.Lock()

    async def run(job):
        subject, topic, source, lang, b = job
        job_id = f"{subject}|{topic}|{lang}|{b}"
        if job_id in done:
            return
        system, user = build_prompt(subject, topic, source, lang, args.batch, terms.get(subject, []))
        async with sem:
            try:
                raw = await call(system, user)
                items = json.loads(raw[raw.find("{"):raw.rfind("}") + 1]).get("items", [])
            except Exception as exc:  # noqa: BLE001
                print(f"  ! {job_id}: {exc}")
                return
        async with lock:
            with out.open("a", encoding="utf-8") as f:
                for it in items:
                    rec, why = validate(it, subject, lang, topic, seen)
                    stats[why] = stats.get(why, 0) + 1
                    if rec:
                        f.write(json.dumps({**rec, "job": job_id}, ensure_ascii=False) + "\n")
            print(f"  {job_id}: {sum(1 for it in items)} сгенерировано; итог {stats}")

    await asyncio.gather(*(run(j) for j in jobs))
    print(f"Готово: {stats} -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=10, help="записей в одном запросе")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--effort", default="medium", help="для anthropic: low|medium|high")
    ap.add_argument("--out", default=str(ROOT / "data" / "synthetic.jsonl"))
    ap.add_argument("--dry-run", action="store_true")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
