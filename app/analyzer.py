"""«Математический сопроцессор» репетитора и единый билдер сообщений.

Модуль без тяжёлых зависимостей (только стандартная библиотека). Используется:
  * на инференсе — app/tutor.py;
  * при сборке датасета для дообучения — scripts/build_sft_dataset.py,
чтобы вход модели при обучении и в проде совпадал байт в байт.

Что делает:
  1. parse_answer_value / is_same_answer — разбор ответов: числа, дроби, запятая/точка,
     разные минусы, пробелы-разделители тысяч, единицы измерения, проценты,
     научная запись, списки корней через «;», интервалы и объединения интервалов.
  2. analyze(row) — верен ли ответ ученика и какое структурное соотношение у неверного
     ответа с верным (знак, множитель, порядок, ±1, обратная дробь, лишний корень,
     скобки интервала ...). Результат идёт ТОЛЬКО во вход модели, не в выход.
  3. FewshotIndex — in-memory индекс по data/train.csv (без записи на диск) для 1–2 похожих
     примеров того же языка, предмета и статуса is_correct.
  4. user_message / build_messages — один и тот же формат входа для прода и SFT.
"""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT_PATH = ROOT / "prompts" / "system.txt"
TRAIN_CSV = ROOT / "data" / "train.csv"

KAZAKH_LETTERS = set("әғқңөұүһі")
MINUS_CHARS = "−–—‒﹣－"
_TRANS = str.maketrans({**{c: "-" for c in MINUS_CHARS},
                        " ": " ", " ": " ", " ": " ", " ": " ",
                        "×": "*", "·": "*", "⋅": "*", "∙": "*"})
_SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")


def looks_kazakh(text: str) -> bool:
    """Та же проверка, что в bench/run_bench.py."""
    return any(ch in KAZAKH_LETTERS for ch in str(text).lower())


def norm_text(text: str) -> str:
    """Нижний регистр, единый минус, единый знак умножения, схлопнутые пробелы."""
    text = str(text).translate(_TRANS).strip().lower()
    return re.sub(r"\s+", " ", text)


# ---------------------------------------------------------------- числа

_NUM_CORE = r"-?\d+(?:[.,]\d+)?"
# число с необязательной дробью a/b
_FRAC_RE = re.compile(rf"^({_NUM_CORE})\s*/\s*({_NUM_CORE})$")
# научная запись: 1,5*10^-3, 1.5e-3, 6,02*10^(23)
_SCI_RE = re.compile(rf"^({_NUM_CORE})\s*(?:\*\s*10\s*\^?\s*\(?\s*([-+]?\d+)\s*\)?|e([-+]?\d+))$")
# единица измерения после числа: буквы, °, %, /, ², ³, ·, ^, -1 и т. п.
_UNIT_RE = re.compile(r"^[a-zа-яёәғқңөұүһі°%/*²³⁻¹\^\-\s\.μΩω₀-₉]+$")
# одиночные латинские буквы — это переменные, а не единицы («2x» — выражение)
_VARIABLE_UNITS = {"x", "y", "z", "n", "k", "a", "b", "c", "i", "e", "t", "π", "p", "q", "d"}


def _decimal_places(token: str) -> int:
    m = re.search(r"[.,](\d+)", token)
    return len(m.group(1)) if m else 0


def _to_fraction(token: str) -> Fraction:
    return Fraction(token.replace(",", "."))


def parse_number(text: str) -> Fraction | None:
    """'−2,5 м/с' -> Fraction(-5, 2); '7/12' -> Fraction(7, 12); '51 573' -> 51573.

    Возвращает None, если это не одно число (выражение, интервал, список, текст).
    Проценты возвращаются как есть ('25%' -> 25).
    """
    t = norm_text(text).translate(_SUPERSCRIPT)
    if not t:
        return None
    t = t.lstrip("≈~").strip()
    # пробелы-разделители тысяч: «51 573», «1 048 576»
    if re.match(r"^-?\d{1,3}(?: \d{3})+(?:[.,]\d+)?", t):
        t = re.sub(r"(?<=\d) (?=\d{3}\b)", "", t)
    m = re.match(rf"^({_NUM_CORE}(?:\s*/\s*{_NUM_CORE})?(?:\s*(?:\*\s*10\s*\^?\s*\(?\s*[-+]?\d+\s*\)?|e[-+]?\d+))?)\s*(.*)$", t)
    if not m:
        return None
    num, rest = m.group(1).strip(), m.group(2).strip()
    if rest:
        if rest in _VARIABLE_UNITS or not _UNIT_RE.match(rest) or len(rest) > 16:
            return None
        if re.search(r"\d", rest.translate(str.maketrans("", "", "²³¹₀₁₂₃₄₅₆₇₈₉"))):
            return None
    try:
        fm = _FRAC_RE.match(num)
        if fm:
            return _to_fraction(fm.group(1)) / _to_fraction(fm.group(2))
        sm = _SCI_RE.match(num)
        if sm:
            exp = int(sm.group(2) or sm.group(3))
            return _to_fraction(sm.group(1)) * (Fraction(10) ** exp)
        return _to_fraction(num)
    except (ValueError, ZeroDivisionError):
        return None


# ---------------------------------------------------------------- разбор ответа целиком

_INF_RE = r"[-+]?\s*(?:∞|inf(?:inity)?|бесконечн\w*)"
_ENDPOINT = rf"(?:{_INF_RE}|{_NUM_CORE}(?:\s*/\s*{_NUM_CORE})?)"
_INTERVAL_RE = re.compile(rf"([\(\[])\s*({_ENDPOINT})\s*[;,]\s*({_ENDPOINT})\s*([\)\]])")


@dataclass(frozen=True)
class Interval:
    left_closed: bool
    left: float          # -inf допустим
    right: float         # +inf допустим
    right_closed: bool

    @property
    def bounded(self) -> bool:
        return math.isfinite(self.left) and math.isfinite(self.right)


@dataclass
class AnswerValue:
    kind: str                         # num | list | interval | text | empty
    num: Fraction | None = None
    items: tuple = ()                 # list: отсортированные Fraction; interval: Interval-ы
    text: str = ""
    decimals: int = 0


def _endpoint(tok: str) -> float:
    t = tok.replace(" ", "")
    if re.search(r"∞|inf|бесконечн", t):
        return -math.inf if t.startswith("-") else math.inf
    val = parse_number(t)
    return float(val) if val is not None else math.nan


def parse_answer_value(text: str) -> AnswerValue:
    t = norm_text(text)
    if not t:
        return AnswerValue("empty")
    # интервалы и объединения интервалов: (−4; 28), (−∞; 2] ∪ [5; +∞)
    stripped = re.sub(r"^x\s*∈\s*", "", t)
    intervals = list(_INTERVAL_RE.finditer(stripped))
    if intervals:
        rest = _INTERVAL_RE.sub("", stripped).replace("∪", "").replace("u", "").strip()
        if not rest:
            items = tuple(Interval(m.group(1) == "[", _endpoint(m.group(2)),
                                   _endpoint(m.group(3)), m.group(4) == "]") for m in intervals)
            return AnswerValue("interval", items=items, text=t)
    num = parse_number(t)
    if num is not None:
        return AnswerValue("num", num=num, text=t, decimals=_decimal_places(t))
    # список корней: «4; 9», «x1 = 2; x2 = 5», «−5; 19»
    if ";" in t:
        parts = [re.sub(r"^[a-zа-я]\w*\s*=\s*", "", p.strip()) for p in t.split(";") if p.strip()]
        nums = [parse_number(p) for p in parts]
        if nums and all(n is not None for n in nums):
            return AnswerValue("list", items=tuple(sorted(nums)), text=t)
    return AnswerValue("text", text=re.sub(r"\s+", "", t))


def is_same_answer(a: str, b: str) -> bool:
    """Строгое совпадение ответов с точностью до формы записи (без допусков на округление)."""
    va, vb = parse_answer_value(a), parse_answer_value(b)
    if va.kind == "num" and vb.kind == "num":
        return va.num == vb.num
    if {va.kind, vb.kind} <= {"num", "list"}:
        ia = va.items if va.kind == "list" else (va.num,)
        ib = vb.items if vb.kind == "list" else (vb.num,)
        return tuple(sorted(ia)) == tuple(sorted(ib))
    if va.kind == "interval" and vb.kind == "interval":
        return va.items == vb.items
    return va.text == vb.text and va.kind == vb.kind


# ---------------------------------------------------------------- соотношение ответов

@dataclass
class Analysis:
    student_right: bool
    code: str = "other"           # код соотношения (см. RELATION_NOTES)
    factor: str = ""              # «2», «10^3» и т. п. — только для заметки во входе
    note_ru: str = ""
    note_kk: str = ""
    extra: dict = field(default_factory=dict)

    def note(self, lang: str) -> str:
        return self.note_kk if lang == "kk" else self.note_ru


# Заметки — внутренняя подсказка модели о вероятной ошибке. Сформулированы как гипотеза
# во 2-м лице и БЕЗ чисел: маленькая модель часто пересказывает заметку в diagnosis, и это
# должно давать хороший диагноз, а не косвенную утечку («ответ в 2 раза больше»).
RELATION_NOTES: dict[str, tuple[str, str]] = {
    "correct": (
        "ответ ученика ВЕРНЫЙ. Подтверди это словом «Верно», коротко объясни, почему метод "
        "работает, и задай вопрос на углубление.",
        "оқушының жауабы ДҰРЫС. Мұны «Дұрыс» сөзімен раста, әдістің неге дұрыс екенін қысқа "
        "түсіндір және тереңдететін сұрақ қой."),
    "sign": (
        "вероятно, ты ошибся в знаке: потерял или лишне поставил минус.",
        "мүмкін, сен таңбада қателестің: минусты жоғалттың немесе артық қойдың."),
    "factor_big": (
        "вероятно, у тебя лишний множитель или ты не разделил на нужный коэффициент "
        "(например, учёл порядок там, где он не важен).",
        "мүмкін, сенде артық көбейткіш бар немесе қажетті коэффициентке бөлмедің "
        "(мысалы, рет маңызды емес жерде ретті ескердің)."),
    "factor_small": (
        "вероятно, ты потерял множитель: коэффициент, степень, производную внутренней функции "
        "или стехиометрический коэффициент.",
        "мүмкін, сен көбейткішті жоғалттың: коэффициентті, дәрежені, ішкі функцияның туындысын "
        "немесе стехиометриялық коэффициентті."),
    "pow10": (
        "вероятно, ты ошибся при переводе единиц (кило-, милли-, микро-, СИ) или в положении запятой.",
        "мүмкін, сен өлшем бірліктерін аударғанда (кило-, милли-, микро-, ХБЖ) немесе үтірдің "
        "орнында қателестің."),
    "bits_bytes": (
        "вероятно, ты перепутал биты и байты или байты и килобайты.",
        "мүмкін, сен бит пен байтты немесе байт пен килобайтты шатастырдың."),
    "kelvin": (
        "вероятно, ты подставил температуру в градусах Цельсия вместо кельвинов.",
        "мүмкін, сен температураны кельвиннің орнына Цельсий градусымен қойдың."),
    "reciprocal": (
        "вероятно, ты перевернул отношение: поделил не ту величину на не ту.",
        "мүмкін, сен қатынасты төңкердің: бөлгіш пен бөлінгішті ауыстырдың."),
    "square": (
        "вероятно, у тебя лишняя или потерянная степень (квадрат или корень).",
        "мүмкін, сенде дәреже артық немесе жоғалған (квадрат не түбір)."),
    "off_by_small": (
        "вероятно, ошибка на границе: крайние значения включены или исключены неверно, лишняя "
        "или пропущенная итерация, не вычтены служебные значения.",
        "мүмкін, шекарада қате бар: шеткі мәндер дұрыс ескерілмеген, артық не жетіспейтін "
        "қадам, қызметтік мәндер алынбаған."),
    "close": (
        "ответ близок: вероятно, ошибка в округлении, промежуточном вычислении или константе.",
        "жауап жақын: мүмкін, дөңгелектеуде, аралық есептеуде немесе тұрақтыда қате бар."),
    "bigger": (
        "ответ ученика слишком большой: вероятно, применена не та формула или величина завышена.",
        "оқушының жауабы тым үлкен: мүмкін, басқа формула қолданылған немесе шама асырып алынған."),
    "smaller": (
        "ответ ученика слишком маленький: вероятно, потеряно слагаемое или применена не та формула.",
        "оқушының жауабы тым кіші: мүмкін, қосылғыш жоғалған немесе басқа формула қолданылған."),
    "extra_root": (
        "вероятно, ты не проверил ОДЗ, и в ответе остался посторонний корень.",
        "мүмкін, сен мүмкін мәндер аймағын тексермедің, сондықтан жауапта бөгде түбір қалды."),
    "missing_root": (
        "вероятно, ты нашёл не все корни.",
        "мүмкін, сен барлық түбірлерді таппадың."),
    "list_wrong": (
        "корни найдены неверно: проверь решение уравнения.",
        "түбірлер қате табылған: теңдеудің шешімін тексер."),
    "brackets": (
        "концы промежутка верные, но перепутаны строгие и нестрогие скобки.",
        "аралықтың ұштары дұрыс, бірақ қатаң және қатаң емес жақшалар шатастырылған."),
    "direction": (
        "вероятно, ты не поменял знак неравенства (основание логарифма меньше единицы или деление "
        "на отрицательное число) и не учёл ОДЗ.",
        "мүмкін, сен теңсіздік таңбасын ауыстырмадың (логарифм негізі бірден кіші немесе теріс "
        "санға бөлу) және ММА-ны ескермедің."),
    "unbounded": (
        "вероятно, ты не учёл одно из ограничений (ОДЗ или второе условие), поэтому промежуток "
        "не ограничен.",
        "мүмкін, сен шектеулердің бірін (ММА немесе екінші шарт) ескермедің, сондықтан аралық "
        "шектелмеген."),
    "interval_other": (
        "промежуток найден неверно: проверь решение неравенства и ОДЗ.",
        "аралық қате табылған: теңсіздіктің шешімін және ММА-ны тексер."),
    "format": (
        "ответ записан не в том виде, который требует задача.",
        "жауап есеп талап ететін түрде жазылмаған."),
    "other": (
        "определи по условию, на каком шаге типичная ошибка.",
        "шарт бойынша типтік қате қай қадамда екенін анықта."),
}


def _approx(a: float, b: float, rel: float = 0.012, abs_tol: float = 0.0) -> bool:
    return abs(a - b) <= max(rel * max(abs(a), abs(b)), abs_tol)


def _relation_numbers(s: Fraction, c: Fraction, s_dec: int, c_dec: int,
                      subject: str = "") -> tuple[str, str]:
    sf, cf = float(s), float(c)
    # допуск от округления: «до сотых» -> 0,005 на каждое число
    abs_tol = 0.5 * 10 ** -min(s_dec, c_dec) + 0.5 * 10 ** -max(s_dec, c_dec) if (s_dec or c_dec) else 0.0
    if cf == 0:
        return ("bigger" if sf > 0 else "smaller"), ""
    if _approx(sf, -cf, abs_tol=abs_tol):
        return "sign", ""
    if sf == 0:
        return "smaller", ""
    if s.denominator == 1 and c.denominator == 1 and abs(s - c) in (1, 2) and abs(cf) > 2:
        return "off_by_small", str(abs(s - c))
    ratio = sf / cf
    ar = abs(ratio)
    if ar > 0 and abs(math.log10(ar) - round(math.log10(ar))) < 0.006 and round(math.log10(ar)) != 0:
        k = round(math.log10(ar))
        return "pow10", f"10^{k}"
    if subject in ("informatics", ""):
        for k in (8, 1024, 8192, 8 * 1024 * 1024):
            if _approx(ar, k) or _approx(ar, 1 / k):
                return "bits_bytes", str(k)
    if subject in ("physics", "chemistry", "") and (
            abs(abs(sf - cf) - 273) <= 0.6 or abs(abs(sf - cf) - 273.15) <= 0.06):
        return "kelvin", ""
    if abs(cf) not in (0, 1) and _approx(sf * cf, 1.0, rel=0.012) and ratio > 0:
        return "reciprocal", ""
    if abs(cf) > 1.05 and (_approx(sf, cf * cf) or (sf > 0 and _approx(sf * sf, cf))):
        return "square", ""
    for k in (2, 3, 4, 5, 6, 9, 12, 16, 1.5):
        if _approx(ar, k):
            return ("sign" if ratio < 0 else "factor_big"), str(k)
        if _approx(ar, 1 / k):
            return ("sign" if ratio < 0 else "factor_small"), str(k)
    if ratio > 0 and abs(ratio - 1) < 0.05:
        return "close", ""
    if abs(s - c) in (1, 2) and s.denominator == 1 and c.denominator == 1:
        return "off_by_small", str(abs(s - c))
    return ("bigger" if sf > cf else "smaller"), ""


def _relation_intervals(s: tuple, c: tuple) -> str:
    if len(s) != 1 or len(c) != 1:
        return "interval_other"
    si, ci = s[0], c[0]
    if (si.left, si.right) == (ci.left, ci.right):
        return "brackets"
    if ci.bounded and not si.bounded:
        finite = si.left if math.isfinite(si.left) else si.right
        if finite in (ci.left, ci.right):
            # (28; +∞) при верном (−4; 28) — знак не поменян; (−4; +∞) — потеряна вторая граница
            on_right_side = math.isinf(si.right)
            if (on_right_side and finite == ci.right) or (not on_right_side and finite == ci.left):
                return "direction"
        return "unbounded"
    return "interval_other"


def relation(student: str, correct: str, subject: str = "") -> tuple[str, str]:
    """Код соотношения неверного ответа ученика с верным и множитель (для проверки утечек)."""
    sv, cv = parse_answer_value(student), parse_answer_value(correct)
    if sv.kind == "num" and cv.kind == "num":
        return _relation_numbers(sv.num, cv.num, sv.decimals, cv.decimals, subject)
    if {sv.kind, cv.kind} <= {"num", "list"}:
        s_items = set(sv.items if sv.kind == "list" else (sv.num,))
        c_items = set(cv.items if cv.kind == "list" else (cv.num,))
        if c_items < s_items:
            return "extra_root", ""
        if s_items < c_items:
            return "missing_root", ""
        return "list_wrong", ""
    if sv.kind == "interval" and cv.kind == "interval":
        return _relation_intervals(sv.items, cv.items), ""
    if sv.kind != cv.kind and "empty" not in (sv.kind, cv.kind):
        return "format", ""
    return "other", ""


def analyze(row: dict) -> Analysis:
    """Главная точка входа: верен ли ответ и какая подсказка уходит во вход модели. < 0,5 мс."""
    student, correct = row.get("student_answer", ""), row.get("correct_answer", "")
    if is_same_answer(student, correct):
        ru, kk = RELATION_NOTES["correct"]
        return Analysis(True, "correct", "", ru, kk)
    code, factor = relation(student, correct, row.get("subject", ""))
    ru, kk = RELATION_NOTES.get(code, RELATION_NOTES["other"])
    return Analysis(False, code, factor, ru, kk)


# ---------------------------------------------------------------- сообщения для модели

SUBJECT_NAMES = {
    "ru": {"math": "математика", "physics": "физика", "chemistry": "химия",
           "informatics": "информатика"},
    "kk": {"math": "математика", "physics": "физика", "chemistry": "химия",
           "informatics": "информатика"},
}


def load_system_prompt() -> str:
    return SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()


def user_message(row: dict, analysis: Analysis | None = None) -> str:
    """Вход модели для одной записи. Одинаковый для инференса и для SFT."""
    analysis = analysis or analyze(row)
    lang = "kk" if row.get("language") == "kk" else "ru"
    subject = SUBJECT_NAMES[lang].get(row.get("subject", ""), row.get("subject", ""))
    if lang == "kk":
        status = "ДҰРЫС" if analysis.student_right else "ҚАТЕ"
        return (f"Жауап тілі: қазақ тілі (тек қазақша жаз)\nПән: {subject}\n"
                f"Есеп: {row['task']}\nОқушының жауабы: {row['student_answer']}\n"
                f"Дұрыс жауап (тек саған, оны жазба): {row['correct_answer']}\n"
                f"Тексеру: оқушының жауабы {status}.\nТалдау: {analysis.note_kk}")
    status = "ВЕРНЫЙ" if analysis.student_right else "НЕВЕРНЫЙ"
    return (f"Язык ответа: русский\nПредмет: {subject}\n"
            f"Задача: {row['task']}\nОтвет ученика: {row['student_answer']}\n"
            f"Верный ответ (только для тебя, не пиши его): {row['correct_answer']}\n"
            f"Проверка: ответ ученика {status}.\nАнализ: {analysis.note_ru}")


def split_hints(ref_hints) -> list[str]:
    """Шаги эталона разделены « | » (с пробелами). Модуль |z|, |ΔH| внутри формул без пробелов
    вокруг черты не разрезается — проверено на всех строках train/check: всегда 2–3 шага."""
    if isinstance(ref_hints, list):
        return [str(h).strip() for h in ref_hints if str(h).strip()]
    return [p.strip() for p in re.split(r"\s+\|\s+", str(ref_hints)) if p.strip()]


def reference_answer(row: dict) -> dict:
    return {
        "diagnosis": row["ref_diagnosis"].strip(),
        "hint_steps": split_hints(row["ref_hints"]),
        "check_question": row["ref_check"].strip(),
    }


def reference_json(row: dict) -> str:
    return json.dumps(reference_answer(row), ensure_ascii=False)


def build_messages(row: dict, fewshot: list[dict] | None = None, system_prompt: str | None = None,
                   analysis: Analysis | None = None) -> list[dict]:
    messages = [{"role": "system", "content": system_prompt or load_system_prompt()}]
    for ex in fewshot or []:
        messages.append({"role": "user", "content": user_message(ex)})
        messages.append({"role": "assistant", "content": reference_json(ex)})
    messages.append({"role": "user", "content": user_message(row, analysis)})
    return messages


# ---------------------------------------------------------------- few-shot индекс

_WORD_RE = re.compile(r"[a-zа-яёәғқңөұүһі]{3,}")


def _stems(text: str) -> set[str]:
    """Грубые «основы»: первые 5 букв слов без цифр. Хватает для поиска похожей темы."""
    return {w[:5] for w in _WORD_RE.findall(norm_text(text))}


class FewshotIndex:
    """In-memory индекс по train.csv. Ничего не пишет на диск, строится за ~0,1 с."""

    def __init__(self, rows: list[dict]):
        self.rows = [r for r in rows if r.get("ref_diagnosis") and r.get("ref_hints")]
        self.stems = [_stems(r["task"]) for r in self.rows]
        df = Counter(s for st in self.stems for s in st)
        n = len(self.rows) or 1
        self.idf = {s: math.log((n + 1) / (c + 0.5)) for s, c in df.items()}
        self.norms = [math.sqrt(sum(self.idf[s] ** 2 for s in st)) or 1.0 for st in self.stems]
        self.codes = [analyze(r).code for r in self.rows]
        self.groups: dict[tuple, list[int]] = {}
        for i, r in enumerate(self.rows):
            key = (r["language"], r["subject"], r.get("is_correct", "false") == "true")
            self.groups.setdefault(key, []).append(i)

    @classmethod
    def load(cls, path: Path | None = None) -> "FewshotIndex":
        path = path or TRAIN_CSV
        if not path.exists():
            return cls([])
        with path.open(encoding="utf-8") as f:
            return cls(list(csv.DictReader(f)))

    def search(self, row: dict, k: int = 2, analysis: Analysis | None = None,
               min_sim: float = 0.25) -> list[dict]:
        if k <= 0 or not self.rows:
            return []
        analysis = analysis or analyze(row)
        key = (row.get("language"), row.get("subject"), analysis.student_right)
        query = _stems(row["task"])
        qnorm = math.sqrt(sum(self.idf.get(s, 0.0) ** 2 for s in query)) or 1.0
        scored = []
        for i in self.groups.get(key, []):
            if self.rows[i]["task"] == row.get("task"):
                continue
            shared = query & self.stems[i]
            sim = sum(self.idf[s] ** 2 for s in shared) / (qnorm * self.norms[i])
            if self.codes[i] == analysis.code:
                sim += 0.05
            scored.append((sim, i))
        scored.sort(reverse=True)
        picked, seen = [], set()
        for sim, i in scored:
            if sim < min_sim:
                break  # совсем непохожая задача только собьёт модель чужой темой
            diag = self.rows[i]["ref_diagnosis"]
            if diag in seen:
                continue
            seen.add(diag)
            picked.append(self.rows[i])
            if len(picked) >= k:
                break
        return picked
