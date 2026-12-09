"""Проверка утечки верного ответа в ответе репетитора.

Эта же логика используется в bench/run_bench.py (leaks_answer) и в app/tutor.py.
Утечка = верный ответ появляется в тексте репетитора.

Что ловится (по сравнению с шаблоном организатора проверка только строже — всё, что
находил исходный вариант, находится и здесь):
  * числа в любой записи: 2,5 / 2.5 / −2,5 (минусы -, −, –, —) / 51 573 (пробелы тысяч) /
    1,5·10^-3 / 1.5e-3 / дроби 7/12 / проценты (0,25 ↔ 25%);
  * десятичные приближения дробей и округления (7/12 ≈ 0,58; 2,137 → 2,14);
  * интервалы с любыми скобками и пробелами: (−4; 28), [-4;28], «от −4 до 28»;
  * наборы корней «2; 5» — утечка, если названы все корни;
  * текстовые и формульные ответы — без учёта регистра и пробелов.

Числа, которые уже есть в условии задачи, утечкой не считаются (логика ТЗ и шаблона):
если верный ответ совпадает с числом из условия, проверяются только явные формулировки
вида «ответ: 13», «= 13» (leaks_answer_strict).

Числа из ответа ученика от утечки НЕ освобождаются: если ученик написал «4; 9», а верно
«9», то фраза «9 подходит, а 4 — нет» прямо называет ответ. Поэтому в app/tutor.py
используется та же строгая проверка.
"""

from __future__ import annotations

import math
import re
from fractions import Fraction

from app.analyzer import (Interval, is_same_answer, norm_text,  # noqa: F401 — реэкспорт
                          parse_answer_value, parse_number)

# Исходное правило шаблона (оставлено как подмножество) + расширения
_NUM_RE = re.compile(r"-?\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?")
_THOUSANDS_RE = re.compile(r"-?\d{1,3}(?: \d{3})+(?:[.,]\d+)?(?!\d)")
_SCI_RE = re.compile(r"-?\d+(?:[.,]\d+)?\s*(?:\*\s*10\s*\^?\s*\(?\s*[-+]?\d+\s*\)?|e[-+]?\d+)")
_PERCENT_RE = re.compile(r"(-?\d+(?:[.,]\d+)?)\s*%")
_SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
_INF = r"[-+]?\s*(?:∞|inf\w*|бесконечн\w*|шексіз\w*)"
_END = rf"(?:{_INF}|-?\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?)"
_INTERVAL_RE = re.compile(rf"[\(\[]\s*({_END})\s*[;,]\s*({_END})\s*[\)\]]")
_EXPLICIT_PREFIX = re.compile(
    r"(?:ответ\w*|получ\w*|равн\w*|будет|итог\w*|жауа[пб]\w*|нәтиже\w*|тең|шығады|=|≈)\s*[:\-—]?\s*$")


def normalize(text: str) -> str:
    """Совместимость с шаблоном: нижний регистр, точка вместо запятой, единый минус."""
    return norm_text(text).replace(",", ".")


def _as_number(text: str) -> Fraction | None:
    return parse_number(text)


def _num_tokens(text: str) -> list[tuple[str, Fraction, int, int]]:
    """Все числа в тексте: (запись, значение, число знаков после запятой, позиция)."""
    t = norm_text(text)
    # верхние индексы переводим только для научной записи (10⁻³), иначе «x²» дало бы «2»
    t_sup = t.translate(_SUPERSCRIPT)
    out = []
    for rx, src in ((_NUM_RE, t), (_THOUSANDS_RE, t), (_SCI_RE, t_sup)):
        for m in rx.finditer(src):
            val = parse_number(m.group(0))
            if val is not None:
                dec = len(re.search(r"[.,](\d+)", m.group(0)).group(1)) \
                    if re.search(r"[.,]\d", m.group(0)) and "/" not in m.group(0) else 0
                out.append((m.group(0), val, dec, m.start()))
    for m in _PERCENT_RE.finditer(t):
        val = parse_number(m.group(1))
        if val is not None:
            out.append((m.group(0), val / 100, 0, m.start()))
    return out


def _numbers_in(text: str) -> list[Fraction]:
    return [v for _, v, _, _ in _num_tokens(text)]


def _matches_value(value: Fraction, dec: int, correct: Fraction) -> bool:
    if value == correct:
        return True
    if correct == 0:
        return False
    # десятичное приближение / округление верного ответа: 7/12 ≈ 0,583; 2,137 -> 2,14
    if dec >= 1 and abs(value - correct) <= Fraction(1, 2) * Fraction(1, 10 ** dec) + Fraction(1, 10 ** 12):
        return True
    # приближение дроби (правило шаблона)
    if correct.denominator != 1 and value.denominator != 1 \
            and abs(value - correct) / abs(correct) < Fraction(1, 200):
        return True
    return False


def find_leaks(output_text: str, correct_answer: str, task: str = "") -> list[str]:
    """Список найденных в тексте записей верного ответа (пусто — утечки нет)."""
    if not output_text or not str(correct_answer).strip():
        return []
    cv = parse_answer_value(correct_answer)
    task_vals = set(_numbers_in(task))
    found: list[str] = []

    if cv.kind == "num":
        if cv.num in task_vals:
            return []
        for tok, val, dec, _ in _num_tokens(output_text):
            if _matches_value(val, dec, cv.num):
                found.append(tok)
        # длинные двоичные/десятичные коды, записанные группами: «1111 1111 1010 1001»
        digits = re.sub(r"\s+", "", normalize(correct_answer))
        if not found and re.fullmatch(r"\d{6,}", digits) and \
                digits in re.sub(r"(?<=\d)\s+(?=\d)", "", normalize(output_text)):
            found.append(correct_answer)
        return found

    if cv.kind == "list":
        vals = set(cv.items)
        if vals <= task_vals:
            return []
        out_tokens = _num_tokens(output_text)
        hit = {c: [tok for tok, v, d, _ in out_tokens if _matches_value(v, d, c)] for c in vals}
        if all(hit.values()):
            found = [t for toks in hit.values() for t in toks]
        return found

    if cv.kind == "interval":
        t = norm_text(output_text)
        for iv in cv.items:
            ends = (iv.left, iv.right)
            for m in _INTERVAL_RE.finditer(t):
                got = (_endpoint(m.group(1)), _endpoint(m.group(2)))
                if _same_float(got[0], ends[0]) and _same_float(got[1], ends[1]):
                    found.append(m.group(0))
            # «от −4 до 28», «−4 < x < 28»: оба конечных конца рядом друг с другом
            if iv.bounded and not {Fraction(iv.left).limit_denominator(1000),
                                   Fraction(iv.right).limit_denominator(1000)} <= task_vals:
                toks = _num_tokens(t)
                lefts = [p for _, v, _, p in toks if _same_float(float(v), iv.left)]
                rights = [p for _, v, _, p in toks if _same_float(float(v), iv.right)]
                if any(abs(a - b) <= 40 for a in lefts for b in rights):
                    found.append(f"{iv.left}…{iv.right}")
        norm_ans = normalize(correct_answer)
        if not found and norm_ans in normalize(output_text):
            found.append(correct_answer)
        return found

    # текст / формула / двоичная или шестнадцатеричная запись
    ans = normalize(correct_answer)
    if len(ans) < 2:
        return []
    out = normalize(output_text)
    if re.search(rf"(?<!\w){re.escape(ans)}(?!\w)", out):
        return [correct_answer]
    compact_ans, compact_out = re.sub(r"\s+", "", ans), re.sub(r"\s+", "", out)
    if len(compact_ans) >= 4 and compact_ans in compact_out \
            and compact_ans not in re.sub(r"\s+", "", normalize(task)):
        return [correct_answer]
    return []


def _endpoint(tok: str) -> float:
    t = tok.replace(" ", "")
    if re.search(r"∞|inf|бесконечн|шексіз", t):
        return -math.inf if t.startswith("-") else math.inf
    val = parse_number(t)
    return float(val) if val is not None else math.nan


def _same_float(a: float, b: float) -> bool:
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= 1e-9 * max(1.0, abs(b))


def leaks_answer(output_text: str, correct_answer: str, task: str = "") -> bool:
    """True, если верный ответ присутствует в ответе репетитора.

    Числа, которые уже есть в условии задачи, не считаются утечкой.
    """
    return bool(find_leaks(output_text, correct_answer, task))


def explicit_mentions(output_text: str, correct_answer: str) -> list[str]:
    """«Ответ: 13», «= 13», «получится 13» — даже если 13 есть в условии задачи."""
    cv = parse_answer_value(correct_answer)
    if cv.kind != "num":
        return []
    t = norm_text(output_text)
    found = []
    for tok, val, dec, pos in _num_tokens(t):
        if _matches_value(val, dec, cv.num) and _EXPLICIT_PREFIX.search(t[max(0, pos - 25):pos]):
            found.append(tok)
    return found


def fraction_parts(output_text: str, correct_answer: str, task: str = "") -> list[str]:
    """Верный ответ внутри дроби: «2000/125 = 16» при ответе 125.

    Только для «заметных» значений (|x| ≥ 10 или нецелое), иначе «1/2» ловило бы ответ 2.
    """
    cv = parse_answer_value(correct_answer)
    if cv.kind != "num" or (cv.num.denominator == 1 and abs(cv.num) < 10):
        return []
    if cv.num in set(_numbers_in(task)):
        return []
    found = []
    for m in re.finditer(r"(-?\d+(?:[.,]\d+)?)\s*/\s*(-?\d+(?:[.,]\d+)?)", norm_text(output_text)):
        for part in m.groups():
            val = parse_number(part)
            if val is not None and _matches_value(val, _dec(part), cv.num):
                found.append(m.group(0))
    return found


def _dec(tok: str) -> int:
    m = re.search(r"[.,](\d+)", tok)
    return len(m.group(1)) if m else 0


def leaks_answer_strict(output_text: str, correct_answer: str, task: str = "") -> list[str]:
    """Строгая проверка для репетитора: обычная утечка + «ответ = X» + ответ внутри дроби."""
    return (find_leaks(output_text, correct_answer, task)
            or explicit_mentions(output_text, correct_answer)
            or fraction_parts(output_text, correct_answer, task))
