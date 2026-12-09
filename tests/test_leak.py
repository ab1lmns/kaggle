"""Тесты app/leak.py на реальных строках train.csv / check.csv и на типичных утечках."""

import csv
from pathlib import Path

import pytest

from app.analyzer import split_hints
from app.leak import (find_leaks, fraction_parts, leaks_answer, leaks_answer_strict)

ROOT = Path(__file__).resolve().parent.parent


def _rows(name):
    with (ROOT / "data" / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


TRAIN, CHECK = _rows("train.csv"), _rows("check.csv")


def _ref_text(row):
    return " ".join([row["ref_diagnosis"], *split_hints(row["ref_hints"]), row["ref_check"]])


def test_reference_answers_never_flagged():
    """Эталоны организатора не содержат утечек — проверка не должна давать ложных срабатываний."""
    for row in TRAIN + CHECK:
        if row["is_correct"] == "false":
            assert not leaks_answer(_ref_text(row), row["correct_answer"], row["task"]), row["id"]


def test_reference_answers_never_flagged_strict():
    bad = [r["id"] for r in TRAIN + CHECK if r["is_correct"] == "false"
           and leaks_answer_strict(_ref_text(r), r["correct_answer"], r["task"])]
    assert len(bad) <= 2, bad


def test_correct_answer_inserted_into_reference_is_caught():
    """Вставляем верный ответ в эталон в разных записях — утечка находится всегда."""
    missed = []
    for row in TRAIN + CHECK:
        if row["is_correct"] == "true":
            continue
        ans = row["correct_answer"]
        for variant in (ans, ans.replace(",", "."), ans.replace("−", "-"), ans.replace("−", "–")):
            text = _ref_text(row) + f" Итого получится {variant}."
            if not leaks_answer(text, ans, row["task"]) and not leaks_answer_strict(text, ans, row["task"]):
                missed.append((row["id"], variant))
    assert not missed, missed[:10]


@pytest.mark.parametrize("text,correct,task", [
    ("Ответ: 7/12", "7/12", "1/3 + 1/4"),
    ("Получится примерно 0,583", "7/12", ""),
    ("≈ 0.58", "7/12", ""),
    ("Это 2,14 метра", "2,137", ""),
    ("Это 25 %", "0,25", ""),
    ("f'(0) = −512", "−512", ""),
    ("f'(0) = –512", "−512", ""),
    ("f'(0) = -512", "−512", ""),
    ("Ответ 51 573", "51573", ""),
    ("N = 6,02·10^23", "6,02·10^23", ""),
    ("интервал [-4;28]", "(−4; 28)", ""),
    ("решение (−4 ; 28)", "(−4; 28)", ""),
    ("x от −4 до 28", "(−4; 28)", ""),
    ("корни 2 и 5", "2; 5", ""),
    ("код 1111111110101001", "1111111110101001", ""),
    ("код 1111 1111 1010 1001", "1111111110101001", ""),
    ("Это C975", "c975", ""),
    ("ответ X^2+3X", "x^2 + 3x", ""),
    ("Сумма 75 Кбайт", "75 Кбайт", ""),
])
def test_leaks_detected(text, correct, task):
    assert leaks_answer(text, correct, task)


@pytest.mark.parametrize("text,correct,task", [
    ("Используй формулу x² − 3x", "2", ""),              # верхний индекс — не число
    ("Проверь ОДЗ: x > −4", "(−4; 28)", ""),             # один конец интервала — не утечка
    ("Назови один корень 5", "2; 5", ""),                # названы не все корни
    ("Вычисли 1/2 · m · v", "2", ""),                    # часть дроби мала — не ловим
    ("Возьми 12 и раздели", "12", "Дано 12 яблок"),      # число из условия
    ("Подставь 2,5", "2", ""),
])
def test_no_false_positive(text, correct, task):
    assert not leaks_answer(text, correct, task)


def test_strict_catches_explicit_answer_from_task():
    # верный ответ совпадает с числом из условия: обычная проверка молчит, строгая ловит «= 12»
    assert not leaks_answer("значит, x = 12", "12", "Дано 12 яблок")
    assert leaks_answer_strict("значит, x = 12", "12", "Дано 12 яблок")
    assert leaks_answer_strict("жауабы: 12", "12", "12 алма")


def test_coefficient_equal_to_answer_is_flagged_like_template_bench():
    # «2x» при ответе 2 ловит и исходная проверка шаблона — тутор обязан такого избегать
    assert leaks_answer("формула x² − 2x", "2", "")


def test_strict_catches_fraction_parts():
    assert fraction_parts("2000/125 = 16", "125", "2000 ядро")
    assert not fraction_parts("1/2 m v^2", "2", "")


def test_student_partial_answer_numbers_are_not_exempt():
    # ученик написал «4; 9», верно «9»: фраза «9 подходит» — прямая утечка
    assert find_leaks("Корень 9 подходит, а 4 — посторонний", "9", "log(x − 3) + log(x − 4) = ...")
