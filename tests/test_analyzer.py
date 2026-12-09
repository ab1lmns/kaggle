"""Тесты app/analyzer.py на реальных строках train.csv и check.csv."""

import csv
import time
from pathlib import Path

import pytest

from app.analyzer import (FewshotIndex, analyze, build_messages, is_same_answer, looks_kazakh,
                          parse_answer_value, parse_number, relation, user_message)

ROOT = Path(__file__).resolve().parent.parent


def _rows(name):
    with (ROOT / "data" / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


TRAIN, CHECK = _rows("train.csv"), _rows("check.csv")


@pytest.mark.parametrize("text,value", [
    ("2,5", 2.5), ("2.5", 2.5), ("−2,5", -2.5), ("–3", -3), ("7/12", 7 / 12), ("51 573", 51573),
    ("75 Кбайт", 75), ("12 м/с", 12), ("25%", 25), ("1,5·10^-3", 1.5e-3), ("1.5e-3", 1.5e-3),
    ("6,02×10²³", 6.02e23), ("≈ 0,58", 0.58), ("1111111110101001", 1111111110101001),
])
def test_parse_number(text, value):
    assert float(parse_number(text)) == pytest.approx(value)


@pytest.mark.parametrize("text", ["2x", "(−4; 28)", "4; 9", "sin x", "C975", ""])
def test_parse_number_rejects_non_numbers(text):
    assert parse_number(text) is None


@pytest.mark.parametrize("a,b,same", [
    ("0,5", "1/2", True), ("0.50", "0,5", True), ("−512", "-512", True), ("4; 9", "9; 4", True),
    ("(−4; 28)", "(-4;28)", True), ("(−4; 28)", "[−4; 28)", False), ("9", "4; 9", False),
    ("75 Кбайт", "75", True), ("11100111", "11100110", False), ("4/7", "0,57", False),
])
def test_is_same_answer(a, b, same):
    assert is_same_answer(a, b) is same


def test_is_same_matches_is_correct_on_all_rows():
    for row in TRAIN + CHECK:
        assert is_same_answer(row["student_answer"], row["correct_answer"]) == \
            (row["is_correct"] == "true"), row["id"]


@pytest.mark.parametrize("student,correct,subject,code", [
    ("−90", "90", "math", "sign"),
    ("18", "90", "math", "factor_small"),          # потеряна производная внутренней функции
    ("870", "435", "math", "factor_big"),          # порядок учтён там, где он не важен
    ("600", "75", "informatics", "bits_bytes"),    # Кбиты вместо Кбайт
    ("44", "11", "chemistry", "factor_big"),       # в химии ×4 — это не биты/байты
    ("32", "30", "informatics", "off_by_small"),   # маска подсети без двух служебных адресов
    ("2,5", "0,4", "physics", "reciprocal"),
    ("4500", "4,5", "physics", "pow10"),
    ("4; 9", "9", "math", "extra_root"),
    ("9", "4; 9", "math", "missing_root"),
    ("(28; +∞)", "(−4; 28)", "math", "direction"),
    ("[−4; 28]", "(−4; 28)", "math", "brackets"),
    ("(−4; +∞)", "(−4; 28)", "math", "unbounded"),
])
def test_relation(student, correct, subject, code):
    assert relation(student, correct, subject)[0] == code


def test_relation_matches_error_types_on_train():
    """Ключевые типы ошибок train.csv распознаются анализатором почти всегда."""
    expect = {"bits_vs_bytes": "bits_bytes", "log_domain": "extra_root",
              "log_base_less_one": "direction", "subnet_reserved": "off_by_small",
              "trig_roots_count": "off_by_small", "mass_fraction_index": "factor_small",
              "chain_rule": "factor_small", "faraday_charge_number": "factor_big"}
    for etype, code in expect.items():
        rows = [r for r in TRAIN if r["error_type"] == etype]
        hit = sum(analyze(r).code == code for r in rows)
        assert hit / len(rows) >= 0.85, (etype, hit, len(rows))


def test_analyze_is_fast():
    start = time.perf_counter()
    for row in TRAIN:
        analyze(row)
    per_row_ms = (time.perf_counter() - start) / len(TRAIN) * 1000
    assert per_row_ms < 0.5


def test_notes_have_no_digits_and_right_language():
    for row in TRAIN[:300]:
        a = analyze(row)
        assert not any(ch.isdigit() for ch in a.note_ru + a.note_kk)
        assert not looks_kazakh(a.note_ru)
        assert looks_kazakh(a.note_kk)


def test_user_message_language_and_status():
    for row in CHECK:
        msg = user_message(row)
        assert looks_kazakh(msg) == (row["language"] == "kk")
        right = row["is_correct"] == "true"
        if row["language"] == "kk":
            assert ("ДҰРЫС" in msg) == right
        else:
            assert ("ученика ВЕРНЫЙ" in msg) == right


def test_build_messages_structure():
    msgs = build_messages(CHECK[0], TRAIN[:2], "SYS")
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user"]


def test_fewshot_index_same_lang_subject_status():
    idx = FewshotIndex.load()
    for row in CHECK:
        ex = idx.search(row, 2)
        assert 1 <= len(ex) <= 2
        for e in ex:
            assert e["language"] == row["language"]
            assert e["subject"] == row["subject"]
            assert e["is_correct"] == row["is_correct"]
            assert e["task"] != row["task"]
        assert ex[0]["topic"] == row["topic"]  # в check.csv все темы есть в train.csv


def test_fewshot_index_skips_unrelated_topic():
    idx = FewshotIndex.load()
    row = {"language": "ru", "subject": "physics", "student_answer": "3", "correct_answer": "5",
           "task": "Электромагнитная волна в вакууме имеет длину λ. Какова индукция поля Вселенной?"}
    ex = idx.search(row, 2)
    assert all(e["subject"] == "physics" for e in ex)
    row["task"] = "Абракадабра квазичастица ортогональный тензор гиперповерхность"
    assert idx.search(row, 2) == []


def test_parse_interval_union():
    v = parse_answer_value("(−∞; 2] ∪ [5; +∞)")
    assert v.kind == "interval" and len(v.items) == 2
