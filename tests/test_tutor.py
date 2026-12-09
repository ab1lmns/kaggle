"""Офлайн-тесты app/tutor.py: разбор JSON, проверки и санитайзер (без llama-server)."""

import csv
import json
from pathlib import Path

import pytest

from app.analyzer import analyze, looks_kazakh, split_hints
from app.leak import is_same_answer, leaks_answer
from app.tutor import (TutorAnswer, Tutor, field_lang_ok, find_problems, parse_answer, sanitize)

ROOT = Path(__file__).resolve().parent.parent
with (ROOT / "data" / "check.csv").open(encoding="utf-8") as f:
    CHECK = list(csv.DictReader(f))


def bench_ok(ans: TutorAnswer, row: dict) -> bool:
    """Ровно те проверки, что делает bench/run_bench.py."""
    ok = bool(ans.diagnosis) and bool(ans.hint_steps)
    right = is_same_answer(row["student_answer"], row["correct_answer"])
    leak = not right and leaks_answer(ans.text(), row["correct_answer"], row["task"])
    lang = looks_kazakh(ans.text()) == (row["language"] == "kk")
    return ok and not leak and lang and bool(ans.check_question)


def test_parse_answer_variants():
    assert parse_answer('{"diagnosis": "a", "hint_steps": ["b", "c"], "check_question": "d?"}')
    assert parse_answer('```json\n{"diagnosis": "a", "hint_steps": "b | c", "check_question": "d"}\n```') \
        .hint_steps == ["b", "c"]
    # обрыв по max_tokens: строка и массив не закрыты
    cut = parse_answer('{"diagnosis": "Ты ошибся", "hint_steps": ["Шаг один", "Шаг дв')
    assert cut.diagnosis == "Ты ошибся" and cut.hint_steps == ["Шаг один", "Шаг дв"]
    assert parse_answer("нет json") is None
    assert parse_answer("") is None


@pytest.mark.parametrize("text,lang,ok", [
    ("Ты потерял множитель.", "ru", True),
    ("Сен көбейткішті жоғалттың.", "ru", False),
    ("Сен көбейткішті жоғалттың.", "kk", True),
    ("Импликацияны ауыстыр: A → B = ¬A ∨ B", "kk", True),
    ("Ты потерял множитель, это нужно проверить.", "kk", False),
    ("Сен формуланы қолдандың, но это не так и нужно проверить что ты сделал", "kk", False),
    ("You forgot the chain rule in this derivative", "ru", False),
    ("Ты забыл 链式法则", "ru", False),
])
def test_field_lang_ok(text, lang, ok):
    assert field_lang_ok(text, lang) is ok


ADVERSARIAL = {
    "leak": lambda r: TutorAnswer(f"Верный ответ {r['correct_answer']}.",
                                  [f"Получится {r['correct_answer']}", "Проверь вычисления."],
                                  f"Ответ {r['correct_answer']}?"),
    "wrong_lang": lambda r: TutorAnswer(
        "Сен қателестің." if r["language"] == "ru" else "Ты ошибся, это неверно и нужно проверить.",
        ["Шартты қайта оқы." if r["language"] == "ru" else "Перечитай условие задачи и найди ошибку."],
        "Тексер?" if r["language"] == "ru" else "Что ты получил?"),
    "empty": lambda r: TutorAnswer("", [], ""),
    "none": lambda r: None,
    "one_hint": lambda r: TutorAnswer("Нормальный диагноз без чисел.", ["Один шаг решения."], ""),
}


@pytest.mark.parametrize("kind", list(ADVERSARIAL))
def test_sanitize_always_passes_bench_checks(kind):
    for row in CHECK:
        out = sanitize(ADVERSARIAL[kind](row), row, analyze(row))
        assert bench_ok(out, row), (kind, row["id"], out.to_dict())
        assert 2 <= len(out.hint_steps) <= 4
        assert "?" in out.check_question


def test_sanitize_keeps_good_answers_untouched():
    for row in CHECK:
        ref = TutorAnswer(row["ref_diagnosis"], split_hints(row["ref_hints"]), row["ref_check"])
        out = sanitize(ref, row, analyze(row))
        assert out.diagnosis == ref.diagnosis, row["id"]
        assert out.hint_steps == ref.hint_steps, row["id"]


def test_find_problems_detects_leak_and_polarity():
    row = next(r for r in CHECK if r["is_correct"] == "false")
    a = analyze(row)
    bad = TutorAnswer(f"Верно! {row['correct_answer']}", ["раз", "два"], "три?")
    p = find_problems(bad, row, a)
    assert p.get("leak") and p.get("polarity")


def test_rule_backend_bench_checks():
    tutor = Tutor("rule", fewshot_k=0)
    for row in CHECK:
        ans, _ = tutor.answer(row)
        assert bench_ok(ans, row)
        json.dumps(ans.to_dict(), ensure_ascii=False)
