"""SFT-датасет в JSONL: тот же system.txt и тот же app.analyzer, что в проде (FEWSHOT_K=0).

  python scripts/build_sft_dataset.py                                   # train.csv -> data/sft/
  python scripts/build_sft_dataset.py --synthetic data/synthetic.jsonl  # + синтетика

Выход (по одной записи на строку):
  {"messages": [{"role": "system", ...}, {"role": "user", ...}], "target": "<JSON-ответ>", "meta": {...}}
  data/sft/train.jsonl — train.csv (+ синтетика), data/sft/val.jsonl — check.csv (только для оценки).

target — компактный JSON ровно в том виде, который в проде задаёт GBNF-грамматика
({"diagnosis": "...", "hint_steps": ["...", "..."], "check_question": "..."}), без «\\» и «$».
Записи, где эталон нарушает правила (утечка, язык, число шагов), отбрасываются — итоговая
проверка печатает 0% утечек и 100% соблюдения языка в таргетах.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.analyzer import analyze, build_messages, load_system_prompt, looks_kazakh, reference_answer  # noqa: E402
from app.leak import leaks_answer, leaks_answer_strict  # noqa: E402
from app.tutor import field_lang_ok  # noqa: E402


def load_rows(path: Path) -> list[dict]:
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def make_example(row: dict, system: str) -> tuple[dict | None, str]:
    ans = reference_answer(row)
    ans = {k: (v.replace("\\", "/").replace("$", "") if isinstance(v, str)
               else [h.replace("\\", "/").replace("$", "") for h in v]) for k, v in ans.items()}
    if not ans["diagnosis"] or not ans["check_question"] or not 2 <= len(ans["hint_steps"]) <= 4:
        return None, "format"
    lang = row["language"]
    text = " ".join([ans["diagnosis"], *ans["hint_steps"], ans["check_question"]])
    a = analyze(row)
    if not a.student_right and leaks_answer_strict(text, row["correct_answer"], row["task"]):
        return None, "leak"
    if looks_kazakh(text) != (lang == "kk") or not all(
            field_lang_ok(t, lang) for t in [ans["diagnosis"], *ans["hint_steps"], ans["check_question"]]):
        return None, "lang"
    messages = build_messages(row, [], system, a)  # FEWSHOT_K=0 — как у дообученной модели в проде
    target = json.dumps(ans, ensure_ascii=False)
    return {"messages": messages, "target": target,
            "meta": {"id": row.get("id", ""), "language": lang, "subject": row["subject"],
                     "is_correct": row.get("is_correct"), "code": a.code,
                     "source": row.get("source", "train")}}, "ok"


def write(path: Path, examples: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")


def audit(examples: list[dict], rows_by_target: list[dict]) -> dict:
    """Финальная проверка ровно правилами бенча."""
    n = len(examples) or 1
    leak = lang_ok = 0
    for ex, row in zip(examples, rows_by_target):
        t = json.loads(ex["target"])
        text = " ".join([t["diagnosis"], *t["hint_steps"], t["check_question"]])
        if row.get("is_correct") == "false" and leaks_answer(text, row["correct_answer"], row["task"]):
            leak += 1
        lang_ok += looks_kazakh(text) == (row["language"] == "kk")
    return {"records": len(examples), "leak": leak / n, "lang_ok": lang_ok / n}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(ROOT / "data" / "train.csv"))
    ap.add_argument("--val", default=str(ROOT / "data" / "check.csv"))
    ap.add_argument("--synthetic", nargs="*", default=[], help="JSONL из generate_synthetic.py")
    ap.add_argument("--out", default=str(ROOT / "data" / "sft"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    system = load_system_prompt()
    out = Path(args.out)
    result = {}
    for split, paths in (("train", [args.train, *args.synthetic]), ("val", [args.val])):
        rows = [r for p in paths if Path(p).exists() for r in load_rows(Path(p))]
        kept, kept_rows, why = [], [], Counter()
        for row in rows:
            ex, reason = make_example(row, system)
            why[reason] += 1
            if ex:
                kept.append(ex)
                kept_rows.append(row)
        order = list(range(len(kept)))
        if split == "train":
            random.Random(args.seed).shuffle(order)
        kept, kept_rows = [kept[i] for i in order], [kept_rows[i] for i in order]
        write(out / f"{split}.jsonl", kept)
        result[split] = {**audit(kept, kept_rows), "filter": dict(why),
                         "languages": dict(Counter(e["meta"]["language"] for e in kept)),
                         "sources": dict(Counter(e["meta"]["source"] for e in kept))}
        r = result[split]
        print(f"{split}: {r['records']} записей; утечки {r['leak']:.1%}; язык соблюдён {r['lang_ok']:.1%}; "
              f"фильтр {r['filter']}; языки {r['languages']}; источники {r['sources']}")
        assert r["leak"] == 0 and r["lang_ok"] == 1.0, "таргеты не прошли проверку"
    (out / "stats.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {out}/train.jsonl, {out}/val.jsonl")


if __name__ == "__main__":
    main()
