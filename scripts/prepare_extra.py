"""Готовит доп. датасет команды (train_extra.csv) к SFT.

  python scripts/prepare_extra.py путь/к/train_extra.csv  # -> data/train_extra.csv

1. «Верно! Ты …» / «Дұрыс! Сен …» -> «Верно: ты …» / «Дұрыс: сен …» — как в эталонах жюри.
2. Выкидывает строки, где в эталоне встречается правильный ответ (даже если ученик ответил верно),
   например «Сколько граммов NaOH нужно, чтобы получить 2 моль?» при ответе 2.
3. Помечает source=extra (видно в статистике build_sft_dataset).
"""

from __future__ import annotations

import csv
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.analyzer import reference_answer  # noqa: E402
from app.leak import leaks_answer, leaks_answer_strict  # noqa: E402

PREFIX = re.compile(r"^(Верно|Дұрыс)!\s*(\S)")


def fix_prefix(text: str) -> str:
    return PREFIX.sub(lambda m: f"{m.group(1)}: {m.group(2).lower()}", text)


def main() -> None:
    src = Path(sys.argv[1])
    out = ROOT / "data" / "train_extra.csv"
    with src.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    why = Counter()
    kept = []
    for r in rows:
        r["ref_diagnosis"] = fix_prefix(r["ref_diagnosis"])
        a = reference_answer(r)
        text = " ".join([a["diagnosis"], *a["hint_steps"], a["check_question"]])
        if leaks_answer(text, r["correct_answer"], r["task"]) or leaks_answer_strict(text, r["correct_answer"], r["task"]):
            why["leak"] += 1
            continue
        r["source"] = "extra"
        kept.append(r)
        why["ok"] += 1
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(kept[0].keys()))
        w.writeheader()
        w.writerows(kept)
    print(f"{src.name}: {len(rows)} строк -> {len(kept)}; {dict(why)} -> {out}")


if __name__ == "__main__":
    main()
