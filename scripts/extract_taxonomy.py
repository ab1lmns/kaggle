"""Таксономия открытых данных: темы, типы ошибок, длины эталонов, казахские термины.

  python scripts/extract_taxonomy.py                 # -> data/taxonomy.json + сводка в консоль
  python scripts/extract_taxonomy.py --out other.json

Используется scripts/generate_synthetic.py: чтобы синтетика шла по НОВЫМ темам (не из этих 45),
повторяла стиль и длину эталонов и использовала академическую казахскую терминологию.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.analyzer import KAZAKH_LETTERS, analyze, split_hints  # noqa: E402

# Служебные казахские слова — в словарь терминов не берём
KK_STOP = set("""және мен бен пен да де та те ал бірақ немесе үшін бойынша деп егер онда сондықтан
сен сенің оны оның бұл осы сол ол олар бар жоқ емес керек болады болса болып бол қай қандай неше
нешеу қанша қалай неге не ма ме ба бе па пе ғой қой тек әр барлық бір екі үш төрт бес жоғары
төмен көп аз дұрыс қате жауап жауабы жауабың жауабын есеп есептің шартты шарт тап табу табыңыз
жаз жазып қой қойып тексер тексеріп ескер ескермедің ескерілмеген сенде""".split())
RU_STOP = set("""и в во на с со к по за из у о об от до для при над под это что как так ты твой
твоя если то же ли или а но не ни нужно надо можно все всё его её их он она они мы вы""".split())


def length_stats(values: list[int]) -> dict:
    values = sorted(values)
    return {"mean": round(statistics.mean(values), 1), "median": statistics.median(values),
            "p10": values[len(values) // 10], "p90": values[len(values) * 9 // 10],
            "max": values[-1]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(ROOT / "data" / "train.csv"))
    ap.add_argument("--check", default=str(ROOT / "data" / "check.csv"))
    ap.add_argument("--out", default=str(ROOT / "data" / "taxonomy.json"))
    ap.add_argument("--terms", type=int, default=80, help="сколько терминов на предмет")
    args = ap.parse_args()

    with open(args.train, encoding="utf-8") as f:
        train = list(csv.DictReader(f))
    with open(args.check, encoding="utf-8") as f:
        check = list(csv.DictReader(f))

    topics: dict[str, dict] = {}
    errors: dict[str, dict] = defaultdict(lambda: {"count": 0, "subjects": Counter(),
                                                   "topics": Counter(), "relation": Counter(),
                                                   "example_ru": "", "example_kk": ""})
    for r in train:
        t = topics.setdefault(r["topic"], {"subject": r["subject"], "level": r["level"], "count": 0,
                                           "error_types": Counter(), "example_task_ru": "",
                                           "example_task_kk": ""})
        t["count"] += 1
        if r["error_type"]:
            t["error_types"][r["error_type"]] += 1
        t.setdefault(f"example_task_{r['language']}", "")
        if not t[f"example_task_{r['language']}"]:
            t[f"example_task_{r['language']}"] = r["task"]
        if r["error_type"]:
            e = errors[r["error_type"]]
            e["count"] += 1
            e["subjects"][r["subject"]] += 1
            e["topics"][r["topic"]] += 1
            e["relation"][analyze(r).code] += 1
            if not e[f"example_{r['language']}"]:
                e[f"example_{r['language']}"] = r["ref_diagnosis"]

    lengths = defaultdict(lambda: defaultdict(list))
    for r in train:
        key = f"{r['language']}_{'correct' if r['is_correct'] == 'true' else 'wrong'}"
        hints = split_hints(r["ref_hints"])
        lengths[key]["diagnosis_chars"].append(len(r["ref_diagnosis"]))
        lengths[key]["hint_chars"].extend(len(h) for h in hints)
        lengths[key]["hints_count"].append(len(hints))
        lengths[key]["check_chars"].append(len(r["ref_check"]))
    length_summary = {k: {m: length_stats(v) for m, v in d.items()} for k, d in lengths.items()}

    # академические казахские термины: слова с казахскими буквами из kk-эталонов и условий
    kk_terms: dict[str, Counter] = defaultdict(Counter)
    ru_terms: dict[str, Counter] = defaultdict(Counter)
    for r in train:
        text = " ".join([r["task"], r["ref_diagnosis"], r["ref_hints"], r["ref_check"]]).lower()
        words = re.findall(r"[а-яёәғқңөұүһі]{4,}", text)
        if r["language"] == "kk":
            for w in words:
                if w not in KK_STOP and any(ch in KAZAKH_LETTERS for ch in w):
                    kk_terms[r["subject"]][w] += 1
        else:
            for w in words:
                if w not in RU_STOP:
                    ru_terms[r["subject"]][w] += 1

    check_topics = {r["topic"] for r in check}
    taxonomy = {
        "summary": {
            "train_rows": len(train), "check_rows": len(check),
            "languages": Counter(r["language"] for r in train),
            "subjects": Counter(r["subject"] for r in train),
            "is_correct": Counter(r["is_correct"] for r in train),
            "topics": len(topics), "error_types": len(errors) + 1,  # + пустой тип у верных ответов
            "unique_ref_diagnosis": len({r["ref_diagnosis"] for r in train}),
            "check_topics_not_in_train": sorted(check_topics - set(topics)),
        },
        "topics": {k: {**v, "error_types": dict(v["error_types"])} for k, v in sorted(topics.items())},
        "error_types": {k: {**v, "subjects": dict(v["subjects"]), "topics": dict(v["topics"]),
                            "relation": dict(v["relation"])} for k, v in sorted(errors.items())},
        "reference_lengths": length_summary,
        "kk_terms": {s: [w for w, _ in c.most_common(args.terms)] for s, c in sorted(kk_terms.items())},
        "ru_terms": {s: [w for w, _ in c.most_common(args.terms)] for s, c in sorted(ru_terms.items())},
    }
    Path(args.out).write_text(json.dumps(taxonomy, ensure_ascii=False, indent=1), encoding="utf-8")

    s = taxonomy["summary"]
    print(f"Строк train/check: {s['train_rows']}/{s['check_rows']}; темы: {s['topics']}; "
          f"типы ошибок: {s['error_types']} (вкл. пустой у верных); "
          f"уникальных ref_diagnosis: {s['unique_ref_diagnosis']}")
    print(f"Языки: {dict(s['languages'])}; предметы: {dict(s['subjects'])}; "
          f"is_correct: {dict(s['is_correct'])}")
    print(f"Тем check.csv, которых нет в train.csv: {len(s['check_topics_not_in_train'])}")
    for subj in sorted(kk_terms):
        print(f"  {subj}: {', '.join(taxonomy['kk_terms'][subj][:12])} ...")
    for key, d in sorted(length_summary.items()):
        print(f"  {key}: diagnosis≈{d['diagnosis_chars']['median']} симв., "
              f"шаг≈{d['hint_chars']['median']} симв., шагов≈{d['hints_count']['median']}, "
              f"вопрос≈{d['check_chars']['median']} симв.")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
