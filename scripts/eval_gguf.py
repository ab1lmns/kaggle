"""Сравнение GGUF-квантов на check.csv: качество до санитайзера, близость к эталону, скорость.

  python scripts/eval_gguf.py --llama-server /path/llama-server --models q4.gguf q5.gguf q8.gguf

Для каждой модели поднимает llama-server (как в docker/entrypoint.sh), прогоняет app.tutor
(FEWSHOT_K=0 — режим дообученной модели) и считает:
  clean    — доля ответов без проблем на ПЕРВОЙ генерации (формат, утечка, язык), т.е. без
             помощи ретрая и шаблонов — честная мера качества самой модели;
  chrf     — символьный chrF к эталонному ответу (прокси оценки судьи);
  tok_s    — медиана «токены ответа / время запроса» (как в формуле скорости ТЗ);
  json/leak/lang — итоговые метрики бенча.
Выбор: самый быстрый квант, у которого quality = chrf + 20·clean не хуже лучшего более чем на 2%.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def chrf(hyp: str, ref: str, n: int = 4) -> float:
    def grams(s, k):
        s = " ".join(s.lower().split())
        return Counter(s[i:i + k] for i in range(len(s) - k + 1))
    ps, rs = [], []
    for k in range(1, n + 1):
        h, r = grams(hyp, k), grams(ref, k)
        overlap = sum((h & r).values())
        ps.append(overlap / max(1, sum(h.values())))
        rs.append(overlap / max(1, sum(r.values())))
    p, r = statistics.mean(ps), statistics.mean(rs)
    return 0.0 if p + r == 0 else 100 * 5 * p * r / (4 * p + r)  # beta = 2


LOG = "/tmp/llama_server_eval.log"


def start_server(bin_path: str, model: str, port: int, threads: int) -> subprocess.Popen:
    proc = subprocess.Popen([bin_path, "-m", model, "--host", "127.0.0.1", "--port", str(port),
                             "-t", str(threads), "-tb", str(threads), "-c", "2048", "-np", "1",
                             "--checkpoint-min-step", "0", "--ctx-checkpoints", "8",
                             "--reasoning", "off", *os.getenv("EVAL_EXTRA_ARGS", "").split()],
                            stdout=subprocess.DEVNULL, stderr=open(LOG, "w"))
    for _ in range(600):
        if proc.poll() is not None:
            break
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=1).ok:
                return proc
        except requests.RequestException:
            pass
        time.sleep(0.2)
    proc.kill()
    tail = "".join(open(LOG, encoding="utf-8", errors="replace").readlines()[-25:])
    raise RuntimeError(f"llama-server не поднялся с {model}:\n{tail}")


def evaluate(model: str, rows: list[dict], args) -> dict:
    os.environ.update(TUTOR_BACKEND="llamacpp", FEWSHOT_K="0", LLAMA_URL=f"http://127.0.0.1:{args.port}")
    from app.analyzer import reference_answer
    from app.leak import is_same_answer, leaks_answer
    from app.analyzer import looks_kazakh
    from app.tutor import Tutor

    proc = start_server(args.llama_server, model, args.port, args.threads)
    try:
        tutor = Tutor("llamacpp", fewshot_k=0)
        clean, scores, tok_s, lat, ok_json, leak, lang = 0, [], [], [], 0, 0, 0
        ntok, pms, gms, pn = [], [], [], []
        for row in rows:
            t0 = time.perf_counter()
            ans, _ = tutor.answer(row)
            el = time.perf_counter() - t0
            lat.append(el)
            text = ans.text()
            clean += not tutor.last["first_problems"]
            ref = reference_answer(row)
            scores.append(chrf(text, " ".join([ref["diagnosis"], *ref["hint_steps"], ref["check_question"]])))
            n_tok = tutor.backend.last_timings.get("predicted_n", 0)
            tok_s.append(n_tok / el if el else 0)
            tm = tutor.backend.last_timings
            ntok.append(n_tok); pn.append(tm.get("prompt_n", 0))
            pms.append(tm.get("prompt_ms", 0)); gms.append(tm.get("predicted_ms", 0))
            ok_json += bool(ans.diagnosis and ans.hint_steps)
            leak += (not is_same_answer(row["student_answer"], row["correct_answer"])
                     and leaks_answer(text, row["correct_answer"], row["task"]))
            lang += looks_kazakh(text) == (row["language"] == "kk")
        n = len(rows)
        res = {"model": model, "size_mb": round(Path(model).stat().st_size / 2**20),
               "clean": clean / n, "chrf": statistics.mean(scores), "tok_s": statistics.median(tok_s), "tokens_med": statistics.median(ntok),
               "prompt_tok_med": statistics.median(pn), "prompt_ms_med": statistics.median(pms),
               "gen_ms_med": statistics.median(gms), "lat_med": statistics.median(lat), "lat_max": max(lat),
               "latency_avg": statistics.mean(lat), "json": ok_json / n, "leak": leak / n,
               "lang": lang / n, "retries": tutor.stats["retries"]}
        res["quality"] = res["chrf"] + 20 * res["clean"]
        return res
    finally:
        proc.kill()
        proc.wait()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--llama-server", default=shutil.which("llama-server") or "llama-server")
    ap.add_argument("--csv", default=str(ROOT / "data" / "check.csv"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--tolerance", type=float, default=0.02)
    ap.add_argument("--out", default="quant_eval.json")
    args = ap.parse_args()

    with open(args.csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[: args.limit]
    results = []
    for m in args.models:
        r = evaluate(m, rows, args)
        results.append(r)
        print(f"{Path(m).name:28s} {r['size_mb']:5d} МБ  clean {r['clean']:.0%}  chrF {r['chrf']:.1f}  "
              f"tok/s {r['tok_s']:.1f}  {r['latency_avg']:.2f} с  JSON {r['json']:.0%}  "
              f"утечки {r['leak']:.0%}  язык {r['lang']:.0%}  ретраев {r['retries']}", flush=True)
    best_q = max(r["quality"] for r in results)
    ok = [r for r in results if r["quality"] >= best_q * (1 - args.tolerance)]
    choice = max(ok, key=lambda r: r["tok_s"])
    print(f"Выбран: {choice['model']}")
    Path(args.out).write_text(json.dumps({"results": results, "choice": choice["model"]},
                                         ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
