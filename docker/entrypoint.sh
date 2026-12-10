#!/usr/bin/env bash
# Запускает llama-server с моделью и HTTP-сервис репетитора на порту 8000.
# Работает при --read-only: ничего не пишет на диск (только stdout/stderr; TMPDIR=/tmp).
set -euo pipefail

if [ ! -f "${MODEL_PATH}" ]; then
  if [ -n "${BASE_MODEL_PATH:-}" ] && [ -f "${BASE_MODEL_PATH}" ]; then
    echo "Нет ${MODEL_PATH} — запускаю базовую модель без дообучения (${BASE_MODEL_PATH})" >&2
    MODEL_PATH="${BASE_MODEL_PATH}"
  else
    echo "Нет модели ${MODEL_PATH}: положите GGUF-файл в models/model.gguf (см. README)" >&2
    exit 1
  fi
fi

LLAMA_BIN="${LLAMA_BIN:-/app/llama-server}"
command -v "${LLAMA_BIN}" >/dev/null 2>&1 || LLAMA_BIN="$(command -v llama-server)"

# Флаги, которые есть не во всех сборках, добавляем только если llama-server их знает.
HELP="$("${LLAMA_BIN}" --help 2>&1 || true)"
EXTRA=()
has_flag() { grep -q -- "$1" <<<"${HELP}"; }
# Qwen3.5 — гибрид (линейное внимание + полное): KV-shift (--cache-reuse) для неё не работает,
# а общий префикс (системный промпт) переиспользуется через контрольные точки контекста.
has_flag "--checkpoint-min-step" && EXTRA+=(--checkpoint-min-step 0)
has_flag "--ctx-checkpoints"     && EXTRA+=(--ctx-checkpoints 8)
has_flag "--cache-reuse"         && EXTRA+=(--cache-reuse 64)  # для обычных трансформеров
has_flag "--reasoning "          && EXTRA+=(--reasoning off)    # thinking выключен и на сервере
# Flash attention явно: на CPU, 4 потока, check.csv: on 51 tok/s против off 41 (ответы те же)
has_flag "--flash-attn"          && EXTRA+=(--flash-attn on)

"${LLAMA_BIN}" -m "${MODEL_PATH}" --host 127.0.0.1 --port 8081 \
  -t "${LLAMA_THREADS}" -tb "${LLAMA_THREADS}" -c "${LLAMA_CTX:-2048}" -np 1 \
  "${EXTRA[@]}" --log-disable &
LLAMA_PID=$!

# ждём, пока модель загрузится (лимит по ТЗ — 60 секунд); опрашиваем часто, чтобы стартовать быстрее
for _ in $(seq 1 300); do
  curl -sf http://127.0.0.1:8081/health >/dev/null && break
  kill -0 "${LLAMA_PID}" 2>/dev/null || { echo "llama-server завершился при старте" >&2; exit 1; }
  sleep 0.2
done

exec python3 -m uvicorn app.server:app --host 0.0.0.0 --port 8000 --no-access-log
