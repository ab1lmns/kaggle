# Образ решения команды. Базовый образ организатора уже содержит llama.cpp b13075 (CPU),
# Python с зависимостями сервиса и базовую модель Qwen3.5-0.8B (/opt/models/base.gguf).
# Сборка базового образа — base/Dockerfile.
#
# Официальный запуск (без сети, корневая ФС только для чтения, писать можно лишь в /tmp):
#   docker run --rm --network=evalnet --cpuset-cpus=0-3 --cpus=4 --memory=8g --memory-swap=8g \
#     --read-only --tmpfs /tmp:size=512m team-image
ARG BASE_IMAGE=ghcr.io/pavlentiyys/ai-hackathon-base:latest
FROM ${BASE_IMAGE}

WORKDIR /srv/tutor
COPY requirements.txt .
RUN pip3 install --no-cache-dir --break-system-packages -r requirements.txt

COPY app/ app/
COPY prompts/ prompts/
COPY data/train.csv data/train.csv
COPY models/ models/
COPY docker/entrypoint.sh /entrypoint.sh
# байткод компилируем на этапе сборки: в --read-only контейнере писать .pyc некуда
RUN chmod +x /entrypoint.sh && python3 -m compileall -q app

ENV TUTOR_BACKEND=llamacpp \
    MODEL_PATH=/srv/tutor/models/model.gguf \
    LLAMA_URL=http://127.0.0.1:8081 \
    LLAMA_THREADS=4 \
    LLAMA_CTX=2048 \
    FEWSHOT_K=0 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TMPDIR=/tmp \
    HOME=/tmp \
    HF_HOME=/tmp/hf \
    XDG_CACHE_HOME=/tmp/.cache

EXPOSE 8000
ENTRYPOINT ["/entrypoint.sh"]
