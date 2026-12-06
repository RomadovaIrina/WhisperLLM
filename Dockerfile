# syntax=docker/dockerfile:1
FROM python:3.12-slim

# ffmpeg конвертирует загруженный файл в WAV 16 кГц моно (voice.audio.convert).
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy

# Сначала только зависимости — этот слой кэшируется, пока не меняется uv.lock.
# Скачанные пакеты uv лежат во внешнем кэше сборки, а не в образе (иначе образ +700 МБ).
# EXTRAS="--extra diarize" — с диаризацией (torch для CPU и pyannote; образ больше).
ARG EXTRAS=""
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project $EXTRAS

COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev $EXTRAS

# Приложение работает не от root. /data — база и WAV записей, /models — кэш Hugging Face
# (whisper и multilingual-e5 скачиваются при первом использовании). Оба каталога — тома
# в docker-compose.yml, чтобы записи и скачанные модели переживали пересоздание контейнера.
# Имя пользователя не «voice»: в Debian уже есть такая системная группа.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /data /models \
    && chown app:app /data /models
USER app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models \
    VOICE_DB_PATH=/data/voice.db \
    VOICE_AUDIO_DIR=/data/audio \
    VOICE_API_HOST=0.0.0.0 \
    VOICE_API_PORT=8000

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

# По умолчанию — веб-интерфейс и API. Другие команды передаются аргументами, например:
#   docker compose run --rm app transcribe /data/talk.mp3
ENTRYPOINT ["voice"]
CMD ["serve"]
