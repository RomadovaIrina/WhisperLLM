"""Настройки приложения.

Все значения читаются из переменных окружения (или из файла .env) с префиксом VOICE_,
например VOICE_LLM_BASE_URL=http://localhost:11434/v1. По требованиям курса адрес LLM-сервера
и имя модели нельзя зашивать в код — только через окружение.
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VOICE_", env_file=".env", extra="ignore")

    # LLM через OpenAI-совместимый API (Ollama, llama.cpp, vLLM, OpenRouter...)
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "qwen2.5:1.5b"
    # локальным серверам ключ не нужен, но клиент openai требует какое-то значение
    llm_api_key: str = "not-needed"
    llm_temperature: float = 0.2  # ниже — меньше фантазий, для ответов по тексту это важно
    llm_timeout: float = 300.0  # на CPU маленькая модель отвечает десятки секунд
    llm_max_tokens: int = 512  # потолок длины ответа: защита от зацикливания модели
    # сколько символов транскрипта влезает в промпт. ~6000 символов русского текста ≈ 2000-2500
    # токенов: помещается даже в контекст Ollama по умолчанию (num_ctx = 4096)
    llm_max_context_chars: int = 6000

    # Сегменты whisper склеиваются в окна такой длины (секунды) — по ним LLM ссылается на время
    window_seconds: float = 45.0

    # Семантический поиск окон для длинных записей. Пустая строка — поиск по словам вопроса.
    embedding_model: str = "intfloat/multilingual-e5-small"
    search_top_k: int = 4  # сколько самых близких к вопросу окон отдать модели

    # Распознавание речи
    whisper_model: str = "base"  # tiny / base / small
    whisper_language: str | None = None  # None — язык определяется автоматически
    # >1 — длинная запись режется по паузам и распознаётся в нескольких процессах.
    # Каждый процесс держит свою копию модели (см. benchmarks/parallel.md про память)
    transcribe_workers: int = 1

    # Хранилище
    db_path: Path = Path("data/voice.db")
    # WAV каждой записи (16 кГц, моно; час — около 115 МБ): из него проигрываются фрагменты
    audio_dir: Path = Path("data/audio")

    # HTTP API (voice serve)
    api_host: str = "127.0.0.1"  # 0.0.0.0 — принимать запросы с других машин (нужно в Docker)
    api_port: int = 8000
    max_upload_mb: int = 200  # как в задании; час mp3 — около 60 МБ, час WAV 16 кГц — около 115 МБ

    log_level: str = "INFO"


def get_settings() -> Settings:
    return Settings()
