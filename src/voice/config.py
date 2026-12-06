from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VOICE_", env_file=".env", extra="ignore")

    # LLM через OpenAI-совместимый API (Ollama, llama.cpp, vLLM, OpenRouter...)
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "qwen2.5:1.5b"
    # Для лок-серверов openai требует какое-то значение
    llm_api_key: str = "not-needed"
    llm_temperature: float = 0.2  # температура ниже, чтобы отвечать по тексту
    llm_timeout: float = 300.0  # на CPU маленькая модель
    llm_max_tokens: int = 512  # защита от зацикливания модели
    # сколько символов транскрипта помещается в промпт
    llm_max_context_chars: int = 6000

    # Сегменты whisper склеиваются в окна window_seconds длины, по ним LLM ссылается на время
    window_seconds: float = 45.0

    # Семантический поиск окон для длинных записей
    embedding_model: str = "intfloat/multilingual-e5-small"
    search_top_k: int = 4  # сколько самых близких к вопросу окон выдать модели

    # Распознавание речи
    whisper_model: str = "base"  # tiny / base / small
    whisper_language: str | None = None  # None язык определяется автоматически
    transcribe_workers: int = 1
    # Кто говорит с помощью pyannote:
    # нужен uv sync --extra diarize и доступ к модели на HF
    diarize: bool = False
    diarize_model: str = "pyannote/speaker-diarization-community-1"

    # Хранилище
    db_path: Path = Path("data/voice.db")
    # WAV каждой записи (16 кГц, моно): из него проигрываются фрагменты
    audio_dir: Path = Path("data/audio")

    # HTTP API (voice serve)
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    max_upload_mb: int = 200

    log_level: str = "INFO"


def get_settings() -> Settings:
    return Settings()
