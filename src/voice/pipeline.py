"""Общие шаги для командной строки и HTTP API: файл -> сегменты, сегменты -> ответ LLM."""

import tempfile
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

from voice.audio.convert import to_wav
from voice.audio.parallel import transcribe_parallel
from voice.audio.transcribe import load_model, transcribe
from voice.config import Settings
from voice.llm.embeddings import E5Embedder
from voice.transcript.models import Segment

Progress = Callable[[int, int], None]  # (готово кусков, всего кусков)


def transcribe_file(
    file: Path,
    settings: Settings,
    model: str | None = None,
    language: str | None = None,
    workers: int | None = None,
    on_progress: Progress | None = None,
) -> list[Segment]:
    """Сконвертировать файл в WAV и распознать: в одном процессе или в пуле (workers > 1).

    Бросает AudioConversionError, если файл не аудио.
    """
    model_name = model or settings.whisper_model
    language = language or settings.whisper_language
    workers = workers or settings.transcribe_workers
    with tempfile.TemporaryDirectory() as tmp:
        wav = to_wav(file, Path(tmp) / "audio.wav")
        if workers > 1:
            return transcribe_parallel(
                wav,
                model_name,
                workers,
                language,
                on_progress=lambda done, total, _: (
                    on_progress(done, total) if on_progress else None
                ),
            )
        segments = transcribe(load_model(model_name), wav, language=language)
    if on_progress:
        on_progress(1, 1)  # без пула весь файл — один кусок
    return segments


@lru_cache(maxsize=2)
def get_embedder(model_id: str) -> E5Embedder | None:
    """Один объект на процесс: модель e5 загружается при первом вопросе и остаётся в памяти.

    Пустое имя модели — эмбеддинги выключены, поиск по словам.
    """
    return E5Embedder(model_id) if model_id else None
