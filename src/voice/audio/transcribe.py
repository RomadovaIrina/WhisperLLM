"""Распознавание речи через faster-whisper с отсечением тишины (VAD)."""

import logging
import time
from pathlib import Path

from faster_whisper import WhisperModel

from voice.transcript.models import Segment

logger = logging.getLogger(__name__)


def load_model(name: str, cpu_threads: int = 0) -> WhisperModel:
    """Загрузить модель whisper (tiny / base / small) для CPU. При первом запуске скачивается.

    cpu_threads=0 — значение по умолчанию CTranslate2 (4 потока).
    Сначала берём модель из локального кэша без обращения к сети: иначе faster-whisper при каждой
    загрузке спрашивает Hugging Face о версии модели, и при плохой сети это подвисало до ~100 с
    (замечено на замерах с несколькими процессами — каждый грузит свою модель).
    """
    from huggingface_hub.errors import LocalEntryNotFoundError

    options = {"device": "cpu", "compute_type": "int8", "cpu_threads": cpu_threads}
    try:
        return WhisperModel(name, local_files_only=True, **options)
    except LocalEntryNotFoundError:
        logger.info("downloading whisper model", extra={"model": name})
        return WhisperModel(name, **options)


def transcribe(model: WhisperModel, wav: Path, language: str | None = None) -> list[Segment]:
    """Распознать WAV-файл и вернуть сегменты с тайм-кодами."""
    started = time.perf_counter()
    raw_segments, info = model.transcribe(str(wav), language=language, vad_filter=True)
    # raw_segments — генератор: распознавание реально идёт, пока мы по нему итерируемся
    segments = [Segment(start=s.start, end=s.end, text=s.text.strip()) for s in raw_segments]
    logger.info(
        "transcribed",
        extra={
            "file": str(wav),
            "language": info.language,
            "audio_seconds": round(info.duration, 2),
            "elapsed_seconds": round(time.perf_counter() - started, 2),
            "segments": len(segments),
        },
    )
    return segments
