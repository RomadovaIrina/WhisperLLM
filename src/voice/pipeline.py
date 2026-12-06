"""
Файл -> WAV -> сегменты -> БД -> WAV

"""

import io
import shutil
import tempfile
import uuid
import wave
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import numpy as np

from voice.audio.convert import to_wav, write_wav
from voice.audio.parallel import Progress, transcribe_parallel
from voice.audio.transcribe import load_model, transcribe
from voice.config import Settings
from voice.llm.embeddings import E5Embedder
from voice.transcript import db
from voice.transcript.models import Segment

Transcriber = Callable[..., list[Segment]]


def transcribe_file(
    file: Path,
    settings: Settings,
    model: str | None = None,
    language: str | None = None,
    workers: int | None = None,
    on_progress: Progress | None = None,
    keep_wav: Path | None = None,
) -> list[Segment]:
    """Сконвертировать файл в WAV и распознать

    keep_wav: куда записать WAV для прослушивания фрагментов.
    AudioConversionError, если файл не аудио.
    """
    model_name = model or settings.whisper_model

    language = language or settings.whisper_language or None
    workers = workers or settings.transcribe_workers
    with tempfile.TemporaryDirectory() as tmp:
        wav = to_wav(file, Path(tmp) / "audio.wav")
        # поддержка параллельной транскрипции
        if workers > 1:
            segments = transcribe_parallel(
                wav, model_name, workers, language, on_progress=on_progress
            )
        else:
            segments = transcribe(load_model(model_name), wav, language=language)
            if on_progress:
                on_progress(1, 1)
        if settings.diarize:
            from voice.audio.diarize import diarize, label_speakers  # нужен torch (extra)

            segments = label_speakers(segments, diarize(wav, settings.diarize_model))
        if keep_wav:
            keep_wav.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(wav, keep_wav)
    return segments


def audio_path(settings: Settings, transcript_id: int) -> Path:
    return settings.audio_dir / f"{transcript_id}.wav"


def pending_wav(settings: Settings) -> Path:
    """Куда записать WAV, пока у записи нет id"""
    return settings.audio_dir / f"new-{uuid.uuid4().hex}.wav"


def save_transcript(
    settings: Settings, filename: str, segments: list[Segment], wav: Path | None = None
) -> int:
    """Записать транскрипт в бд; WAV (если есть) переложить в data/audio/<id>.wav."""
    conn = db.connect(settings.db_path)
    try:
        transcript_id = db.save_transcript(conn, filename, segments)
    finally:
        conn.close()
    if wav and wav.exists():
        wav.replace(audio_path(settings, transcript_id))
    return transcript_id


def read_fragment(wav: Path, start: float, end: float) -> np.ndarray:
    """Фрагмент WAV [start, end) секунд как int16"""
    with wave.open(str(wav)) as f:
        rate, total = f.getframerate(), f.getnframes()
        first = int(min(max(start, 0.0) * rate, total))
        # end может быть float("inf") для последнего фрагмента
        last = int(min(max(end, 0.0) * rate, total))
        f.setpos(first)
        frames = f.readframes(max(0, last - first))
    return np.frombuffer(frames, dtype=np.int16)


def wav_bytes(samples: np.ndarray) -> bytes:
    """Отсчеты -> содержимое WAV-файла."""
    buffer = io.BytesIO()
    write_wav(buffer, samples)
    return buffer.getvalue()


@lru_cache(maxsize=2)
def get_embedder(model_id: str) -> E5Embedder | None:
    """Кэшированная модель e5 загружается только один раз,
    чтобы не тратить время на повторную загрузку
    """
    return E5Embedder(model_id) if model_id else None
