"""Общие шаги для командной строки, HTTP API и веб-интерфейса.

Файл -> WAV -> сегменты -> база. WAV (16 кГц, моно) сохраняется рядом с базой как
data/audio/<id транскрипта>.wav: из него интерфейс вырезает фрагмент, на который ссылается ответ.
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

from voice.audio.convert import SAMPLE_RATE, to_wav
from voice.audio.parallel import transcribe_parallel
from voice.audio.transcribe import load_model, transcribe
from voice.config import Settings
from voice.llm.embeddings import E5Embedder
from voice.transcript import db
from voice.transcript.models import Segment

Progress = Callable[[int, int], None]  # (готово кусков, всего кусков)


def transcribe_file(
    file: Path,
    settings: Settings,
    model: str | None = None,
    language: str | None = None,
    workers: int | None = None,
    on_progress: Progress | None = None,
    keep_wav: Path | None = None,
) -> list[Segment]:
    """Сконвертировать файл в WAV и распознать: в одном процессе или в пуле (workers > 1).

    keep_wav — куда скопировать WAV для последующего прослушивания фрагментов.
    Бросает AudioConversionError, если файл не аудио.
    """
    model_name = model or settings.whisper_model
    language = language or settings.whisper_language
    workers = workers or settings.transcribe_workers
    with tempfile.TemporaryDirectory() as tmp:
        wav = to_wav(file, Path(tmp) / "audio.wav")
        if workers > 1:
            segments = transcribe_parallel(
                wav,
                model_name,
                workers,
                language,
                on_progress=lambda done, total, _: (
                    on_progress(done, total) if on_progress else None
                ),
            )
        else:
            segments = transcribe(load_model(model_name), wav, language=language)
            if on_progress:
                on_progress(1, 1)  # без пула весь файл — один кусок
        if keep_wav:
            keep_wav.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(wav, keep_wav)
    return segments


def audio_path(settings: Settings, transcript_id: int) -> Path:
    return settings.audio_dir / f"{transcript_id}.wav"


def pending_wav(settings: Settings) -> Path:
    """Куда положить WAV, пока у записи нет id. Имя уникальное: две транскрипции сразу
    (два терминала, CLI и веб-интерфейс) не перезапишут файлы друг друга."""
    return settings.audio_dir / f"new-{uuid.uuid4().hex}.wav"


def save_transcript(
    settings: Settings, filename: str, segments: list[Segment], wav: Path | None = None
) -> int:
    """Записать транскрипт в базу; WAV (если есть) переложить в data/audio/<id>.wav."""
    conn = db.connect(settings.db_path)
    try:
        transcript_id = db.save_transcript(conn, filename, segments)
    finally:
        conn.close()
    if wav and wav.exists():
        wav.replace(audio_path(settings, transcript_id))
    return transcript_id


def read_fragment(wav: Path, start: float, end: float) -> np.ndarray:
    """Кусок WAV [start, end) секунд как int16. Читается только нужная часть файла."""
    with wave.open(str(wav)) as f:
        rate, total = f.getframerate(), f.getnframes()
        first = int(min(max(start, 0.0) * rate, total))
        last = int(min(max(end, 0.0) * rate, total))  # end может быть float("inf") — до конца
        f.setpos(first)
        frames = f.readframes(max(0, last - first))
    return np.frombuffer(frames, dtype=np.int16)


def wav_bytes(samples: np.ndarray, rate: int = SAMPLE_RATE) -> bytes:
    """int16-отсчёты -> содержимое WAV-файла (для ответа HTTP)."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(samples.astype(np.int16).tobytes())
    return buffer.getvalue()


@lru_cache(maxsize=2)
def get_embedder(model_id: str) -> E5Embedder | None:
    """Один объект на процесс: модель e5 загружается при первом вопросе и остаётся в памяти.

    Пустое имя модели — эмбеддинги выключены, поиск по словам.
    """
    return E5Embedder(model_id) if model_id else None
