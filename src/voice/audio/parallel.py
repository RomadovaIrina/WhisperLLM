"""Параллельная транскрипция длинных записей.

1. Декодируем запись в массив отсчётов (16 кГц, моно).
2. VAD из faster-whisper (Silero) находит участки речи; режем запись на куски по ~2 минуты
   только в паузах, чтобы не разрезать слово.
3. Куски распознаются в ProcessPoolExecutor: каждый процесс один раз загружает модель
   (initializer) и потом берёт куски по очереди.
4. Тайм-коды сегментов сдвигаются на начало куска — получаем время от начала исходной записи.

Почему процессы, а не потоки: каждому процессу — своя копия модели и свои потоки CTranslate2.
Цена — память: модель загружается в каждый процесс (см. замеры в benchmarks/parallel.md).
"""

import logging
import multiprocessing
import time
from collections.abc import Callable
from concurrent.futures import Executor, ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from voice.audio.convert import SAMPLE_RATE
from voice.transcript.models import Segment

logger = logging.getLogger(__name__)

Audio = npt.NDArray[np.float32]


@dataclass
class Chunk:
    start: float  # секунды от начала записи
    end: float


def plan_chunks(speech: list[tuple[float, float]], max_seconds: float) -> list[Chunk]:
    """Склеить участки речи в куски не длиннее max_seconds; границы — только в паузах.

    Участок речи длиннее max_seconds становится отдельным куском (VAD сам режет такие участки,
    если задать ему max_speech_duration_s).
    """
    chunks: list[Chunk] = []
    for start, end in speech:
        if chunks and end - chunks[-1].start <= max_seconds:
            chunks[-1].end = end
        else:
            chunks.append(Chunk(start, end))
    return chunks


def find_speech(audio: Audio, max_seconds: float) -> list[tuple[float, float]]:
    """Участки речи (начало, конец) в секундах — VAD Silero из faster-whisper."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    options = VadOptions(min_silence_duration_ms=500, max_speech_duration_s=max_seconds)
    stamps = get_speech_timestamps(audio, options)
    return [(s["start"] / SAMPLE_RATE, s["end"] / SAMPLE_RATE) for s in stamps]


# --- то, что выполняется в процессах-исполнителях ---

_model: Any = None  # своя модель в каждом процессе


def init_worker(model_name: str, cpu_threads: int) -> None:
    """Вызывается один раз при старте процесса: загрузить модель."""
    global _model
    from voice.audio.transcribe import load_model

    _model = load_model(model_name, cpu_threads)


def transcribe_chunk(audio: Audio, offset: float, language: str | None) -> list[Segment]:
    """Распознать кусок и перевести тайм-коды во время от начала исходной записи."""
    raw, _ = _model.transcribe(audio, language=language, vad_filter=True)
    return [Segment(offset + s.start, offset + s.end, s.text.strip()) for s in raw]


# --- то, что выполняется в основном процессе ---

# Процессы всегда запускаются заново (spawn), как на Windows. На Linux по умолчанию fork —
# копия родителя со всеми его потоками; в сервере (uvicorn, onnxruntime) это может зависнуть.
process_pool = partial(ProcessPoolExecutor, mp_context=multiprocessing.get_context("spawn"))

Progress = Callable[[int, int], None]  # (готово кусков, всего кусков)


def transcribe_parallel(
    wav: Path,
    model_name: str,
    workers: int,
    language: str | None = None,
    cpu_threads: int = 4,
    max_chunk_seconds: float = 120.0,
    on_progress: Progress | None = None,
    pool: Callable[..., Executor] = process_pool,
) -> list[Segment]:
    """Распознать запись в workers процессах. on_progress вызывается после каждого куска.

    language=None — каждый кусок определяет язык сам; для одноязычной записи лучше задать язык.
    pool — подменяется в тестах на ThreadPoolExecutor.
    """
    from faster_whisper import decode_audio

    started = time.perf_counter()
    audio: Audio = decode_audio(str(wav), sampling_rate=SAMPLE_RATE)
    chunks = plan_chunks(find_speech(audio, max_chunk_seconds), max_chunk_seconds)
    logger.info(
        "audio split",
        extra={
            "audio_seconds": round(len(audio) / SAMPLE_RATE, 1),
            "chunks": len(chunks),
            "workers": workers,
        },
    )

    segments: list[Segment] = []
    with pool(workers, initializer=init_worker, initargs=(model_name, cpu_threads)) as executor:
        futures = [
            executor.submit(
                transcribe_chunk,
                audio[int(c.start * SAMPLE_RATE) : int(c.end * SAMPLE_RATE)],
                c.start,
                language,
            )
            for c in chunks
        ]
        for done, future in enumerate(as_completed(futures), start=1):
            segments.extend(future.result())
            if on_progress:
                on_progress(done, len(chunks))

    segments.sort(key=lambda s: s.start)  # куски заканчиваются в произвольном порядке
    logger.info(
        "transcribed in parallel",
        extra={
            "segments": len(segments),
            "workers": workers,
            "elapsed_seconds": round(time.perf_counter() - started, 2),
        },
    )
    return segments
