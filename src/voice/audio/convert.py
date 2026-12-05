"""Конвертация любого аудио/видео в 16 кГц mono WAV.

Основной путь — ffmpeg. Если его нет в системе, файл декодируется через PyAV: это та же
библиотека ffmpeg, но внутри python-пакета av, который приходит вместе с faster-whisper.
"""

import logging
import subprocess
import wave
from pathlib import Path
from typing import BinaryIO

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000  # whisper работает с 16 кГц; так же хранятся WAV записей


class AudioConversionError(Exception):
    pass


def to_wav(src: Path, dst: Path) -> Path:
    """Сконвертировать src в WAV (16 кГц, моно) и записать в dst."""
    cmd = ["ffmpeg", "-y", "-i", str(src), "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), str(dst)]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError:
        logger.info("ffmpeg not found, decoding with PyAV", extra={"src": str(src)})
        return decode_with_av(src, dst)
    if result.returncode != 0:
        # последние строки stderr ffmpeg обычно объясняют, что не так с файлом
        raise AudioConversionError(result.stderr.strip()[-500:])
    logger.info("converted to wav", extra={"src": str(src), "dst": str(dst)})
    return dst


def decode_with_av(src: Path, dst: Path) -> Path:
    from faster_whisper import decode_audio

    try:
        audio = decode_audio(str(src), sampling_rate=SAMPLE_RATE)
    except Exception as e:  # PyAV бросает свои ошибки на битых и не-аудио файлах
        raise AudioConversionError(f"не удалось прочитать аудио: {e}") from e
    write_wav(dst, audio)
    logger.info("converted to wav", extra={"src": str(src), "dst": str(dst), "via": "pyav"})
    return dst


def write_wav(target: Path | BinaryIO, samples: np.ndarray) -> None:
    """Записать отсчёты в WAV 16 кГц моно (в файл или в буфер в памяти).

    float-отсчёты (от -1 до 1, так их отдаёт PyAV) переводятся в 16-битные целые.
    """
    if samples.dtype != np.int16:
        samples = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(target) if isinstance(target, Path) else target, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SAMPLE_RATE)
        f.writeframes(samples.tobytes())
