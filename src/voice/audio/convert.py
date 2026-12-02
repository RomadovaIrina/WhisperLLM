"""Конвертация любого аудио/видео в 16 кГц mono WAV через ffmpeg."""

import logging
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000


class AudioConversionError(Exception):
    pass


def to_wav(src: Path, dst: Path) -> Path:
    """Сконвертировать src в WAV (16 кГц, моно) и записать в dst."""
    cmd = ["ffmpeg", "-y", "-i", str(src), "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), str(dst)]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError as e:
        raise AudioConversionError("ffmpeg не найден, установите его и добавьте в PATH") from e
    if result.returncode != 0:
        # последние строки stderr ffmpeg обычно объясняют, что не так с файлом
        raise AudioConversionError(result.stderr.strip()[-500:])
    logger.info("converted to wav", extra={"src": str(src), "dst": str(dst)})
    return dst
