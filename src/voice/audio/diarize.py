"""Диаризация через pyannote нужен доступ в Hugging Face и токен"""

import logging
import time
import wave
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from voice.transcript.models import Segment

logger = logging.getLogger(__name__)


@dataclass
class Turn:
    start: float
    end: float
    speaker: str  # метка pyannote: SPEAKER_00, SPEAKER_01, ...


@lru_cache(maxsize=1)
def load_pipeline(model: str) -> Any:
    from pyannote.audio import Pipeline

    return Pipeline.from_pretrained(model)


def diarize(wav: Path, model: str) -> list[Turn]:
    import torch

    started = time.perf_counter()
    with wave.open(str(wav)) as f:
        rate = f.getframerate()
        samples = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)
    # Массив отсчетов позволяет обойтись без декодера torchcodec.
    waveform = torch.from_numpy(samples.astype(np.float32) / 32768.0).unsqueeze(0)
    output = load_pipeline(model)({"waveform": waveform, "sample_rate": rate})
    annotation = output.exclusive_speaker_diarization
    turns = [
        Turn(segment.start, segment.end, label)
        for segment, _, label in annotation.itertracks(yield_label=True)
    ]
    logger.info(
        "diarized",
        extra={
            "turns": len(turns),
            "speakers": len({t.speaker for t in turns}),
            "audio_seconds": round(len(samples) / rate, 1),
            "seconds": round(time.perf_counter() - started, 1),
        },
    )
    return turns


def label_speakers(segments: list[Segment], turns: list[Turn]) -> list[Segment]:
    """Фраза получает метку спикера с наибольшим пересечением по времени."""
    names: dict[str, str] = {}
    labeled = []
    for seg in segments:
        overlap: dict[str, float] = defaultdict(float)
        for t in turns:
            overlap[t.speaker] += max(0.0, min(seg.end, t.end) - max(seg.start, t.start))
        best = max(overlap, key=lambda s: overlap[s], default=None)
        speaker = ""
        if best is not None and overlap[best] > 0:
            speaker = names.setdefault(best, f"Спикер {len(names) + 1}")
        labeled.append(replace(seg, speaker=speaker))
    return labeled
