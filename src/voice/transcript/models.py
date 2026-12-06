from dataclasses import dataclass


@dataclass
class Segment:
    """Кусок речи с тайм-кодами (в секундах от начала записи)."""

    start: float
    end: float
    text: str
    speaker: str = ""  # «Спикер 1», если включена диаризация (audio/diarize.py)
