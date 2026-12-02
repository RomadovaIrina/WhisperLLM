"""Модели данных транскрипта."""

from dataclasses import dataclass


@dataclass
class Segment:
    """Кусок речи с тайм-кодами (в секундах от начала записи)."""

    start: float
    end: float
    text: str
