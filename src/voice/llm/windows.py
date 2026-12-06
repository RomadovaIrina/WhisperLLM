from dataclasses import dataclass

from voice.transcript.export import clock
from voice.transcript.models import Segment


@dataclass
class Window:
    start: float
    end: float
    text: str


def segments_in(windows: list[Window], segments: list[Segment]) -> list[Window]:
    """Сегменты whisper (обычно по фразе), которые лежат внутри этих окон, — тоже как окна.

    По ним код ищет точную ссылку. Сравнивать ответ с целым окном в 40 секунд хуже:
    в настоящей записи окно с нужной фразой среди других новостей проигрывало e5
    окну, где была похожая, но другая фраза.
    """
    return [
        Window(s.start, s.end, s.text)
        for s in segments
        if any(w.start <= s.start and s.end <= w.end for w in windows)
    ]


def group_windows(segments: list[Segment], max_seconds: float = 45.0) -> list[Window]:
    """Склеить подряд идущие сегменты в окна не длиннее max_seconds.

    Сегмент никогда не режется: если он сам длиннее max_seconds, он становится отдельным окном.
    """
    windows: list[Window] = []
    current: list[Segment] = []
    for seg in segments:
        if current and seg.end - current[0].start > max_seconds:
            windows.append(merge(current))
            current = []
        current.append(seg)
    if current:
        windows.append(merge(current))
    return windows


def merge(segments: list[Segment]) -> Window:
    parts, previous = [], ""
    for s in segments:
        if not s.text:
            continue
        # имя говорящего (если есть) — когда он сменился: модель видит, кто что сказал
        parts.append(f"{s.speaker}: {s.text}" if s.speaker and s.speaker != previous else s.text)
        previous = s.speaker
    return Window(start=segments[0].start, end=segments[-1].end, text=" ".join(parts))


def format_window(window: Window) -> str:
    return f"[{clock(window.start)}-{clock(window.end)}] {window.text}"


def format_windows(windows: list[Window]) -> str:
    return "\n".join(format_window(w) for w in windows)


def chunk_windows(windows: list[Window], max_chars: int) -> list[list[Window]]:
    """Разбить окна на группы, каждая из которых помещается в промпт (для длинных записей)."""
    chunks: list[list[Window]] = []
    current: list[Window] = []
    size = 0
    for w in windows:
        length = len(format_window(w)) + 1
        if current and size + length > max_chars:
            chunks.append(current)
            current = []
            size = 0
        current.append(w)
        size += length
    if current:
        chunks.append(current)
    return chunks
