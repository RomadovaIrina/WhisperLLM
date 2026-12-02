import pytest

from voice.llm.windows import Window, chunk_windows, format_window, format_windows, group_windows
from voice.transcript.models import Segment


def make_segments(n: int, length: float = 10.0) -> list[Segment]:
    return [Segment(i * length, (i + 1) * length, f"фраза {i}") for i in range(n)]


@pytest.mark.parametrize(
    ("max_seconds", "expected"),
    [
        (45, [(0, 40), (40, 80), (80, 100)]),  # по 4 сегмента по 10 с
        (30, [(0, 30), (30, 60), (60, 90), (90, 100)]),
        (1000, [(0, 100)]),
        (5, [(i * 10, (i + 1) * 10) for i in range(10)]),  # сегмент длиннее окна не режется
    ],
)
def test_group_windows(max_seconds: float, expected: list[tuple[float, float]]) -> None:
    windows = group_windows(make_segments(10), max_seconds)
    assert [(w.start, w.end) for w in windows] == expected


def test_group_joins_text_and_handles_empty() -> None:
    windows = group_windows([Segment(0, 1, "Привет"), Segment(1, 2, ""), Segment(2, 3, "мир")])
    assert windows == [Window(0, 3, "Привет мир")]
    assert group_windows([]) == []


def test_format() -> None:
    w = Window(750, 795.4, "текст")
    assert format_window(w) == "[12:30-13:15] текст"
    assert format_windows([w, w]).count("\n") == 1


def test_chunk_windows() -> None:
    windows = [Window(i, i + 1, "x" * 50) for i in range(10)]  # ~65 символов на окно
    chunks = chunk_windows(windows, max_chars=200)
    assert [len(c) for c in chunks] == [3, 3, 3, 1]
    assert sum(chunks, []) == windows
    assert chunk_windows([], 100) == []
