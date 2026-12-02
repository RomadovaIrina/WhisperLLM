import pytest

from voice.transcript.export import clock, export, srt_time, vtt_time
from voice.transcript.models import Segment


@pytest.mark.parametrize(
    ("seconds", "srt", "vtt", "short"),
    [
        (0, "00:00:00,000", "00:00:00.000", "00:00"),
        (75.5, "00:01:15,500", "00:01:15.500", "01:15"),
        (3725.25, "01:02:05,250", "01:02:05.250", "1:02:05"),
        (59.9996, "00:01:00,000", "00:01:00.000", "01:00"),  # округление не даёт "60 секунд"
    ],
)
def test_time_formats(seconds: float, srt: str, vtt: str, short: str) -> None:
    assert srt_time(seconds) == srt
    assert vtt_time(seconds) == vtt
    assert clock(seconds) == short


def test_srt(segments: list[Segment]) -> None:
    text = export(segments[:2], "srt")
    assert text == (
        "1\n00:00:00,000 --> 00:00:02,500\nПривет, сегодня обсудим погоду.\n\n"
        "2\n00:00:02,500 --> 00:01:01,000\nЗавтра обещают дождь и сильный ветер.\n\n"
    )


def test_vtt(segments: list[Segment]) -> None:
    text = export(segments[:1], "vtt")
    assert text == "WEBVTT\n\n00:00:00.000 --> 00:00:02.500\nПривет, сегодня обсудим погоду.\n\n"


def test_markdown(segments: list[Segment]) -> None:
    text = export(segments, "md", title="talk.mp3")
    assert text.startswith("# talk.mp3\n")
    assert "**[01:01]** Теперь про планы на неделю." in text


def test_txt(segments: list[Segment]) -> None:
    lines = export(segments, "txt").splitlines()
    assert lines[1] == "[00:02] Завтра обещают дождь и сильный ветер."


def test_unknown_format(segments: list[Segment]) -> None:
    with pytest.raises(ValueError, match="docx"):
        export(segments, "docx")
