"""Экспорт транскрипта в SRT / VTT / Markdown / TXT через шаблоны Jinja2."""

from jinja2 import Environment, PackageLoader

from voice.transcript.models import Segment

FORMATS = ["srt", "vtt", "md", "txt"]


def _split(seconds: float) -> tuple[int, int, int, int]:
    total_ms = round(seconds * 1000)
    hours, rest = divmod(total_ms, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    secs, ms = divmod(rest, 1000)
    return hours, minutes, secs, ms


def srt_time(seconds: float) -> str:
    """75.5 -> '00:01:15,500'"""
    h, m, s, ms = _split(seconds)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def vtt_time(seconds: float) -> str:
    """75.5 -> '00:01:15.500'"""
    h, m, s, ms = _split(seconds)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def clock(seconds: float) -> str:
    """Короткий тайм-код для людей: 75.5 -> '01:15', 3725 -> '1:02:05'."""
    h, m, s, _ = _split(seconds)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


env = Environment(loader=PackageLoader("voice.transcript", "templates"), keep_trailing_newline=True)
env.filters["srt_time"] = srt_time
env.filters["vtt_time"] = vtt_time
env.filters["clock"] = clock


def export(segments: list[Segment], fmt: str, title: str = "Транскрипт") -> str:
    if fmt not in FORMATS:
        raise ValueError(f"неизвестный формат: {fmt}")
    template = env.get_template(f"{fmt}.j2")
    return template.render(segments=segments, title=title)
