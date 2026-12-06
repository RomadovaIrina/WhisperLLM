from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import faster_whisper
import numpy as np
import pytest

from voice import pipeline
from voice.audio import parallel
from voice.audio.parallel import Chunk, plan_chunks, transcribe_chunk, transcribe_parallel
from voice.cli import main
from voice.transcript.models import Segment

from .conftest import FakeRawSegment, FakeWhisperModel


@pytest.mark.parametrize(
    ("speech", "expected"),
    [
        ([], []),
        # все влезает в 120 секунд — один кусок
        ([(1, 30), (31, 100)], [Chunk(1, 100)]),
        # третий участок вылез бы за 120 секунд — режем в паузе 100..105
        ([(0, 50), (51, 100), (105, 150)], [Chunk(0, 100), Chunk(105, 150)]),
        # участок длиннее лимита — отдельным куском, не режем посреди речи
        ([(0, 10), (20, 200), (201, 210)], [Chunk(0, 10), Chunk(20, 200), Chunk(201, 210)]),
    ],
)
def test_plan_chunks(speech: list[tuple[float, float]], expected: list[Chunk]) -> None:
    assert plan_chunks(speech, max_seconds=120) == expected


def test_transcribe_chunk_shifts_timestamps(monkeypatch: pytest.MonkeyPatch) -> None:
    model = FakeWhisperModel([FakeRawSegment(0.5, 2.0, " привет ")])
    monkeypatch.setattr(parallel, "_model", model)
    audio = np.zeros(16000, dtype=np.float32)
    # кусок начинается на 600-й секунде записи — тайм-коды сдвигаются на 600
    assert transcribe_chunk(audio, 600.0, "ru") == [Segment(600.5, 602.0, "привет")]
    assert model.calls[0]["language"] == "ru"


class ChunkModel:
    """Подмена модели в «процессе»: каждый кусок распознается как одна фраза с его длиной."""

    def transcribe(self, audio: np.ndarray, **kwargs: object) -> tuple[object, None]:
        seconds = len(audio) / 16000
        return iter([FakeRawSegment(0.0, seconds, f"кусок {seconds:g} с")]), None


def test_transcribe_parallel(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded: list[tuple[str, int]] = []

    def init(model_name: str, cpu_threads: int) -> None:
        loaded.append((model_name, cpu_threads))
        monkeypatch.setattr(parallel, "_model", ChunkModel())

    monkeypatch.setattr(parallel, "init_worker", init)
    monkeypatch.setattr(faster_whisper, "decode_audio", lambda *a, **k: np.zeros(16000 * 300))
    speech = [(0.0, 100.0), (110.0, 200.0), (205.0, 290.0)]
    monkeypatch.setattr(parallel, "find_speech", lambda audio, max_seconds: speech)

    progress: list[tuple[int, int]] = []
    segments = transcribe_parallel(
        Path("long.wav"),
        "base",
        workers=2,
        language="ru",
        on_progress=lambda done, total: progress.append((done, total)),
        pool=ThreadPoolExecutor,
    )
    # куски: 0-100 и 110-200 (вместе 200 > 120 — разрезаны в паузе), 205-290
    assert segments == [
        Segment(0.0, 100.0, "кусок 100 с"),
        Segment(110.0, 200.0, "кусок 90 с"),
        Segment(205.0, 290.0, "кусок 85 с"),
    ]
    assert progress == [(1, 3), (2, 3), (3, 3)]
    assert loaded == [("base", 4), ("base", 4)]  # модель — один раз на исполнителя


def test_cli_uses_parallel_with_workers(
    monkeypatch: pytest.MonkeyPatch, audio_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[tuple[str, int, str | None]] = []

    def fake_parallel(
        wav: Path, model: str, workers: int, language: str | None, **kw: object
    ) -> list[Segment]:
        calls.append((model, workers, language))
        return [Segment(0, 1, "параллельно")]

    monkeypatch.setattr(pipeline, "to_wav", lambda src, dst: src)
    monkeypatch.setattr(pipeline, "transcribe_parallel", fake_parallel)
    assert main(["transcribe", str(audio_file), "--workers", "4", "--language", "ru"]) == 0
    assert calls == [("base", 4, "ru")]
    assert "параллельно" in capsys.readouterr().out


def test_process_pool_uses_spawn() -> None:
    # в Docker (Linux) иначе был бы fork процесса с потоками сервера
    from voice.audio.parallel import process_pool

    assert process_pool.keywords["mp_context"].get_start_method() == "spawn"
