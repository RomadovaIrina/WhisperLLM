from pathlib import Path

import pytest

from voice import cli, pipeline
from voice.config import Settings
from voice.llm.embeddings import E5Embedder
from voice.transcript.models import Segment

from .conftest import FakeWhisperModel


def test_transcribe_file_single_process(
    monkeypatch: pytest.MonkeyPatch, audio_file: Path, fake_model: FakeWhisperModel
) -> None:
    monkeypatch.setattr(pipeline, "to_wav", lambda src, dst: src)
    monkeypatch.setattr(pipeline, "load_model", lambda name: fake_model)
    progress: list[tuple[int, int]] = []
    segments = pipeline.transcribe_file(
        audio_file, Settings(), language="ru", on_progress=lambda d, t: progress.append((d, t))
    )
    assert len(segments) == 2
    assert progress == [(1, 1)]
    assert fake_model.calls[0]["language"] == "ru"


def test_transcribe_file_uses_pool_for_several_workers(
    monkeypatch: pytest.MonkeyPatch, audio_file: Path
) -> None:
    calls: list[tuple[object, ...]] = []

    def fake_parallel(wav: Path, model: str, workers: int, language: str | None, **kw: object):  # type: ignore[no-untyped-def]
        calls.append((model, workers, language))
        on_progress = kw["on_progress"]
        assert callable(on_progress)
        on_progress(1, 3)
        return [Segment(0.0, 1.0, "раз")]

    monkeypatch.setattr(pipeline, "to_wav", lambda src, dst: src)
    monkeypatch.setattr(pipeline, "transcribe_parallel", fake_parallel)
    progress: list[tuple[int, int]] = []
    settings = Settings(whisper_model="tiny", transcribe_workers=4)
    segments = pipeline.transcribe_file(
        audio_file, settings, on_progress=lambda d, t: progress.append((d, t))
    )
    assert segments == [Segment(0.0, 1.0, "раз")]
    assert calls == [("tiny", 4, None)]
    assert progress == [(1, 3)]


def test_get_embedder_is_shared() -> None:
    pipeline.get_embedder.cache_clear()
    assert pipeline.get_embedder("") is None
    first = pipeline.get_embedder("intfloat/multilingual-e5-small")
    assert isinstance(first, E5Embedder)  # модель еще не загружена: E5Embedder ленивый
    assert pipeline.get_embedder("intfloat/multilingual-e5-small") is first


def test_serve_command(monkeypatch: pytest.MonkeyPatch) -> None:
    import uvicorn

    calls: list[dict[str, object]] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: calls.append(kw))
    assert cli.main(["serve", "--port", "9000"]) == 0
    assert calls[0]["host"] == "127.0.0.1"
    assert calls[0]["port"] == 9000


def test_empty_language_means_autodetect(
    monkeypatch: pytest.MonkeyPatch, audio_file: Path, fake_model: FakeWhisperModel
) -> None:
    # VOICE_WHISPER_LANGUAGE= (пусто) — это "", а whisper ждет None, чтобы определить язык сам
    monkeypatch.setattr(pipeline, "to_wav", lambda src, dst: src)
    monkeypatch.setattr(pipeline, "load_model", lambda name: fake_model)
    pipeline.transcribe_file(audio_file, Settings(whisper_language=""))
    assert fake_model.calls[0]["language"] is None
