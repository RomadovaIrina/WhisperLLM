import subprocess
import wave
from pathlib import Path

import pytest

from voice.audio.convert import AudioConversionError, to_wav
from voice.audio.transcribe import load_model, transcribe
from voice.transcript.models import Segment

from .conftest import FakeWhisperModel


def fake_run(returncode: int, stderr: str = "") -> object:
    def run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, returncode, stdout="", stderr=stderr)

    return run


def test_to_wav_builds_ffmpeg_command(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    dst = to_wav(Path("in.mp3"), tmp_path / "out.wav")
    assert dst == tmp_path / "out.wav"
    assert calls[0][0] == "ffmpeg"
    assert ["-ac", "1", "-ar", "16000"] == calls[0][5:9]


def test_to_wav_ffmpeg_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(subprocess, "run", fake_run(1, "Invalid data found"))
    with pytest.raises(AudioConversionError, match="Invalid data"):
        to_wav(Path("in.mp3"), tmp_path / "out.wav")


def test_to_wav_without_ffmpeg_uses_pyav(
    monkeypatch: pytest.MonkeyPatch, audio_file: Path, tmp_path: Path
) -> None:
    def missing(cmd: list[str], **kwargs: object) -> None:
        raise FileNotFoundError("ffmpeg")

    monkeypatch.setattr(subprocess, "run", missing)
    dst = to_wav(audio_file, tmp_path / "out.wav")
    with wave.open(str(dst)) as f:
        assert (f.getnchannels(), f.getframerate(), f.getnframes()) == (1, 16000, 48000)


def test_to_wav_without_ffmpeg_bad_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def missing(cmd: list[str], **kwargs: object) -> None:
        raise FileNotFoundError("ffmpeg")

    monkeypatch.setattr(subprocess, "run", missing)
    bad = tmp_path / "notes.mp3"
    bad.write_text("это не аудио", encoding="utf-8")
    with pytest.raises(AudioConversionError, match="не удалось прочитать"):
        to_wav(bad, tmp_path / "out.wav")


def test_transcribe_with_fake_model(fake_model: FakeWhisperModel) -> None:
    segments = transcribe(fake_model, Path("a.wav"), language="ru")
    assert segments == [Segment(0.0, 1.5, "Привет мир"), Segment(1.5, 3.0, "Про погоду.")]
    assert fake_model.calls[0]["vad_filter"] is True
    assert fake_model.calls[0]["language"] == "ru"


@pytest.mark.slow
def test_real_tiny_model_on_silence(audio_file: Path) -> None:
    """Настоящая модель tiny: на тишине VAD должен отрезать всё и не выдумать текст."""
    segments = transcribe(load_model("tiny"), audio_file)
    assert segments == []


def test_load_model_prefers_local_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    from huggingface_hub.errors import LocalEntryNotFoundError

    from voice.audio import transcribe as module

    calls: list[dict[str, object]] = []

    def fake_model(name: str, **kwargs: object) -> str:
        calls.append(kwargs)
        if kwargs.get("local_files_only") and name == "small":
            raise LocalEntryNotFoundError("not cached")
        return name

    monkeypatch.setattr(module, "WhisperModel", fake_model)
    assert load_model("base", 4) == "base"
    assert calls == [
        {"local_files_only": True, "device": "cpu", "compute_type": "int8", "cpu_threads": 4}
    ]
    calls.clear()
    assert load_model("small") == "small"  # нет в кэше — второй вызов скачивает
    assert [c.get("local_files_only") for c in calls] == [True, None]
