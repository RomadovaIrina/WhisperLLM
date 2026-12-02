from pathlib import Path

import httpx
import pytest
import respx

from voice import pipeline
from voice.audio.convert import AudioConversionError
from voice.cli import main
from voice.transcript import db
from voice.transcript.models import Segment

from .conftest import LLM_URL, FakeWhisperModel, completion_json


@pytest.fixture
def mocked_pipeline(monkeypatch: pytest.MonkeyPatch, fake_model: FakeWhisperModel) -> None:
    """Подменяем ffmpeg и загрузку модели — тест CLI не должен качать whisper."""
    monkeypatch.setattr(pipeline, "to_wav", lambda src, dst: src)
    monkeypatch.setattr(pipeline, "load_model", lambda name: fake_model)


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "voice" in capsys.readouterr().out


def test_missing_file_returns_error(tmp_path: Path) -> None:
    assert main(["transcribe", str(tmp_path / "nope.mp3")]) == 1


def test_unknown_format_is_rejected(audio_file: Path) -> None:
    with pytest.raises(SystemExit):
        main(["transcribe", str(audio_file), "--format", "docx"])


@pytest.mark.usefixtures("mocked_pipeline")
def test_transcribe_prints_and_saves(audio_file: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["transcribe", str(audio_file), "--format", "srt"]) == 0
    out = capsys.readouterr().out
    assert "00:00:00,000 --> 00:00:01,500" in out
    assert "Привет мир" in out

    conn = db.connect("data/voice.db")
    assert db.get_segments(conn, 1)[1] == Segment(1.5, 3.0, "Про погоду.")


@pytest.mark.usefixtures("mocked_pipeline")
def test_transcribe_to_file(audio_file: Path, tmp_path: Path) -> None:
    out = tmp_path / "result.md"
    assert main(["transcribe", str(audio_file), "--format", "md", "-o", str(out)]) == 0
    assert "**[00:01]** Про погоду." in out.read_text(encoding="utf-8")


def test_conversion_error(monkeypatch: pytest.MonkeyPatch, audio_file: Path) -> None:
    def broken(src: Path, dst: Path) -> Path:
        raise AudioConversionError("bad file")

    monkeypatch.setattr(pipeline, "to_wav", broken)
    assert main(["transcribe", str(audio_file)]) == 1


@pytest.mark.usefixtures("mocked_pipeline")
def test_search(audio_file: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["transcribe", str(audio_file)])
    capsys.readouterr()
    assert main(["search", "погоду"]) == 0
    assert "#1 [00:01] Про погоду." in capsys.readouterr().out
    assert main(["search", "самолёт"]) == 1


@pytest.fixture
def llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOICE_LLM_BASE_URL", LLM_URL)


@respx.mock
@pytest.mark.usefixtures("mocked_pipeline", "llm_env")
@pytest.mark.parametrize(
    ("command", "llm_answer", "output"),
    [
        # после ответа — фрагмент, на который сослалась модель (его и надо слушать)
        (
            ["ask", "1", "Что про погоду?"],
            "Про погоду [00:01].",
            "Про погоду [00:01].\n  [00:00-00:03] Привет мир Про погоду.",
        ),
        # тайм-коды пунктов и задач ставит код (по окну), а не модель
        (["summary", "1"], "- [05:00] Привет миру.", "- [00:00] Привет миру."),
        (["tasks", "1"], "ЗАДАЧА: узнать погоду", "- [00:00] узнать погоду"),
        (["tasks", "1"], "НЕТ", "Задач и поручений в записи не найдено."),
    ],
)
def test_llm_commands(
    audio_file: Path,
    capsys: pytest.CaptureFixture[str],
    command: list[str],
    llm_answer: str,
    output: str,
) -> None:
    main(["transcribe", str(audio_file)])
    capsys.readouterr()
    route = respx.post(f"{LLM_URL}/chat/completions").mock(
        return_value=httpx.Response(200, json=completion_json(llm_answer))
    )
    assert main(command) == 0
    assert capsys.readouterr().out == output + "\n"
    assert "Привет мир" in route.calls[0].request.content.decode()


@pytest.mark.usefixtures("llm_env")
def test_llm_command_unknown_transcript() -> None:
    assert main(["summary", "42"]) == 1


@respx.mock
@pytest.mark.usefixtures("mocked_pipeline", "llm_env")
def test_llm_command_server_down(audio_file: Path) -> None:
    main(["transcribe", str(audio_file)])
    respx.post(f"{LLM_URL}/chat/completions").mock(side_effect=httpx.ConnectError("refused"))
    assert main(["ask", "1", "вопрос"]) == 1
