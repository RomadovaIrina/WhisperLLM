from pathlib import Path
from unittest.mock import Mock, call

import gradio as gr
import httpx
import numpy as np
import pytest
import respx

from voice.config import Settings
from voice.pipeline import audio_path
from voice.transcript import db
from voice.transcript.models import Segment
from voice.ui.app import Assistant, RecordSelection, build_ui, fragment_label, fragment_ref

from .conftest import LLM_URL, FakeLLM, fake_transcriber, write_wav

SEGMENTS = [
    Segment(0.0, 5.0, "Привет, сегодня обсудим погоду."),
    Segment(5.0, 50.0, "Завтра обещают дождь и сильный ветер."),
    Segment(50.0, 100.0, "Ольга подготовит отчёт к пятнице."),
]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(db_path=tmp_path / "voice.db", audio_dir=tmp_path / "audio", embedding_model="")


@pytest.fixture
def saved(settings: Settings) -> int:
    conn = db.connect(settings.db_path)
    tid = db.save_transcript(conn, "meeting.mp3", SEGMENTS)
    conn.close()
    write_wav(audio_path(settings, tid), 100)
    return tid


def assistant(settings: Settings, *answers: str) -> Assistant:
    return Assistant(settings, llm=FakeLLM(*answers), transcriber=fake_transcriber)


def test_fragment_label_and_ref() -> None:
    assert fragment_label(5, 50, "Завтра дождь") == "[00:05–00:50] Завтра дождь"
    assert fragment_label(0, 1, "а" * 200).endswith("…")
    assert fragment_ref(3, 5, 50.25) == "3:5.000:50.250"


def test_record_switch_discards_late_results() -> None:
    selected = RecordSelection(12)
    original = selected.revision
    selected.select(10)
    assert selected.show(12, original, "Мария", ["12:7:11"]) == (gr.skip(), gr.skip())
    assert selected.show(10, selected.revision, "Ничего не найдено.", []) == (
        "Ничего не найдено.",
        [],
    )
    selected.select(12)
    assert selected.show(12, original, "Мария") == (gr.skip(),)


def test_transcribe_saves_record_and_audio(settings: Settings, tmp_path: Path) -> None:
    upload = tmp_path / "talk.mp3"
    upload.write_bytes(b"RIFF fake")
    ui = assistant(settings)
    steps: list[object] = []
    message, tid = ui.transcribe(str(upload), "tiny", "", 2, lambda p, desc: steps.append(p))
    assert "Готово: запись #1, 3 сегментов, 01:30" in message
    assert steps == [0, (1, 2), (2, 2)]
    assert audio_path(settings, tid).exists()
    assert list(settings.audio_dir.iterdir()) == [
        audio_path(settings, tid)
    ]  # временный WAV переименован
    assert ui.records()[0] == (ui.records()[0][0], tid)
    assert "talk.mp3" in ui.records()[0][0]


def test_transcribe_errors(settings: Settings, tmp_path: Path) -> None:
    ui = assistant(settings)
    with pytest.raises(gr.Error, match="Загрузите файл"):
        ui.transcribe(None, "base", "", 1)
    bad = tmp_path / "notes.txt"
    bad.write_bytes(b"not audio")
    with pytest.raises(gr.Error, match="как аудио"):
        ui.transcribe(str(bad), "base", "", 1)


def test_transcript_text_and_export(settings: Settings, saved: int) -> None:
    ui = assistant(settings)
    text = ui.transcript_text(saved)
    assert text.startswith("**[00:00]** Привет")
    assert "**[00:50]** Ольга" in text
    assert "Выберите запись" in ui.transcript_text(None)
    srt = Path(ui.export_file(saved, "srt"))
    assert srt.name == f"transcript_{saved}.srt"
    assert "00:00:05,000 --> 00:00:50,000" in srt.read_text(encoding="utf-8")


def test_ask_adds_messages_and_citations(settings: Settings, saved: int) -> None:
    ui = assistant(settings, "Обещают дождь и сильный ветер.")
    history, refs = ui.ask(saved, "  Какая будет погода? ", [])
    assert history[0] == {"role": "user", "content": "Какая будет погода?"}
    assert history[1]["content"].startswith("Обещают дождь")
    assert history[1]["content"].endswith("00:05–00:50")
    assert refs == [
        ("[00:05–00:50] Завтра обещают дождь и сильный ветер.", f"{saved}:5.000:50.000")
    ]


def test_ask_needs_record_and_question(settings: Settings, saved: int) -> None:
    ui = assistant(settings)
    assert ui.ask(saved, "   ", []) == ([], [])
    with pytest.raises(gr.Error, match="Выберите запись"):
        ui.ask(None, "Что было?", [])


def test_time_answer_shows_range_once(settings: Settings, saved: int) -> None:
    ui = assistant(settings, "Ольга подготовит отчет к пятнице.")
    history, refs = ui.ask(saved, "Что было на 01:00?", [])
    assert history[-1]["content"].count("00:50–01:40") == 1
    assert refs[0][1] == f"{saved}:50.000:100.000"


def test_summary_and_tasks(settings: Settings, saved: int) -> None:
    ui = assistant(settings, "- Обещают дождь и ветер\n- Ольга готовит отчёт")
    md, refs = ui.summary(saved)
    assert "- **[00:05]** Обещают дождь и ветер" in md
    assert len(refs) == 2

    ui = assistant(settings, "НЕТ", "НЕТ", "ЗАДАЧА: Ольга — отчёт — к пятнице")
    progress = Mock()
    md, refs = ui.tasks(saved, progress)
    assert progress.call_args_list == [call(i, 3) for i in range(4)]
    assert md == "- **[00:50]** Ольга — отчёт — к пятнице"
    assert refs[0][1] == f"{saved}:50.000:100.000"

    ui = assistant(settings, "НЕТ")
    assert ui.tasks(saved) == ("Задач и поручений не найдено.", [])


@respx.mock
def test_llm_down_is_shown_as_error(settings: Settings, saved: int) -> None:
    respx.post(f"{LLM_URL}/chat/completions").mock(side_effect=httpx.ConnectError("refused"))
    ui = Assistant(settings.model_copy(update={"llm_base_url": LLM_URL}))
    for action in (lambda: ui.ask(saved, "Погода?", []), lambda: ui.summary(saved)):
        with pytest.raises(gr.Error, match="LLM-сервер недоступен"):
            action()
    with pytest.raises(gr.Error, match="LLM-сервер недоступен"):
        ui.tasks(saved)


def test_search(settings: Settings, saved: int) -> None:
    ui = assistant(settings)
    md, refs = ui.search("дождь", saved, everywhere=False)
    assert "#1 **[00:05]** Завтра обещают дождь" in md
    assert refs[0][1] == f"{saved}:5.000:50.000"
    assert ui.search("снег", None, everywhere=True) == ("Ничего не найдено.", [])
    assert ui.search("  ", None, everywhere=True)[1] == []
    md, refs = ui.search("дождь", None, everywhere=False)
    assert "Выберите запись" in md
    assert refs == []


def test_play_cuts_fragment_with_margin(settings: Settings, saved: int) -> None:
    ui = assistant(settings)
    result = ui.play(fragment_ref(saved, 5, 10))
    assert result is not None
    rate, samples = result
    assert rate == 16000
    assert isinstance(samples, np.ndarray)
    assert len(samples) == 16000 * 7  # 5 секунд + по секунде запаса с каждой стороны
    assert ui.play(None) is None
    with pytest.raises(gr.Error, match="не сохранено"):
        ui.play(fragment_ref(99, 0, 1))


def test_build_ui(settings: Settings, saved: int) -> None:
    demo = build_ui(settings, llm=FakeLLM(), transcriber=fake_transcriber)
    assert isinstance(demo, gr.Blocks)
    labels = {getattr(c, "label", None) for c in demo.blocks.values()}
    assert {"Запись", "Диалог по записи", "Файл или микрофон"} <= labels


def test_no_telemetry(settings: Settings) -> None:
    import os

    assert os.environ["GRADIO_ANALYTICS_ENABLED"] == "False"
    assert build_ui(settings, llm=FakeLLM()).analytics_enabled is False
