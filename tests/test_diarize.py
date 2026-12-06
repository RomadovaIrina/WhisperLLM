import sqlite3
from pathlib import Path

import pytest

from voice import pipeline
from voice.audio import diarize
from voice.audio.diarize import Turn, label_speakers
from voice.config import Settings
from voice.llm.windows import group_windows
from voice.transcript import db
from voice.transcript.export import export
from voice.transcript.models import Segment

from .conftest import FakeWhisperModel


def test_each_phrase_gets_the_speaker_who_talks_longest_in_it() -> None:
    segments = [
        Segment(0.0, 4.0, "Привет."),
        Segment(4.0, 9.0, "Здравствуйте."),  # 1 с первого, 4 с второго говорящего
        Segment(9.0, 12.0, "Начнём."),
        Segment(20.0, 22.0, "Тишина."),  # здесь pyannote никого не услышал
    ]
    turns = [
        Turn(0.0, 5.0, "SPEAKER_01"),
        Turn(5.0, 9.0, "SPEAKER_00"),
        Turn(9.0, 12.0, "SPEAKER_01"),
    ]
    labeled = label_speakers(segments, turns)
    # номера — по порядку появления в записи, а не по меткам pyannote
    assert [s.speaker for s in labeled] == ["Спикер 1", "Спикер 2", "Спикер 1", ""]
    assert [s.text for s in labeled] == [s.text for s in segments]
    assert segments[0].speaker == ""  # исходные сегменты не меняются


def test_speakers_are_saved_and_old_database_gets_the_column(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)  # база из версии без диаризации
    old.executescript(
        "CREATE TABLE segments (id INTEGER PRIMARY KEY, transcript_id INTEGER NOT NULL, "
        "start_sec REAL NOT NULL, end_sec REAL NOT NULL, text TEXT NOT NULL);"
        "INSERT INTO segments (transcript_id, start_sec, end_sec, text) "
        "VALUES (99, 0, 1, 'старое');"
    )
    old.close()

    conn = db.connect(path)
    assert db.get_segments(conn, 99) == [Segment(0.0, 1.0, "старое")]
    new_id = db.save_transcript(conn, "new.wav", [Segment(0.0, 2.0, "Привет.", "Спикер 1")])
    assert db.get_segments(conn, new_id)[0].speaker == "Спикер 1"
    conn.close()


def test_exports_and_llm_windows_show_speakers() -> None:
    segments = [
        Segment(0.0, 2.0, "Привет.", "Спикер 1"),
        Segment(2.0, 4.0, "Как дела?", "Спикер 1"),
        Segment(4.0, 6.0, "Хорошо.", "Спикер 2"),
    ]
    assert export(segments[:1], "txt") == "[00:00] Спикер 1: Привет.\n"
    assert "Спикер 2: Хорошо." in export(segments, "srt")
    assert "<v Спикер 2>Хорошо." in export(segments, "vtt")
    # имя — только когда говорящий сменился
    assert group_windows(segments)[0].text == "Спикер 1: Привет. Как дела? Спикер 2: Хорошо."
    # без диаризации все как раньше
    assert export([Segment(0.0, 2.0, "Привет.")], "txt") == "[00:00] Привет.\n"


def test_transcribe_file_labels_speakers_when_enabled(
    monkeypatch: pytest.MonkeyPatch, audio_file: Path, fake_model: FakeWhisperModel
) -> None:
    calls: list[str] = []

    def fake_diarize(wav: Path, model: str) -> list[Turn]:
        calls.append(model)
        return [Turn(0.0, 100.0, "SPEAKER_00")]

    monkeypatch.setattr(pipeline, "to_wav", lambda src, dst: src)
    monkeypatch.setattr(pipeline, "load_model", lambda name: fake_model)
    monkeypatch.setattr(diarize, "diarize", fake_diarize)

    plain = pipeline.transcribe_file(audio_file, Settings())
    assert calls == [] and all(s.speaker == "" for s in plain)

    labeled = pipeline.transcribe_file(audio_file, Settings(diarize=True, diarize_model="m"))
    assert calls == ["m"]
    assert all(s.speaker == "Спикер 1" for s in labeled)
