import sqlite3

import pytest

from voice.transcript import db
from voice.transcript.models import Segment


@pytest.fixture
def conn() -> sqlite3.Connection:
    return db.connect(":memory:")


def test_save_and_get(conn: sqlite3.Connection, segments: list[Segment]) -> None:
    transcript_id = db.save_transcript(conn, "talk.mp3", segments)
    assert db.get_segments(conn, transcript_id) == segments


def test_get_unknown_transcript(conn: sqlite3.Connection) -> None:
    assert db.get_segments(conn, 999) == []


@pytest.mark.parametrize(
    ("query", "expected_text"),
    [
        ("дождь", "Завтра обещают дождь и сильный ветер."),
        ("ДОЖДЬ", "Завтра обещают дождь и сильный ветер."),  # регистр не важен
        ("сильный ветер", "Завтра обещают дождь и сильный ветер."),  # все слова
        ("планы?", "Теперь про планы на неделю."),  # спецсимволы не ломают запрос
    ],
)
def test_search_finds(
    conn: sqlite3.Connection, segments: list[Segment], query: str, expected_text: str
) -> None:
    db.save_transcript(conn, "talk.mp3", segments)
    results = db.search(conn, query)
    assert [seg.text for _, seg in results] == [expected_text]


@pytest.mark.parametrize("query", ["", "   ", "самолёт", 'дождь "OR" ветер-'])
def test_search_nothing(conn: sqlite3.Connection, segments: list[Segment], query: str) -> None:
    db.save_transcript(conn, "talk.mp3", segments)
    assert db.search(conn, query) == []


def test_search_filters_by_transcript(conn: sqlite3.Connection, segments: list[Segment]) -> None:
    first = db.save_transcript(conn, "a.mp3", segments)
    second = db.save_transcript(conn, "b.mp3", segments)
    results = db.search(conn, "погоду", transcript_id=second)
    assert [tid for tid, _ in results] == [second]
    assert len(db.search(conn, "погоду")) == 2
    assert first != second


def test_connect_creates_folder(tmp_path: pytest.TempPathFactory) -> None:
    path = f"{tmp_path}/nested/dir/voice.db"
    db.connect(path).close()
    assert db.connect(path).execute("SELECT count(*) FROM transcripts").fetchone() == (0,)


def test_get_and_list_transcripts(segments: list[Segment]) -> None:
    conn = db.connect(":memory:")
    first = db.save_transcript(conn, "a.mp3", segments)
    second = db.save_transcript(conn, "silence.wav", [])
    info = db.get_transcript(conn, first)
    assert info is not None
    assert (info.filename, info.segments) == ("a.mp3", 3)
    assert db.get_transcript(conn, 999) is None
    assert [(t.id, t.segments) for t in db.list_transcripts(conn)] == [(second, 0), (first, 3)]
