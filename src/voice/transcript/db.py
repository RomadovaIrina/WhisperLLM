import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from voice.transcript.models import Segment

SCHEMA = """
CREATE TABLE IF NOT EXISTS transcripts (
    id INTEGER PRIMARY KEY,
    filename TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS segments (
    id INTEGER PRIMARY KEY,
    transcript_id INTEGER NOT NULL REFERENCES transcripts(id) ON DELETE CASCADE,
    start_sec REAL NOT NULL,
    end_sec REAL NOT NULL,
    text TEXT NOT NULL,
    speaker TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS segments_by_transcript ON segments(transcript_id, start_sec);
-- полнотекстовый индекс; rowid совпадает с segments.id
CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts USING fts5(text);
"""


def connect(path: Path | str) -> sqlite3.Connection:
    """Открыть базу (":memory:" — для тестов) и создать таблицы, если их нет."""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    # FastAPI открывает соединение (зависимость) в одном потоке, а обработчик и закрытие
    # выполняет в других. Соединение все равно у каждого запроса свое и используется
    # по очереди, поэтому проверку «только в своем потоке» выключаем.
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    # Добавляем speaker в базы, созданные до диаризации.
    columns = {row[1] for row in conn.execute("PRAGMA table_info(segments)")}
    if "speaker" not in columns:
        conn.execute("ALTER TABLE segments ADD COLUMN speaker TEXT NOT NULL DEFAULT ''")
    return conn


def save_transcript(conn: sqlite3.Connection, filename: str, segments: list[Segment]) -> int:
    with conn:  # одна транзакция: либо все сохранится, либо ничего
        cur = conn.execute(
            "INSERT INTO transcripts (filename, created_at) VALUES (?, ?)",
            (filename, datetime.now(UTC).isoformat()),
        )
        transcript_id = cur.lastrowid
        assert transcript_id is not None
        for seg in segments:
            cur = conn.execute(
                "INSERT INTO segments (transcript_id, start_sec, end_sec, text, speaker) "
                "VALUES (?, ?, ?, ?, ?)",
                (transcript_id, seg.start, seg.end, seg.text, seg.speaker),
            )
            conn.execute(
                "INSERT INTO segments_fts (rowid, text) VALUES (?, ?)", (cur.lastrowid, seg.text)
            )
    return transcript_id


@dataclass
class TranscriptInfo:
    id: int
    filename: str
    created_at: str
    segments: int  # сколько сегментов распознано


INFO_SQL = """
    SELECT t.id, t.filename, t.created_at, COUNT(s.id)
    FROM transcripts t LEFT JOIN segments s ON s.transcript_id = t.id
"""


def get_transcript(conn: sqlite3.Connection, transcript_id: int) -> TranscriptInfo | None:
    row = conn.execute(INFO_SQL + " WHERE t.id = ? GROUP BY t.id", (transcript_id,)).fetchone()
    return TranscriptInfo(*row) if row else None


def list_transcripts(conn: sqlite3.Connection) -> list[TranscriptInfo]:
    """Все транскрипты, новые первыми."""
    rows = conn.execute(INFO_SQL + " GROUP BY t.id ORDER BY t.id DESC").fetchall()
    return [TranscriptInfo(*r) for r in rows]


def get_segments(conn: sqlite3.Connection, transcript_id: int) -> list[Segment]:
    rows = conn.execute(
        "SELECT start_sec, end_sec, text, speaker FROM segments "
        "WHERE transcript_id = ? ORDER BY start_sec",
        (transcript_id,),
    ).fetchall()
    return [Segment(*r) for r in rows]


def to_fts_query(text: str) -> str:
    """Превратить текст пользователя в безопасный запрос FTS5: каждое слово — в кавычках.

    Без этого символы вроде ? или - ломают синтаксис запроса.
    """
    words = [w.replace('"', '""') for w in text.split()]
    return " ".join(f'"{w}"' for w in words)


def search(
    conn: sqlite3.Connection, query: str, transcript_id: int | None = None, limit: int = 10
) -> list[tuple[int, Segment]]:
    """Найти сегменты, содержащие все слова запроса. Возвращает пары (transcript_id, сегмент)."""
    fts_query = to_fts_query(query)
    if not fts_query:
        return []
    sql = """
        SELECT s.transcript_id, s.start_sec, s.end_sec, s.text
        FROM segments_fts f JOIN segments s ON s.id = f.rowid
        WHERE segments_fts MATCH ?
    """
    params: list[str | int] = [fts_query]
    if transcript_id is not None:
        sql += " AND s.transcript_id = ?"
        params.append(transcript_id)
    sql += " ORDER BY bm25(segments_fts) LIMIT ?"
    params.append(limit)
    rows = conn.execute(sql, params).fetchall()
    return [(r[0], Segment(start=r[1], end=r[2], text=r[3])) for r in rows]
