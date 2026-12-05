"""HTTP API: настоящий FastAPI через TestClient, но whisper и LLM подменены."""

import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from voice.api.app import create_app
from voice.config import Settings
from voice.transcript import db
from voice.transcript.models import Segment

from .conftest import LLM_URL, FakeLLM, fake_transcriber


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(db_path=tmp_path / "voice.db", embedding_model="", max_upload_mb=1)


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM("Обещают дождь и сильный ветер.")


@pytest.fixture
def client(settings: Settings, llm: FakeLLM) -> Iterator[TestClient]:
    app = create_app(settings, llm=llm, transcriber=fake_transcriber)
    with TestClient(app) as c:
        yield c


def wait_job(client: TestClient, job_id: str) -> dict[str, object]:
    """Опросить задачу, пока она не закончится (фоновый поток работает по-настоящему)."""
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        job: dict[str, object] = client.get(f"/jobs/{job_id}").json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.02)
    raise AssertionError("задача не закончилась за 10 секунд")


def upload(client: TestClient, content: bytes = b"RIFF fake", **form: str) -> dict[str, object]:
    response = client.post("/transcribe", files={"file": ("../talk.mp3", content)}, data=form)
    assert response.status_code == 202, response.text
    job: dict[str, object] = response.json()
    return job


@pytest.fixture
def transcript_id(settings: Settings) -> int:
    conn = db.connect(settings.db_path)
    tid = db.save_transcript(
        conn,
        "meeting.mp3",
        [
            Segment(0.0, 5.0, "Привет, сегодня обсудим погоду."),
            Segment(5.0, 50.0, "Завтра обещают дождь и сильный ветер."),
            Segment(50.0, 100.0, "Ольга подготовит отчёт к пятнице."),
        ],
    )
    conn.close()
    return tid


def test_health(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["whisper_model"] == "base"


def test_transcribe_job_lifecycle(client: TestClient) -> None:
    job = upload(client, model="tiny", language="ru", workers="2")
    assert job["status"] in ("queued", "running", "done")
    assert job["filename"] == "talk.mp3"  # каталоги из имени файла клиента отброшены

    done = wait_job(client, str(job["id"]))
    assert done["status"] == "done"
    assert (done["chunks_done"], done["chunks_total"]) == (2, 2)

    transcript = client.get(f"/transcripts/{done['transcript_id']}").json()
    assert transcript["filename"] == "talk.mp3"
    assert transcript["segments"] == 3
    assert transcript["items"][2]["text"] == "Модель tiny, язык ru, процессов 2."
    assert [t["id"] for t in client.get("/transcripts").json()] == [done["transcript_id"]]


@pytest.mark.parametrize(
    ("content", "error"),
    [(b"not audio", "не похож на аудио"), (b"crash", "модель упала")],
)
def test_transcribe_job_failure(client: TestClient, content: bytes, error: str) -> None:
    job = wait_job(client, str(upload(client, content)["id"]))
    assert job["status"] == "failed"
    assert error in str(job["error"])
    assert job["transcript_id"] is None


def test_upload_validation(client: TestClient) -> None:
    empty = client.post("/transcribe", files={"file": ("a.mp3", b"")})
    assert empty.status_code == 400
    too_big = client.post("/transcribe", files={"file": ("a.mp3", b"0" * (2**20 + 1))})
    assert too_big.status_code == 413
    bad_workers = client.post("/transcribe", files={"file": ("a.mp3", b"x")}, data={"workers": 0})
    assert bad_workers.status_code == 422


def test_unknown_job_and_transcript(client: TestClient) -> None:
    assert client.get("/jobs/nope").status_code == 404
    assert client.get("/transcripts/42").status_code == 404
    assert client.get("/transcripts/42/export").status_code == 404
    assert client.post("/transcripts/42/ask", json={"question": "что?"}).status_code == 404
    assert client.post("/transcripts/42/summary").status_code == 404


def test_concurrent_requests(client: TestClient, transcript_id: int) -> None:
    # FastAPI открывает соединение в одном потоке, а обработчик выполняет в другом:
    # раньше параллельные запросы падали с «SQLite objects created in a thread...»
    def get(_: int) -> int:
        return client.get("/transcripts").status_code

    with ThreadPoolExecutor(max_workers=8) as pool:
        codes = list(pool.map(get, range(80)))
    assert codes == [200] * 80


def test_export(client: TestClient, transcript_id: int) -> None:
    srt = client.get(f"/transcripts/{transcript_id}/export", params={"format": "srt"})
    assert srt.status_code == 200
    assert "00:00:05,000 --> 00:00:50,000" in srt.text
    assert client.get(f"/transcripts/{transcript_id}/export?format=docx").status_code == 422


def test_search(client: TestClient, transcript_id: int) -> None:
    hits = client.get("/search", params={"q": "дождь"}).json()
    assert hits == [
        {
            "transcript_id": transcript_id,
            "start": 5.0,
            "end": 50.0,
            "text": "Завтра обещают дождь и сильный ветер.",
        }
    ]
    assert client.get("/search", params={"q": "снег"}).json() == []
    assert client.get("/search", params={"q": ""}).status_code == 422


def test_ask_with_citation(client: TestClient, transcript_id: int, llm: FakeLLM) -> None:
    body = client.post(
        f"/transcripts/{transcript_id}/ask", json={"question": "Какая будет погода?"}
    ).json()
    assert body["answer"] == "Обещают дождь и сильный ветер."
    assert body["found"] is True
    # окна по 45 с: [0-5], [5-50], [50-100]; ответ — из окна про дождь
    assert body["citations"] == [
        {"start": 5.0, "end": 50.0, "text": "Завтра обещают дождь и сильный ветер."}
    ]
    assert "дождь" in llm.calls[0][1]


def test_ask_about_missing_moment(client: TestClient, transcript_id: int, llm: FakeLLM) -> None:
    body = client.post(
        f"/transcripts/{transcript_id}/ask", json={"question": "Что было на 59:00?"}
    ).json()
    assert body["found"] is False
    assert body["citations"] == []
    assert llm.calls == []  # модель не спрашивали


def test_ask_rejects_empty_question(client: TestClient, transcript_id: int) -> None:
    response = client.post(f"/transcripts/{transcript_id}/ask", json={"question": ""})
    assert response.status_code == 422


def test_summary_and_tasks(settings: Settings, transcript_id: int) -> None:
    llm = FakeLLM(
        "- Обсудили погоду: обещают дождь\n- Ольга готовит отчёт", "ЗАДАЧА: Ольга — отчёт"
    )
    with TestClient(create_app(settings, llm=llm, transcriber=fake_transcriber)) as client:
        points = client.post(f"/transcripts/{transcript_id}/summary").json()["points"]
        assert [p["text"] for p in points] == [
            "Обсудили погоду: обещают дождь",
            "Ольга готовит отчёт",
        ]
        assert all(p["source"] is not None for p in points)

        tasks = client.post(f"/transcripts/{transcript_id}/tasks").json()["points"]
        assert tasks[0]["text"] == "Ольга — отчёт"
        assert len(tasks) == 1
        assert tasks[0]["source"]["start"] == 50.0  # фраза, где Ольге поручили отчёт


def test_empty_transcript(client: TestClient, settings: Settings) -> None:
    conn = db.connect(settings.db_path)
    tid = db.save_transcript(conn, "silence.wav", [])
    conn.close()
    body = client.post(f"/transcripts/{tid}/ask", json={"question": "О чём запись?"}).json()
    assert body["found"] is False
    assert client.post(f"/transcripts/{tid}/summary").json() == {"points": []}


@respx.mock
def test_llm_server_down_is_502(settings: Settings, transcript_id: int) -> None:
    settings = settings.model_copy(update={"llm_base_url": LLM_URL})
    respx.post(f"{LLM_URL}/chat/completions").mock(side_effect=httpx.ConnectError("refused"))
    with TestClient(create_app(settings, transcriber=fake_transcriber)) as client:
        response = client.post(f"/transcripts/{transcript_id}/ask", json={"question": "Погода?"})
    assert response.status_code == 502
    detail = response.json()["detail"]  # ошибка — в JSON, как и остальные ошибки API
    assert detail.startswith("LLM-сервер недоступен")
    assert detail.count("LLM-сервер недоступен") == 1  # без повтора текста ошибки


def test_openapi_docs(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/transcribe", "/jobs/{job_id}", "/transcripts/{transcript_id}/ask"} <= set(paths)


def test_audio_fragment(client: TestClient) -> None:
    done = wait_job(client, str(upload(client)["id"]))
    tid = done["transcript_id"]
    full = client.get(f"/transcripts/{tid}/audio")
    assert full.status_code == 200
    assert full.headers["content-type"] == "audio/wav"
    part = client.get(f"/transcripts/{tid}/audio", params={"start": 0.5, "end": 1.5})
    assert len(part.content) == 44 + 16000 * 2  # заголовок WAV + 1 секунда int16
    assert client.get("/transcripts/42/audio").status_code == 404


def test_ui_is_mounted(settings: Settings, llm: FakeLLM) -> None:
    app = create_app(settings, llm=llm, transcriber=fake_transcriber, ui=True)
    with TestClient(app) as client:
        root = client.get("/", follow_redirects=False)
        assert root.status_code == 307
        assert root.headers["location"] == "/ui"
        assert client.get("/ui/").status_code == 200
