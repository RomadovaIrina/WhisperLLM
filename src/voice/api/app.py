"""HTTP API на FastAPI.

Распознавание идёт минуты, поэтому POST /transcribe сразу возвращает задачу (job), а клиент
опрашивает GET /jobs/{id}, пока статус не станет done. Задачи выполняются по одной в фоновом
потоке: распознавание и так занимает все ядра (а с workers > 1 — ещё и несколько процессов).
Список задач хранится в памяти и пропадает при перезапуске сервера; транскрипты — в SQLite.

Вопросы, конспект и задачи — обычные запросы: ответ приходит, когда LLM закончит
(на CPU — от десятков секунд). FastAPI выполняет такие обработчики в пуле потоков,
поэтому сервер в это время отвечает на другие запросы.
"""

import logging
import shutil
import sqlite3
import tempfile
import threading
import uuid
from collections.abc import AsyncIterator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, RedirectResponse, Response
from pydantic import BaseModel, Field

from voice import __version__
from voice.audio.convert import AudioConversionError
from voice.config import Settings, get_settings
from voice.llm.client import LLMError, llm_from_settings
from voice.llm.embeddings import Embedder
from voice.llm.qa import ChatModel, Point, ask, extract_tasks, summarize
from voice.llm.windows import Window
from voice.pipeline import (
    Transcriber,
    audio_path,
    get_embedder,
    pending_wav,
    read_fragment,
    save_transcript,
    transcribe_file,
    wav_bytes,
)
from voice.transcript import db
from voice.transcript.export import FORMATS, export
from voice.transcript.models import Segment

logger = logging.getLogger(__name__)

CHUNK = 1 << 20  # загрузка копируется на диск кусками по 1 МБ


# --- схемы ответов (по ним же строится документация /docs) ---


class Fragment(BaseModel):
    start: float = Field(description="начало, секунды от начала записи")
    end: float
    text: str
    speaker: str = Field("", description="кто говорит; пусто, если диаризация выключена")


class TranscriptInfo(BaseModel):
    id: int
    filename: str
    created_at: str
    segments: int


class Transcript(TranscriptInfo):
    items: list[Fragment] = Field(description="сегменты whisper по порядку")


class Job(BaseModel):
    id: str
    status: Literal["queued", "running", "done", "failed"]
    filename: str
    chunks_done: int = 0
    chunks_total: int = 0
    transcript_id: int | None = None
    error: str | None = None


class Question(BaseModel):
    question: str = Field(min_length=1, examples=["Что говорилось на 12:30?"])


class AnswerOut(BaseModel):
    answer: str
    found: bool = Field(description="false — в записи нет ответа или такого момента")
    citations: list[Fragment] = Field(description="фрагменты записи, на которых основан ответ")


class PointOut(BaseModel):
    text: str
    source: Fragment | None


class PointsOut(BaseModel):
    points: list[PointOut]


class SearchHit(BaseModel):
    transcript_id: int
    start: float
    end: float
    text: str


def fragment(w: Window | Segment) -> Fragment:
    speaker = w.speaker if isinstance(w, Segment) else ""
    return Fragment(start=w.start, end=w.end, text=w.text, speaker=speaker)


def points_out(points: list[Point]) -> PointsOut:
    return PointsOut(
        points=[
            PointOut(text=p.text, source=fragment(p.source) if p.source else None) for p in points
        ]
    )


# --- фоновые задачи распознавания ---


class Jobs:
    """Очередь распознавания: один фоновый поток, состояние задач — в словаре."""

    def __init__(self, settings: Settings, transcriber: Transcriber) -> None:
        self.settings = settings
        self.transcriber = transcriber
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()  # словарь меняют и поток задач, и обработчики запросов
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="transcribe")

    def get(self, job_id: str) -> Job | None:
        with self.lock:
            job = self.jobs.get(job_id)
            return job.model_copy() if job else None

    def update(self, job_id: str, **changes: object) -> None:
        with self.lock:
            job = self.jobs[job_id]
            self.jobs[job_id] = job.model_copy(update=changes)

    def submit(
        self,
        path: Path,
        filename: str,
        model: str | None,
        language: str | None,
        workers: int | None,
    ) -> Job:
        job = Job(id=uuid.uuid4().hex, status="queued", filename=filename)
        with self.lock:
            self.jobs[job.id] = job
        self.executor.submit(self.run, job.id, path, filename, model, language, workers)
        return job

    def run(
        self,
        job_id: str,
        path: Path,
        filename: str,
        model: str | None,
        language: str | None,
        workers: int | None,
    ) -> None:
        self.update(job_id, status="running")

        def progress(done: int, total: int) -> None:
            self.update(job_id, chunks_done=done, chunks_total=total)

        wav = pending_wav(self.settings)  # после сохранения станет data/audio/<id>.wav
        try:
            segments = self.transcriber(
                path,
                self.settings,
                model=model,
                language=language,
                workers=workers,
                on_progress=progress,
                keep_wav=wav,
            )
            transcript_id = save_transcript(self.settings, filename, segments, wav)
            self.update(job_id, status="done", transcript_id=transcript_id)
            logger.info("job done", extra={"job_id": job_id, "transcript_id": transcript_id})
        except AudioConversionError as e:
            self.update(job_id, status="failed", error=f"файл не похож на аудио: {e}")
            logger.warning("job failed", extra={"job_id": job_id, "error": str(e)})
        except Exception as e:  # задача не должна молча зависнуть в статусе running
            self.update(job_id, status="failed", error=str(e))
            logger.exception("job crashed", extra={"job_id": job_id})
        finally:
            shutil.rmtree(path.parent, ignore_errors=True)  # временный каталог с загрузкой
            wav.unlink(missing_ok=True)  # после успеха его уже нет: он стал <id>.wav

    def shutdown(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=True)


# --- приложение ---


def create_app(
    settings: Settings | None = None,
    llm: ChatModel | None = None,
    transcriber: Transcriber = transcribe_file,
    embedder: Embedder | None = None,
    ui: bool = False,
) -> FastAPI:
    """Собрать приложение. llm, transcriber и embedder подменяются в тестах.

    По умолчанию LLM — OpenAI-совместимый сервер из настроек, эмбеддинги — e5 из настроек.
    ui=True — подключить веб-интерфейс Gradio по адресу /ui (так его запускает voice serve).
    """
    settings = settings or get_settings()
    jobs = Jobs(settings, transcriber)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        jobs.shutdown()

    app = FastAPI(
        title="WhisperLLM",
        version=__version__,
        description="Транскрипция аудио (faster-whisper) и вопросы по записи (LLM).",
        lifespan=lifespan,
    )

    def get_conn() -> Iterator[sqlite3.Connection]:
        # своё соединение на каждый запрос: одно общее соединение запросы использовали бы
        # одновременно. Почему поток может быть другим — см. db.connect
        conn = db.connect(settings.db_path)
        try:
            yield conn
        finally:
            conn.close()

    Conn = Annotated[sqlite3.Connection, Depends(get_conn)]

    def chat_model() -> ChatModel:
        return llm or llm_from_settings(settings)

    def search_model() -> Embedder | None:
        return embedder or get_embedder(settings.embedding_model)

    def require_transcript(conn: sqlite3.Connection, transcript_id: int) -> db.TranscriptInfo:
        info = db.get_transcript(conn, transcript_id)
        if info is None:
            raise HTTPException(404, f"транскрипт {transcript_id} не найден")
        return info

    def load_segments(conn: sqlite3.Connection, transcript_id: int) -> list[Segment]:
        require_transcript(conn, transcript_id)
        return db.get_segments(conn, transcript_id)

    @app.exception_handler(LLMError)
    def llm_error(_: Request, exc: LLMError) -> JSONResponse:
        # LLM-сервер не запущен или не ответил: это не ошибка клиента, а внешнего сервиса
        return JSONResponse({"detail": str(exc)}, status_code=502)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "version": __version__,
            "whisper_model": settings.whisper_model,
            "llm_model": settings.llm_model,
        }

    @app.post("/transcribe", status_code=202)
    def start_transcription(
        file: Annotated[
            UploadFile, File(description="аудио или видео: mp3, wav, ogg, m4a, mp4...")
        ],
        model: Annotated[str | None, Form(description="tiny / base / small")] = None,
        language: Annotated[str | None, Form(description="ru, en; пусто — авто")] = None,
        workers: Annotated[int | None, Form(ge=1, le=16, description="процессов")] = None,
    ) -> Job:
        """Загрузить файл и поставить распознавание в очередь. Статус — GET /jobs/{id}."""
        filename = Path(file.filename or "audio").name  # без каталогов из имени клиента
        tmp = Path(tempfile.mkdtemp(prefix="voice-upload-"))
        path = tmp / filename
        size, limit = 0, settings.max_upload_mb * 2**20
        with path.open("wb") as out:
            while chunk := file.file.read(CHUNK):
                size += len(chunk)
                if size > limit:
                    out.close()
                    shutil.rmtree(tmp, ignore_errors=True)
                    raise HTTPException(413, f"файл больше {settings.max_upload_mb} МБ")
                out.write(chunk)
        if size == 0:
            shutil.rmtree(tmp, ignore_errors=True)
            raise HTTPException(400, "пустой файл")
        logger.info("upload received", extra={"file": filename, "bytes": size})
        return jobs.submit(path, filename, model, language, workers)

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str) -> Job:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "задача не найдена (сервер мог перезапуститься)")
        return job

    @app.get("/transcripts")
    def list_transcripts(conn: Conn) -> list[TranscriptInfo]:
        return [TranscriptInfo(**vars(t)) for t in db.list_transcripts(conn)]

    @app.get("/transcripts/{transcript_id}")
    def get_transcript(conn: Conn, transcript_id: int) -> Transcript:
        info = require_transcript(conn, transcript_id)
        items = [fragment(s) for s in db.get_segments(conn, transcript_id)]
        return Transcript(**vars(info), items=items)

    @app.get(
        "/transcripts/{transcript_id}/audio",
        response_class=Response,
        responses={200: {"content": {"audio/wav": {}}}},
    )
    def get_audio(
        transcript_id: int,
        start: Annotated[float, Query(ge=0)] = 0.0,
        end: Annotated[float | None, Query(gt=0, description="пусто — до конца")] = None,
    ) -> Response:
        """Запись или её фрагмент [start, end) в WAV: прослушать то, на что ссылается ответ."""
        wav = audio_path(settings, transcript_id)
        if not wav.exists():
            raise HTTPException(404, f"аудио транскрипта {transcript_id} не сохранено")
        samples = read_fragment(wav, start, end if end is not None else float("inf"))
        return Response(wav_bytes(samples), media_type="audio/wav")

    @app.get("/transcripts/{transcript_id}/export", response_class=PlainTextResponse)
    def export_transcript(
        conn: Conn,
        transcript_id: int,
        format: Annotated[str, Query(pattern="^(" + "|".join(FORMATS) + ")$")] = "txt",
    ) -> str:
        """Транскрипт текстом: txt, srt, vtt (субтитры) или md."""
        info = require_transcript(conn, transcript_id)
        return export(db.get_segments(conn, transcript_id), format, title=info.filename)

    @app.get("/search")
    def search(
        conn: Conn,
        q: Annotated[str, Query(min_length=1, description="слова для поиска")],
        transcript_id: int | None = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 10,
    ) -> list[SearchHit]:
        """Полнотекстовый поиск (SQLite FTS5): сегменты, где есть все слова запроса."""
        return [
            SearchHit(transcript_id=tid, start=s.start, end=s.end, text=s.text)
            for tid, s in db.search(conn, q, transcript_id, limit)
        ]

    @app.post("/transcripts/{transcript_id}/ask")
    def ask_question(conn: Conn, transcript_id: int, body: Question) -> AnswerOut:
        """Вопрос по записи. Ответ — с фрагментами записи, на которых он основан."""
        segments = load_segments(conn, transcript_id)
        answer = ask(
            chat_model(),
            segments,
            body.question,
            max_chars=settings.llm_max_context_chars,
            window_seconds=settings.window_seconds,
            embedder=search_model(),
            top_k=settings.search_top_k,
        )
        return AnswerOut(
            answer=answer.text,
            found=answer.found,
            citations=[fragment(c) for c in answer.citations],
        )

    @app.post("/transcripts/{transcript_id}/summary")
    def summary(conn: Conn, transcript_id: int) -> PointsOut:
        """Конспект: пункты, у каждого — фрагмент записи, откуда он взят."""
        segments = load_segments(conn, transcript_id)
        points = summarize(
            chat_model(),
            segments,
            max_chars=settings.llm_max_context_chars,
            window_seconds=settings.window_seconds,
            embedder=search_model(),
        )
        return points_out(points)

    @app.post("/transcripts/{transcript_id}/tasks")
    def tasks(conn: Conn, transcript_id: int) -> PointsOut:
        """Задачи и поручения из записи, каждая — с фразой, где она прозвучала."""
        segments = load_segments(conn, transcript_id)
        tasks = extract_tasks(
            chat_model(),
            segments,
            window_seconds=settings.window_seconds,
            embedder=search_model(),
        )
        return points_out(tasks)

    if ui:
        import gradio as gr

        from voice.ui.app import build_ui

        @app.get("/", include_in_schema=False)
        def root() -> RedirectResponse:
            return RedirectResponse("/ui")

        blocks = build_ui(settings, llm=llm, transcriber=transcriber, embedder=embedder)
        app = gr.mount_gradio_app(app, blocks, path="/ui")

    return app
