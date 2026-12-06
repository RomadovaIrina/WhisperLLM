import logging
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np

from voice.audio.convert import SAMPLE_RATE, AudioConversionError
from voice.config import Settings
from voice.llm.client import LLMError, llm_from_settings
from voice.llm.embeddings import Embedder
from voice.llm.qa import ChatModel, Point, ask, extract_tasks, summarize
from voice.pipeline import (
    Transcriber,
    audio_path,
    get_embedder,
    pending_wav,
    read_fragment,
    save_transcript,
    transcribe_file,
)
from voice.transcript import db
from voice.transcript.export import FORMATS, clock, export
from voice.transcript.models import Segment

logger = logging.getLogger(__name__)

Choice = tuple[str, str]
Message = dict[str, str]

MODELS = ["tiny", "base", "small"]
LANGUAGES = [("определить автоматически", ""), ("русский", "ru"), ("английский", "en")]

PROGRESS = gr.Progress()
NO_RECORD = 'Выберите запись в списке "Запись" или распознайте новую.'


@dataclass
class RecordSelection:
    # Экземпляр хранится в gr.State отдельно для каждой вкладки.
    record_id: int | None = None
    revision: int = 0

    def select(self, record_id: int | None) -> None:
        if self.record_id != record_id:
            self.record_id = record_id
            self.revision += 1

    def show(self, record_id: int | None, revision: int, *values: Any) -> tuple[Any, ...]:
        if self.record_id == record_id and self.revision == revision:
            return values
        return tuple(gr.skip() for _ in values)


class RecordChanged(Exception):
    pass


def fragment_ref(transcript_id: int, start: float, end: float) -> str:
    return f"{transcript_id}:{start:.3f}:{end:.3f}"


def fragment_label(start: float, end: float, text: str, limit: int = 90) -> str:
    short = text if len(text) <= limit else text[: limit - 1] + "…"
    return f"[{clock(start)}–{clock(end)}] {short}"


def choice(transcript_id: int, start: float, end: float, text: str) -> Choice:
    return fragment_label(start, end, text), fragment_ref(transcript_id, start, end)


def points_view(transcript_id: int, points: list[Point], empty: str) -> tuple[str, list[Choice]]:
    if not points:
        return empty, []
    text = "\n".join(
        f"- **[{clock(p.source.start)}]** {p.text}" if p.source else f"- {p.text}" for p in points
    )
    refs = [choice(transcript_id, p.source.start, p.source.end, p.text) for p in points if p.source]
    return text, refs


class Assistant:
    def __init__(
        self,
        settings: Settings,
        llm: ChatModel | None = None,
        transcriber: Transcriber = transcribe_file,
        embedder: Embedder | None = None,
    ) -> None:
        self.settings = settings
        self._llm = llm
        self.transcriber = transcriber
        self._embedder = embedder
        self.export_dir = Path(tempfile.gettempdir()) / "voice-export"

    def records(self) -> list[tuple[str, int]]:
        conn = db.connect(self.settings.db_path)
        try:
            items = db.list_transcripts(conn)
        finally:
            conn.close()
        return [
            (f"#{t.id} {t.filename} — {t.created_at[:16].replace('T', ' ')}", t.id) for t in items
        ]

    def segments(self, transcript_id: int | None) -> list[Segment]:
        if transcript_id is None:
            raise gr.Error(NO_RECORD)
        conn = db.connect(self.settings.db_path)
        try:
            return db.get_segments(conn, transcript_id)
        finally:
            conn.close()

    def transcribe(
        self,
        audio: str | None,
        model: str,
        language: str,
        workers: int,
        progress: Callable[..., Any] = lambda *a, **k: None,
    ) -> tuple[str, int]:

        if not audio:
            raise gr.Error("Загрузите файл или запишите голос с микрофона.")
        file = Path(audio)
        progress(0, desc="Конвертация и поиск пауз…")
        wav = pending_wav(self.settings)
        try:
            segments = self.transcriber(
                file,
                self.settings,
                model=model,
                language=language or None,
                workers=int(workers),
                on_progress=lambda done, total: progress((done, total), desc="Распознано частей"),
                keep_wav=wav,
            )

        except AudioConversionError as e:
            raise gr.Error(f"Не получилось прочитать файл как аудио: {e}") from e
        transcript_id = save_transcript(self.settings, file.name, segments, wav)
        logger.info("ui transcribed", extra={"transcript_id": transcript_id, "file": file.name})
        if not segments:
            return f"Запись #{transcript_id}: речь не найдена (тишина или шум).", transcript_id
        return (
            f"Готово: запись #{transcript_id}, {len(segments)} сегментов, "
            f"{clock(segments[-1].end)}. Откройте вкладки «Транскрипт» и «Вопросы».",
            transcript_id,
        )

    def transcript_text(self, transcript_id: int | None) -> str:
        if transcript_id is None:
            return NO_RECORD
        segments = self.segments(transcript_id)
        if not segments:
            return "В записи не распознано речи"
        return "\n\n".join(
            f"**[{clock(s.start)}]** " + (f"{s.speaker}: " if s.speaker else "") + s.text
            for s in segments
        )

    def export_file(self, transcript_id: int | None, fmt: str) -> str:
        segments = self.segments(transcript_id)
        self.export_dir.mkdir(exist_ok=True)
        out = self.export_dir / f"transcript_{transcript_id}.{fmt}"
        out.write_text(export(segments, fmt, title=f"Запись #{transcript_id}"), encoding="utf-8")
        return str(out)

    def llm(self) -> ChatModel:
        return self._llm or llm_from_settings(self.settings)

    def embedder(self) -> Embedder | None:
        return self._embedder or get_embedder(self.settings.embedding_model)

    def ask(
        self, transcript_id: int | None, question: str, history: list[Message]
    ) -> tuple[list[Message], list[Choice]]:
        question = question.strip()
        if not question:
            return history, []
        segments = self.segments(transcript_id)
        assert transcript_id is not None
        s = self.settings
        try:
            answer = ask(
                self.llm(),
                segments,
                question,
                max_chars=s.llm_max_context_chars,
                window_seconds=s.window_seconds,
                embedder=self.embedder(),
                top_k=s.search_top_k,
            )
        except LLMError as e:
            raise gr.Error(str(e)) from e
        reply = answer.text
        ranges = [f"{clock(c.start)}–{clock(c.end)}" for c in answer.citations]
        extra_ranges = [r for r in ranges if not reply.startswith(f"{r}:")]
        if extra_ranges:
            reply += "\n\n" + "\n".join(extra_ranges)
        history = [
            *history,
            {"role": "user", "content": question},
            {"role": "assistant", "content": reply},
        ]
        refs = [choice(transcript_id, c.start, c.end, c.text) for c in answer.citations]
        return history, refs

    def summary(self, transcript_id: int | None) -> tuple[str, list[Choice]]:
        segments = self.segments(transcript_id)
        assert transcript_id is not None
        s = self.settings
        try:
            points = summarize(
                self.llm(),
                segments,
                max_chars=s.llm_max_context_chars,
                window_seconds=s.window_seconds,
                embedder=self.embedder(),
            )
        except LLMError as e:
            raise gr.Error(str(e)) from e
        return points_view(transcript_id, points, "Не удалось составить конспект.")

    def tasks(
        self, transcript_id: int | None, on_progress: Callable[[int, int], None] | None = None
    ) -> tuple[str, list[Choice]]:
        segments = self.segments(transcript_id)
        assert transcript_id is not None
        try:
            points = extract_tasks(
                self.llm(),
                segments,
                window_seconds=self.settings.window_seconds,
                embedder=self.embedder(),
                on_progress=on_progress,
            )
        except LLMError as e:
            raise gr.Error(str(e)) from e
        return points_view(transcript_id, points, "Задач и поручений не найдено.")

    def search(
        self, query: str, transcript_id: int | None, everywhere: bool
    ) -> tuple[str, list[Choice]]:
        if not query.strip():
            return "Введите слова для поиска.", []
        if not everywhere and transcript_id is None:
            return NO_RECORD, []
        conn = db.connect(self.settings.db_path)
        try:
            hits = db.search(conn, query, None if everywhere else transcript_id, limit=20)
        finally:
            conn.close()
        if not hits:
            return "Ничего не найдено.", []
        text = "\n".join(f"- #{tid} **[{clock(s.start)}]** {s.text}" for tid, s in hits)
        choices = [
            (f"#{tid} " + fragment_label(s.start, s.end, s.text), fragment_ref(tid, s.start, s.end))
            for tid, s in hits
        ]
        return text, choices

    def play(self, ref: str | None) -> tuple[int, np.ndarray] | None:

        if not ref:
            return None
        tid, start, end = ref.split(":")
        wav = audio_path(self.settings, int(tid))
        if not wav.exists():
            raise gr.Error(f"Аудио записи #{tid} не сохранено - прослушать нельзя.")
        # добавлена секунда для правильной обрезки
        return SAMPLE_RATE, read_fragment(wav, float(start) - 1.0, float(end) + 1.0)


def fragment_player(assistant: Assistant, label: str) -> gr.Radio:
    radio = gr.Radio(choices=[], label=label, info="выберите, чтобы прослушать")
    player = gr.Audio(label="Фрагмент записи", type="numpy", interactive=False, autoplay=True)
    radio.change(assistant.play, inputs=radio, outputs=player)
    return radio


def build_ui(
    settings: Settings,
    llm: ChatModel | None = None,
    transcriber: Transcriber = transcribe_file,
    embedder: Embedder | None = None,
) -> gr.Blocks:
    assistant = Assistant(settings, llm, transcriber, embedder)

    def radio(choices: list[Choice]) -> Any:
        return gr.Radio(choices=choices, value=None)

    demo = gr.Blocks(title="WhisperLLM", analytics_enabled=False)
    with demo:
        gr.Markdown(
            "## Голосовой ассистент: Whisper + LLM\n"
            "Распознайте запись, затем задавайте вопросы, делайте конспект и ищите по тексту. "
            "Ответы можно прослушать"
        )
        with gr.Row():
            record = gr.Dropdown(label="Запись", choices=assistant.records(), value=None, scale=5)
            refresh = gr.Button("Обновить список", scale=1)

        with gr.Tab("Распознать"):
            audio = gr.Audio(
                sources=["upload", "microphone"], type="filepath", label="Файл или микрофон"
            )
            with gr.Row():
                model = gr.Dropdown(MODELS, value=settings.whisper_model, label="Модель whisper")
                language = gr.Dropdown(
                    LANGUAGES, value=settings.whisper_language or "", label="Язык"
                )
                workers = gr.Slider(
                    1,
                    4,
                    value=settings.transcribe_workers,
                    step=1,
                    label="Процессов",
                    info="Длинная запись режется по паузам",
                )
            go = gr.Button("Распознать", variant="primary")
            status = gr.Markdown()

        with gr.Tab("Транскрипт"):
            text = gr.Markdown(NO_RECORD, max_height=520)
            with gr.Row():
                fmt = gr.Dropdown(list(FORMATS), value="srt", label="Формат", scale=1)
                download = gr.Button("Скачать", scale=1)
                file = gr.File(label="Файл", scale=3)

        with gr.Tab("Вопросы"):
            chat = gr.Chatbot(label="Диалог по записи", height=360)
            with gr.Row():
                question = gr.Textbox(
                    placeholder="Например: Что говорилось на 2:00?",
                    show_label=False,
                    scale=5,
                )
                send = gr.Button("Спросить", variant="primary", scale=1)
            citations = fragment_player(assistant, "Ответ основан на фрагментах")

        with gr.Tab("Конспект и задачи"):
            with gr.Row():
                summary_btn = gr.Button("Конспект")
                tasks_btn = gr.Button("Задачи и поручения")
            points = gr.Markdown()
            point_refs = fragment_player(assistant, "Откуда взят пункт")

        with gr.Tab("Поиск"):
            with gr.Row():
                query = gr.Textbox(placeholder="слова для поиска", show_label=False, scale=4)
                everywhere = gr.Checkbox(label="во всех записях", value=True, scale=1)
                find = gr.Button("Найти", scale=1)
            hits = gr.Markdown()
            hit_refs = fragment_player(assistant, "Найденные места")

        def on_transcribe(
            a: str | None, m: str, lang: str, w: float, progress: gr.Progress = PROGRESS
        ) -> tuple[str, Any]:
            message, tid = assistant.transcribe(a, m, lang, int(w), progress)
            return message, gr.Dropdown(choices=assistant.records(), value=tid)

        go.click(on_transcribe, [audio, model, language, workers], [status, record])
        refresh.click(lambda: gr.Dropdown(choices=assistant.records()), outputs=record)
        demo.load(lambda: gr.Dropdown(choices=assistant.records()), outputs=record)

        selection = gr.State(RecordSelection())

        def on_export(tid: int | None, fmt: str, selected: RecordSelection) -> Any:
            revision = selected.revision
            path = assistant.export_file(tid, fmt)
            return selected.show(tid, revision, path)[0]

        export_event = download.click(on_export, [record, fmt, selection], file)
        fmt.input(lambda: None, outputs=file, cancels=[export_event], queue=False)

        pending = gr.State((None, ""))

        def show_question(tid: int | None, q: str, history: list[Message]) -> tuple[Any, ...]:
            q = q.strip()
            if not q:
                return history, "", (tid, "")
            return [*history, {"role": "user", "content": q}], "", (tid, q)

        def answer(
            request: tuple[int | None, str], history: list[Message], selected: RecordSelection
        ) -> tuple[Any, ...]:
            tid, q = request
            if not q:
                return gr.skip(), gr.skip()
            revision = selected.revision
            new_history, refs = assistant.ask(tid, q, history[:-1])
            return selected.show(tid, revision, new_history, radio(refs))

        show = gr.on(
            [send.click, question.submit],
            show_question,
            [record, question, chat],
            [chat, question, pending],
        )
        show.then(answer, [pending, chat, selection], [chat, citations])

        def on_summary(tid: int | None, selected: RecordSelection) -> tuple[Any, ...]:
            revision = selected.revision
            md, refs = assistant.summary(tid)
            return selected.show(tid, revision, md, radio(refs))

        def on_tasks(
            tid: int | None, selected: RecordSelection, progress: gr.Progress = PROGRESS
        ) -> tuple[Any, ...]:
            revision = selected.revision

            def report(done: int, total: int) -> None:
                if done and (selected.record_id != tid or selected.revision != revision):
                    raise RecordChanged
                progress((done, total), desc=f"Обработано окон: {done} из {total}")

            try:
                md, refs = assistant.tasks(tid, report)
            except RecordChanged:
                return gr.skip(), gr.skip()
            return selected.show(tid, revision, md, radio(refs))

        summary_btn.click(
            on_summary, [record, selection], [points, point_refs], trigger_mode="always_last"
        )
        tasks_btn.click(
            on_tasks, [record, selection], [points, point_refs], trigger_mode="always_last"
        )

        def on_search(
            q: str, tid: int | None, every: bool, selected: RecordSelection
        ) -> tuple[Any, ...]:
            revision = selected.revision
            md, refs = assistant.search(q, tid, every)
            return selected.show(tid, revision, md, radio(refs))

        gr.on(
            [find.click, query.submit],
            on_search,
            [query, record, everywhere, selection],
            [hits, hit_refs],
        )

        def on_record(tid: int | None, selected: RecordSelection) -> tuple[Any, ...]:
            selected.select(tid)
            return (
                assistant.transcript_text(tid),
                [],
                (tid, ""),
                radio([]),
                "",
                radio([]),
                None,
                "",
                radio([]),
            )

        record.change(
            on_record,
            inputs=[record, selection],
            outputs=[text, chat, pending, citations, points, point_refs, file, hits, hit_refs],
            queue=False,
        )

    return demo
