"""Веб-интерфейс на Gradio: загрузка или запись с микрофона, транскрипт, чат по записи,
конспект, задачи, поиск — и прослушивание фрагмента, на который ссылается ответ.

Логика — в классе Assistant (обычные методы, их проверяют тесты), build_ui только
раскладывает компоненты и связывает их с методами. Интерфейс работает в том же процессе,
что и HTTP API (voice serve открывает его по адресу /ui), и использует ту же базу.
"""

import logging
import tempfile
from collections.abc import Callable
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

Choice = tuple[str, str]  # (подпись, значение) для Radio
Message = dict[str, str]  # сообщение чата: {"role": "user" | "assistant", "content": ...}

MODELS = ["tiny", "base", "small"]
LANGUAGES = [("определить автоматически", ""), ("русский", "ru"), ("английский", "en")]
# Gradio узнаёт параметр-индикатор прогресса по значению по умолчанию
PROGRESS = gr.Progress()
NO_RECORD = "Сначала выберите запись в списке «Запись» или распознайте новую."


def fragment_ref(transcript_id: int, start: float, end: float) -> str:
    """Значение пункта в списке фрагментов: какой кусок какой записи проиграть."""
    return f"{transcript_id}:{start:.3f}:{end:.3f}"


def fragment_label(start: float, end: float, text: str, limit: int = 90) -> str:
    short = text if len(text) <= limit else text[: limit - 1] + "…"
    return f"[{clock(start)}–{clock(end)}] {short}"


def choice(transcript_id: int, start: float, end: float, text: str) -> Choice:
    """Пункт списка фрагментов: подпись «[мм:сс–мм:сс] текст» и что проиграть."""
    return fragment_label(start, end, text), fragment_ref(transcript_id, start, end)


def points_view(transcript_id: int, points: list[Point], empty: str) -> tuple[str, list[Choice]]:
    """Пункты конспекта или задачи: текст списком и фрагменты, откуда взят каждый пункт."""
    if not points:
        return empty, []
    text = "\n".join(
        f"- **[{clock(p.source.start)}]** {p.text}" if p.source else f"- {p.text}" for p in points
    )
    refs = [choice(transcript_id, p.source.start, p.source.end, p.text) for p in points if p.source]
    return text, refs


class Assistant:
    """Всё, что умеет интерфейс, без самого интерфейса."""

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
        # сюда пишутся файлы для кнопки «Скачать» (для одной записи — каждый раз тот же файл)
        self.export_dir = Path(tempfile.gettempdir()) / "voice-export"

    # --- записи ---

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
        """Распознать файл или запись с микрофона. Возвращает (сообщение, id транскрипта)."""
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
                on_progress=lambda done, total: progress((done, total), desc="Распознано кусков"),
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
            return "В записи не распознано речи."
        return "\n\n".join(f"**[{clock(s.start)}]** {s.text}" for s in segments)

    def export_file(self, transcript_id: int | None, fmt: str) -> str:
        segments = self.segments(transcript_id)
        self.export_dir.mkdir(exist_ok=True)
        out = self.export_dir / f"transcript_{transcript_id}.{fmt}"
        out.write_text(export(segments, fmt, title=f"Запись #{transcript_id}"), encoding="utf-8")
        return str(out)

    # --- LLM ---

    def llm(self) -> ChatModel:
        return self._llm or llm_from_settings(self.settings)

    def embedder(self) -> Embedder | None:
        return self._embedder or get_embedder(self.settings.embedding_model)

    def ask(
        self, transcript_id: int | None, question: str, history: list[Message]
    ) -> tuple[list[Message], list[Choice]]:
        """Ответ в чат; под ответом — фрагменты записи, их можно прослушать."""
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
        if answer.citations:
            reply += "\n\n" + "\n".join(
                f"🔊 {clock(c.start)}–{clock(c.end)}" for c in answer.citations
            )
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

    def tasks(self, transcript_id: int | None) -> tuple[str, list[Choice]]:
        segments = self.segments(transcript_id)
        assert transcript_id is not None
        try:
            points = extract_tasks(
                self.llm(),
                segments,
                window_seconds=self.settings.window_seconds,
                embedder=self.embedder(),
            )
        except LLMError as e:
            raise gr.Error(str(e)) from e
        return points_view(transcript_id, points, "Задач и поручений не найдено.")

    # --- поиск и прослушивание ---

    def search(
        self, query: str, transcript_id: int | None, everywhere: bool
    ) -> tuple[str, list[Choice]]:
        if not query.strip():
            return "Введите слова для поиска.", []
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
        """Вырезать фрагмент из сохранённого WAV записи (с секундой запаса по краям)."""
        if not ref:
            return None
        tid, start, end = ref.split(":")
        wav = audio_path(self.settings, int(tid))
        if not wav.exists():
            raise gr.Error(f"Аудио записи #{tid} не сохранено — прослушать нельзя.")
        return SAMPLE_RATE, read_fragment(wav, float(start) - 1.0, float(end) + 1.0)


# --- раскладка интерфейса ---


def fragment_player(assistant: Assistant, label: str) -> gr.Radio:
    """Список фрагментов и плеер под ним: выбор пункта сразу проигрывает кусок записи."""
    radio = gr.Radio(choices=[], label=label, info="выберите, чтобы прослушать")
    player = gr.Audio(label="Фрагмент записи", type="numpy", interactive=False, autoplay=True)
    # change, а не input: новый ответ сбрасывает выбор в None — и плеер очищается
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
            "Ответы ссылаются на фрагменты записи — их можно прослушать."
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
                    info="больше 1 — длинная запись режется по паузам",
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
                    placeholder="Например: Что говорилось на 2:00? О чём договорились?",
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

        # --- связи ---

        def on_transcribe(
            a: str | None, m: str, lang: str, w: float, progress: gr.Progress = PROGRESS
        ) -> tuple[str, Any]:
            message, tid = assistant.transcribe(a, m, lang, int(w), progress)
            return message, gr.Dropdown(choices=assistant.records(), value=tid)

        go.click(on_transcribe, [audio, model, language, workers], [status, record])
        refresh.click(lambda: gr.Dropdown(choices=assistant.records()), outputs=record)
        demo.load(lambda: gr.Dropdown(choices=assistant.records()), outputs=record)

        # другая запись — свой транскрипт и пустой чат
        record.change(
            lambda tid: (assistant.transcript_text(tid), [], radio([]), "", radio([])),
            inputs=record,
            outputs=[text, chat, citations, points, point_refs],
        )
        download.click(assistant.export_file, [record, fmt], file)

        # вопрос появляется в чате сразу, ответ — когда его допишет LLM (десятки секунд на CPU)
        pending = gr.State("")

        def show_question(q: str, history: list[Message]) -> tuple[Any, ...]:
            q = q.strip()
            if not q:
                return history, "", ""
            return [*history, {"role": "user", "content": q}], "", q

        def answer(tid: int | None, q: str, history: list[Message]) -> tuple[Any, ...]:
            if not q:
                return history, radio([])
            new_history, refs = assistant.ask(tid, q, history[:-1])
            return new_history, radio(refs)

        for trigger in (send.click, question.submit):
            trigger(show_question, [question, chat], [chat, question, pending]).then(
                answer, [record, pending, chat], [chat, citations]
            )

        def on_summary(tid: int | None) -> tuple[str, Any]:
            md, refs = assistant.summary(tid)
            return md, radio(refs)

        def on_tasks(tid: int | None) -> tuple[str, Any]:
            md, refs = assistant.tasks(tid)
            return md, radio(refs)

        summary_btn.click(on_summary, record, [points, point_refs])
        tasks_btn.click(on_tasks, record, [points, point_refs])

        def on_search(q: str, tid: int | None, every: bool) -> tuple[str, Any]:
            md, refs = assistant.search(q, tid, every)
            return md, radio(refs)

        find.click(on_search, [query, record, everywhere], [hits, hit_refs])
        query.submit(on_search, [query, record, everywhere], [hits, hit_refs])

    return demo
