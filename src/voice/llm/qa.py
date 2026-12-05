"""Ответы на вопросы по транскрипту, конспект и список задач.

Главный принцип: модель пишет только текст, а тайм-коды расставляет код.
- вопрос про время ("что было на 12:30?") — ссылка на окно (~45 с), где этот момент;
- вопрос по смыслу — ссылка на фразу (сегмент whisper) из прочитанных моделью окон,
  ближе всего по смыслу к ответу модели (эмбеддинги e5);
- пункт конспекта — так же, на ближайшую по смыслу фразу записи;
- задача — на фразу, где прозвучало поручение (см. extract_tasks).
Ссылка — кусок записи (начало и конец), его и проигрывает интерфейс.
"""

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Protocol

from voice.llm import prompts
from voice.llm.embeddings import Embedder
from voice.llm.retrieval import TIME_RE, best_match, select_context, stems
from voice.llm.windows import Window, chunk_windows, format_windows, group_windows, segments_in
from voice.transcript.export import clock
from voice.transcript.models import Segment

logger = logging.getLogger(__name__)

EMPTY = "Транскрипт пуст: в записи не распознано речи."


class ChatModel(Protocol):
    """Всё, что умеет chat(system, user) -> str: настоящий LLM или подделка в тестах."""

    def chat(self, system: str, user: str) -> str: ...


@dataclass
class Answer:
    text: str
    found: bool = True  # False — в записи нет ответа (или нет такого момента)
    # фрагменты, которые видела модель (для логов и тестов: что попало в промпт)
    sources: list[Window] = field(default_factory=list)
    citations: list[Window] = field(default_factory=list)  # фрагменты, которые надо проиграть


@dataclass
class Point:
    """Пункт конспекта или задача + фрагмент записи, откуда он взят."""

    text: str
    source: Window | None


def is_russian(text: str) -> bool:
    return re.search(r"[а-яё]", text.lower()) is not None


# маркер пункта списка в начале строки: «- », «* », «• », «1. », «2) »
LIST_MARKER_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")

# метка-ссылка, которую модель ставит в пункте сама: «[00:45]», «[00:00-00:44]», «(1:02:03)»,
# или время в самом начале пункта: «00:45 — Переезд офиса». Время внутри фразы
# («совещание перенесли на 12:30») — часть смысла, его не трогаем.
TIME_SPAN = rf"{TIME_RE.pattern}(?:\s*[-–—]\s*{TIME_RE.pattern})?"
CITATION_RE = re.compile(rf"\s*[\[(]\s*{TIME_SPAN}\s*[\])]|^\s*{TIME_SPAN}\s*[:\-–—]?\s*")

# одно и то же слово 4+ раза подряд: «арктического арктического арктического ...»
LOOP_RE = re.compile(r"\b(\w{3,})(?:[\s,]+\1\b){3,}", re.IGNORECASE)


def cut_loop(text: str) -> str:
    """Обрезать зацикливание модели до последнего законченного предложения перед ним.

    Настоящая Qwen-1.5B на пересказе выдала «...взглядов арктического арктического ...»
    и повторяла слово, пока не кончился лимит max_tokens.
    """
    loop = LOOP_RE.search(text)
    if not loop:
        return text
    head = text[: loop.start()]
    end = max(head.rfind(c) for c in ".!?…")
    return head[: end + 1] if end >= 0 else head.rstrip(" ,") + "…"


def clean(text: str, drop_times: bool = False) -> str:
    """Убрать то, что маленькая модель любит дописывать: «Ответ:», маркер списка.

    drop_times — убрать метки-ссылки вроде [00:45-01:29] (CITATION_RE): в пунктах конспекта
    модель часто ставит неверное время, а правильное код подставит сам. Время внутри фразы
    остаётся. В ответах и задачах метки не трогаем: это может быть «на 07:50 говорили...».
    """
    # Qwen-1.5B иногда повторяет вопрос из промпта: «Вопрос: ... (пустая строка) Ответ: ...»
    text = re.sub(r"^\s*(вопрос|question)\s*:[^\n]*\n+", "", text.strip(), flags=re.IGNORECASE)
    text = re.sub(r"^\s*(ответ|answer)\s*:\s*", "", text, flags=re.IGNORECASE)
    text = LIST_MARKER_RE.sub("", text)
    if drop_times:
        text = CITATION_RE.sub("", text)
    text = cut_loop(text).strip(" \t-—:")
    # ответ целиком в кавычках: "За церемонию. ..." — кавычки лишние
    if len(text) > 1 and text[0] in '"«' and text[-1] in '"»':
        text = text[1:-1].strip()
    # одна непарная кавычка в конце: «...конкретные вопросы."» (видели в ответе Qwen-1.5B)
    if text.endswith('"') and text.count('"') % 2 == 1:
        text = text[:-1].rstrip()
    return text


def is_no_answer(text: str) -> bool:
    # проверяем только начало: модель пишет «Нет ответа.», «НЕТ ОТВЕТА», «Ответ: НЕТ ОТВЕТА»
    return clean(text).upper().startswith(prompts.NO_ANSWER)


# слова, которыми модель обрамляет пересказ; их нет во фрагменте, но это не выдумка
RETELL_WORDS = stems("фрагменте говорится рассказывается речь идёт идет том также этом")


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?…])\s+", text.strip()) if s]


def grounded(retell: str, source: str, min_share: float = 0.5) -> str:
    """Оставить в пересказе только предложения, которые опираются на фрагмент.

    Qwen-1.5B иногда дописывает к пересказу предложение, которого во фрагменте нет.
    Предложение остаётся, если хотя бы min_share его значимых слов (по основам, как в поиске)
    встречаются во фрагменте. Если не осталось ничего — показываем начало самого фрагмента.
    """
    words = stems(source)
    kept = []
    for sentence in sentences(retell):
        own = stems(sentence) - RETELL_WORDS
        if not own or len(own & words) / len(own) >= min_share:
            kept.append(sentence)
    if kept:
        return " ".join(kept)
    quote = " ".join(sentences(source)[:2])
    return f"«{quote}»"


def no_answer(question: str, sources: list[Window]) -> Answer:
    text = (
        "В записи нет ответа на этот вопрос."
        if is_russian(question)
        else "The recording does not answer this question."
    )
    return Answer(text=text, found=False, sources=sources)


def ask(
    llm: ChatModel,
    segments: list[Segment],
    question: str,
    max_chars: int = 6000,
    window_seconds: float = 45.0,
    embedder: Embedder | None = None,
    top_k: int = 4,
) -> Answer:
    """Ответ на вопрос и фрагменты записи, которые его подтверждают.

    embedder (multilingual-e5-small) нужен для длинных записей — выбрать окна, близкие к вопросу,
    и для любых записей — найти окно, на котором основан ответ. Без него — поиск по словам.
    """
    windows = group_windows(segments, window_seconds)
    if not windows:
        return Answer(text=EMPTY, found=False)

    context = select_context(windows, question, max_chars, embedder, top_k)
    logger.info(
        "question context",
        extra={"mode": context.mode, "windows": len(context.windows), "question": question},
    )

    # на эти случаи модель не нужна: ответ известен заранее, а LLM могла бы что-то выдумать
    if context.mode == "time" and not context.windows:
        asked, length = clock(context.asked_time or 0), clock(windows[-1].end)
        return Answer(text=f"В записи нет момента {asked}: она длится {length}.", found=False)
    if not context.windows:
        return no_answer(question, [])

    if context.mode == "time":
        # спросили про момент: модель пересказывает окно с ним, ссылка — на это окно
        window = context.windows[0]
        reply = llm.chat(prompts.RETELL_SYSTEM, prompts.RETELL_USER.format(transcript=window.text))
        retell = grounded(clean(reply), window.text)
        text = f"{clock(window.start)}–{clock(window.end)}: {retell}"
        return Answer(text=text, sources=context.windows, citations=context.windows)

    user = prompts.QA_USER.format(transcript=format_windows(context.windows), question=question)
    text = clean(llm.chat(prompts.QA_SYSTEM, user))
    if is_no_answer(text):
        return no_answer(question, context.windows)
    source = best_match(text, segments_in(context.windows, segments), embedder)
    return Answer(text=text, sources=context.windows, citations=[source] if source else [])


def bullets(text: str) -> list[str]:
    """Пункты списка из ответа модели (по пункту на строку), без маркеров и тайм-кодов.

    На записи из несвязанных фраз и Qwen-1.5B, и Qwen-3B начинали повторять одни и те же пункты,
    пока не упирались в max_tokens. Поэтому повторы убираем, а пункт, который совпадает
    с началом уже взятого, — это последний, оборванный лимитом («Мутации и их»), его тоже.
    Если в ответе есть строки-пункты («- ...», «1. ...»), остальные строки — это вступление
    модели вроде «Вот конспект:», а не пункты.
    """
    lines = text.splitlines()
    marked = [line for line in lines if LIST_MARKER_RE.match(line)]
    kept: list[str] = []
    for line in marked or lines:
        line = clean(line, drop_times=True)
        key = line.lower().rstrip(" .…")
        if len(line) > 3 and not any(k.lower().startswith(key) for k in kept):
            kept.append(line)
    return kept


def summarize(
    llm: ChatModel,
    segments: list[Segment],
    max_chars: int = 6000,
    window_seconds: float = 45.0,
    embedder: Embedder | None = None,
) -> list[Point]:
    """Конспект: пункты с фрагментами записи.

    Длинная запись: конспект каждой части, потом их объединение (map-reduce, merge_points).
    """
    windows = group_windows(segments, window_seconds)
    chunks = chunk_windows(windows, max_chars)
    parts = []
    for chunk in chunks:
        user = prompts.SUMMARY_USER.format(transcript=format_windows(chunk))
        parts.append(llm.chat(prompts.SUMMARY_SYSTEM, user))
    points = [b for part in parts for b in bullets(part)]
    if len(parts) > 1:
        points = merge_points(llm, points, max_chars)
    phrases = segments_in(windows, segments)
    return [Point(b, best_match(b, phrases, embedder)) for b in points]


def pack_points(points: list[str], max_chars: int) -> list[str]:
    """Пункты строками «- пункт», пачками не длиннее max_chars (длинный пункт обрезается)."""
    batches: list[str] = []
    lines: list[str] = []
    size = 0
    for point in points:
        line = f"- {point}"[:max_chars]
        if lines and size + len(line) > max_chars:
            batches.append("\n".join(lines))
            lines, size = [], 0
        lines.append(line)
        size += len(line) + 1  # + перевод строки
    if lines:
        batches.append("\n".join(lines))
    return batches


def merge_points(
    llm: ChatModel, points: list[str], max_chars: int, max_rounds: int = 3
) -> list[str]:
    """Объединить пункты частей в один конспект; ни один запрос не длиннее max_chars.

    Если пункты не влезают в один запрос, модель сжимает их пачками, и так по кругу,
    пока всё не поместится в одну пачку. Модель, которая не сокращает пункты,
    не зациклит это: после max_rounds кругов возвращаем то, что есть.
    """
    for _ in range(max_rounds):
        batches = pack_points(points, max_chars)
        merged = [
            b for batch in batches for b in bullets(llm.chat(prompts.SUMMARY_MERGE_SYSTEM, batch))
        ]
        if len(batches) <= 1:
            return merged
        points = merged
    return points


def parse_task(text: str) -> str | None:
    """«ЗАДАЧА: Иван — отчёт — к пятнице» -> «Иван — отчёт — к пятнице»; всё остальное — None."""
    text = clean(text)
    if not text.upper().startswith(prompts.TASK_PREFIX):
        return None
    task = text[len(prompts.TASK_PREFIX) :].strip()
    # настоящая Qwen-1.5B отвечала и так: «ЗАДАЧА: НЕТ»
    if task.strip(" .").upper() in ("", prompts.NO_TASK):
        return None
    return task


def parse_tasks(text: str) -> list[str]:
    """Все поручения из ответа модели: по строке «ЗАДАЧА: ...» на каждое."""
    return [task for line in text.splitlines() if (task := parse_task(line))]


def extract_tasks(
    llm: ChatModel,
    segments: list[Segment],
    window_seconds: float = 45.0,
    embedder: Embedder | None = None,
) -> list[Point]:
    """Задачи и поручения, каждая — с фразой записи, где она прозвучала.

    1. Модель читает окно (~45 с) и перечисляет кандидатов, по строке на поручение.
    2. Код находит фразу окна (сегмент whisper), на которой основан кандидат, и модель
       проверяет только эту фразу. На смешанном окне (новости, цифры и пара поручений)
       настоящая Qwen-3B называла задачами и новости; на одной фразе так не ошибалась.
    Час записи — ~80 окон плюс по запросу на каждого кандидата.
    """
    started = time.perf_counter()
    tasks: list[Point] = []
    for w in group_windows(segments, window_seconds):
        reply = llm.chat(prompts.TASK_SYSTEM, prompts.TASK_USER.format(text=w.text))
        for candidate in parse_tasks(reply):
            source = best_match(candidate, segments_in([w], segments), embedder)
            if source is None or any(t.source == source for t in tasks):
                continue  # не на что опереться или эта фраза уже дала задачу
            check = llm.chat(
                prompts.TASK_CHECK_SYSTEM, prompts.TASK_CHECK_USER.format(text=source.text)
            )
            if parse_task(check):
                tasks.append(Point(candidate, source))
    logger.info(
        "tasks extracted",
        extra={"tasks": len(tasks), "seconds": round(time.perf_counter() - started, 1)},
    )
    return tasks
