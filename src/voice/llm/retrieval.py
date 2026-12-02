"""Выбор фрагментов транскрипта, которые пойдут в промпт.

Три случая:
- в вопросе есть время ("что было на 12:30?") — берём окно с этим моментом (без соседей:
  на настоящей Qwen-1.5B соседние окна сбивали модель, и она пересказывала не то окно);
- транскрипт короткий — отдаём модели целиком;
- транскрипт длинный — ищем окна, близкие к вопросу по смыслу (эмбеддинги multilingual-e5-small);
  если модель эмбеддингов не задана — окна, где встречаются слова из вопроса.
"""

import re
from dataclasses import dataclass

from voice.llm.embeddings import Embedder
from voice.llm.windows import Window, format_window

# 12:30, 1:02:03; не путаем с частью длинного числа вроде 10:20:30:40
TIME_RE = re.compile(r"(?<![\d:])(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?![\d:])")

# служебные слова вопросов — по ним искать бесполезно
STOP_WORDS = {
    "что", "как", "где", "когда", "кто", "про", "это", "был", "была", "было", "были",
    "говорилось", "говорили", "говорил", "говорила", "сказал", "сказали", "записи", "запись",
    "вообще", "такое", "какой", "какие", "какая", "или", "для", "его", "она", "они",
    "what", "was", "were", "said", "about", "the", "and", "did", "does", "how", "who",
}  # fmt: skip

STEM_LENGTH = 5  # грубый «стемминг»: погода/погоду/погодой -> «погод»


@dataclass
class Context:
    windows: list[Window]
    mode: str  # "time" | "full" | "semantic" | "keyword"
    asked_time: float | None = None


def parse_times(text: str) -> list[float]:
    """Все тайм-коды в тексте, в секундах: 'на 12:30' -> [750.0]."""
    result = []
    for hours, minutes, seconds in TIME_RE.findall(text):
        m, s = int(minutes), int(seconds)
        if s >= 60 or (hours and m >= 60):
            continue
        result.append(float(int(hours or 0) * 3600 + m * 60 + s))
    return result


def window_at(windows: list[Window], t: float) -> int | None:
    """Индекс окна, в которое попадает момент t (или ближайшего, если t в паузе между окнами)."""
    if not windows or t > windows[-1].end:
        return None
    for i, w in enumerate(windows):
        if t <= w.end:
            return i
    return None  # недостижимо, оставлено для mypy


def stems(text: str) -> set[str]:
    words = re.findall(r"\w+", text.lower())
    return {w[:STEM_LENGTH] for w in words if len(w) >= 3 and w not in STOP_WORDS}


def rank_windows(windows: list[Window], question: str, top_k: int = 4) -> list[Window]:
    """Окна, где больше всего слов из вопроса; лучшие — первыми."""
    query = stems(question)
    if not query:
        return []
    scored = [(len(query & stems(w.text)), i) for i, w in enumerate(windows)]
    best = sorted([x for x in scored if x[0] > 0], key=lambda x: (-x[0], x[1]))[:top_k]
    return [windows[i] for _, i in best]


def rank_semantic(
    windows: list[Window], question: str, embedder: Embedder, top_k: int = 4
) -> list[Window]:
    """Окна, ближайшие к вопросу по смыслу (косинусная близость эмбеддингов e5).

    Находит «погода» по фразе «обещают дождь», и вопрос на английском — по русскому тексту.
    Лучшие — первыми.
    """
    query = embedder.embed([f"query: {question}"])[0]
    passages = embedder.embed([f"passage: {w.text}" for w in windows])
    scores = passages @ query  # векторы нормированы: скалярное произведение = косинус
    best = sorted(range(len(windows)), key=lambda i: -float(scores[i]))[:top_k]
    return [windows[i] for i in best]


def best_match(text: str, windows: list[Window], embedder: Embedder | None) -> Window | None:
    """Окно, которое подтверждает текст ответа (или пункта конспекта).

    Тот же поиск, что и для вопроса, только ищем по тексту, который написала модель.
    Без модели эмбеддингов — по общим словам; если общих слов нет — None.
    """
    if not windows or not text.strip():
        return None
    if embedder is not None:
        return rank_semantic(windows, text, embedder, top_k=1)[0]
    found = rank_windows(windows, text, top_k=1)
    return found[0] if found else None


def total_chars(windows: list[Window]) -> int:
    return sum(len(format_window(w)) + 1 for w in windows)


def select_context(
    windows: list[Window],
    question: str,
    max_chars: int,
    embedder: Embedder | None = None,
    top_k: int = 4,
) -> Context:
    times = parse_times(question)
    if times:
        idx = window_at(windows, times[0])
        if idx is None:
            return Context(windows=[], mode="time", asked_time=times[0])
        return Context(windows=[windows[idx]], mode="time", asked_time=times[0])

    if total_chars(windows) <= max_chars:
        return Context(windows=windows, mode="full")

    if embedder is not None:
        found, mode = rank_semantic(windows, question, embedder, top_k), "semantic"
    else:
        found, mode = rank_windows(windows, question, top_k), "keyword"
    while found and total_chars(found) > max_chars:
        found = found[:-1]  # не влезает в промпт — выкидываем наименее подходящее окно
    # модели проще читать фрагменты по порядку, как связный текст
    return Context(windows=sorted(found, key=lambda w: w.start), mode=mode)
