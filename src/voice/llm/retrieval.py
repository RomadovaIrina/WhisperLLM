"""Выбор фрагментов транскрипта, которые пойдут в промпт.

Три случая:
- вопрос про момент записи ("что было на 12:30?") — берём окно с этим моментом (без соседей:
  на настоящей Qwen-1.5B соседние окна сбивали модель, и она пересказывала не то окно).
  Время считается моментом записи, только если перед ним «на / в / около / at» и в вопросе
  больше ничего нет, кроме «что было / что обсуждали». «Что сделать к 12:00?» (срок) и
  «Встречу перенесли с 10:00 на 11:30?» (время события) идут обычным путём;
- транскрипт короткий — отдаём модели целиком;
- транскрипт длинный — ищем окна, близкие к вопросу по смыслу (эмбеддинги multilingual-e5-small);
  если модель эмбеддингов не задана — окна, где встречаются слова из вопроса.
"""

import re
from dataclasses import dataclass

from voice.llm.embeddings import Embedder
from voice.llm.windows import Window, format_window

# 12:30, 1:02:03; не путаем с частью длинного числа вроде 10:20:30:40.
# Двоеточие сразу после времени допустимо: «00:00-00:44: Переезд офиса»
TIME_RE = re.compile(r"(?<![\d:])(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?!:?\d)")

# служебные слова вопросов — по ним искать бесполезно
STOP_WORDS = {
    "что", "как", "где", "когда", "кто", "про", "это", "был", "была", "было", "были",
    "говорилось", "говорили", "говорил", "говорила", "сказал", "сказали", "записи", "запись",
    "вообще", "такое", "какой", "какие", "какая", "или", "для", "его", "она", "они",
    "what", "was", "were", "said", "about", "the", "and", "did", "does", "how", "who",
}  # fmt: skip

# «на 12:30», «в 1:02:03», «около 5:00», «at 3:20» — вопрос про момент записи
MOMENT_RE = re.compile(rf"\b(?:на|в|во|около|at|around)\s+{TIME_RE.pattern}", re.IGNORECASE)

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


def asked_moment(question: str) -> float | None:
    """Момент записи, о котором спрашивают («что было на 12:30?» -> 750.0), иначе None.

    Если в вопросе есть другие слова по существу («встречу перенесли на 11:30?»), время —
    это время события из разговора, а не позиция в записи.
    """
    match = MOMENT_RE.search(question)
    if not match or stems(TIME_RE.sub(" ", question)) - MOMENT_WORDS:
        return None
    times = parse_times(match.group(0))
    return times[0] if times else None


def window_at(windows: list[Window], t: float) -> int | None:
    """Индекс окна, в которое попадает момент t (если t в паузе между окнами — следующего)."""
    return next((i for i, w in enumerate(windows) if t <= w.end), None)


def stems(text: str) -> set[str]:
    words = re.findall(r"\w+", text.lower())
    return {w[:STEM_LENGTH] for w in words if len(w) >= 3 and w not in STOP_WORDS}


# слова вопроса про сам момент записи: «о чём шла речь на 5:00?», «what happened at 1:30?»
MOMENT_WORDS = stems(
    "около происходило обсуждали обсуждалось звучало прозвучало чём чем шла речь "
    "перескажи расскажи минуте моменте секунде "
    "around happened happening discussed talked mentioned recording minute moment"
)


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
    moment = asked_moment(question)
    if moment is not None:
        idx = window_at(windows, moment)
        found = [] if idx is None else [windows[idx]]
        return Context(windows=found, mode="time", asked_time=moment)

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
