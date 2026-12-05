import pytest

from voice.llm.retrieval import (
    asked_moment,
    best_match,
    parse_times,
    rank_semantic,
    rank_windows,
    select_context,
    stems,
    window_at,
)
from voice.llm.windows import Window

from .conftest import FakeEmbedder


@pytest.fixture
def windows() -> list[Window]:
    return [
        Window(0, 45, "Добрый день, начинаем планёрку."),
        Window(45, 90, "Завтра обещают сильный дождь, погода испортится."),
        Window(90, 135, "Иван подготовит отчёт к пятнице."),
        Window(140, 180, "По погоде: зонты не забудьте, дождь до вечера."),
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Что говорилось на 12:30?", [750.0]),
        ("а в 1:02:03", [3723.0]),
        ("между 0:05 и 01:10", [5.0, 70.0]),
        ("версия 10:20:30:40", []),  # не тайм-код
        ("на 5:75", []),  # секунд не бывает больше 59
        ("про погоду", []),
    ],
)
def test_parse_times(text: str, expected: list[float]) -> None:
    assert parse_times(text) == expected


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Что было на 12:30?", 750.0),
        ("А что говорили в 1:02:03", 3723.0),
        ("What was said at 0:45?", 45.0),
        ("Что нужно сделать к 12:00?", None),  # срок, а не момент записи
        ("О чём шла речь на 5:00?", 300.0),
        ("Что обсуждали около 2:00 в записи?", 120.0),
        # время события, а не позиция в записи: вопрос по содержанию
        ("Встречу перенесли с 10:00 на 11:30?", None),
        ("Совещание в 15:00 отменили?", None),
        ("про погоду", None),
    ],
)
def test_asked_moment(question: str, expected: float | None) -> None:
    assert asked_moment(question) == expected


@pytest.mark.parametrize(("t", "expected"), [(0, 0), (60, 1), (137, 3), (180, 3), (181, None)])
def test_window_at(windows: list[Window], t: float, expected: int | None) -> None:
    assert window_at(windows, t) == expected


def test_window_at_empty() -> None:
    assert window_at([], 0) is None


def test_stems_ignore_question_words() -> None:
    assert stems("Что говорилось про погоду?") == {"погод"}


def test_rank_matches_word_forms(windows: list[Window]) -> None:
    # «погода» в вопросе находит и «погода», и «погоде»; при равенстве — раньше по времени
    assert rank_windows(windows, "Какая будет погода и дождь?") == [windows[1], windows[3]]
    assert rank_windows(windows, "что говорилось") == []
    assert rank_windows(windows, "отчёт", top_k=1) == [windows[2]]


def test_select_time_question(windows: list[Window]) -> None:
    ctx = select_context(windows, "Что было на 1:30?", max_chars=10_000)
    assert ctx.mode == "time"
    assert ctx.asked_time == 90
    assert ctx.windows == [windows[1]]  # только окно с моментом 1:30, без соседей


def test_select_time_outside_recording(windows: list[Window]) -> None:
    ctx = select_context(windows, "Что было на 10:00?", max_chars=10_000)
    assert ctx.mode == "time"
    assert ctx.windows == []


def test_select_full_when_short(windows: list[Window]) -> None:
    ctx = select_context(windows, "О чём запись?", max_chars=10_000)
    assert ctx.mode == "full"
    assert ctx.windows == windows


def test_select_search_when_long(windows: list[Window]) -> None:
    ctx = select_context(windows, "Кто готовит отчёт?", max_chars=100)
    assert ctx.mode == "keyword"
    assert ctx.windows == [windows[2]]


def test_search_trims_to_limit(windows: list[Window]) -> None:
    ctx = select_context(windows, "погода дождь", max_chars=80)
    assert ctx.windows == [windows[1]]


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder([{"погод", "дожд"}, {"зонт"}, {"отчёт", "report"}, {"планёрк"}])


def test_rank_semantic_best_first(windows: list[Window], embedder: FakeEmbedder) -> None:
    # про погоду — окна 1 и 3, но про зонт говорят только в окне 3: оно ближе к вопросу
    found = rank_semantic(windows, "Нужен ли зонт, какая погода?", embedder, top_k=2)
    assert found == [windows[3], windows[1]]
    # e5 требует префиксов query:/passage:
    assert embedder.calls[0] == ["query: Нужен ли зонт, какая погода?"]
    assert embedder.calls[1][0] == "passage: Добрый день, начинаем планёрку."


def test_rank_semantic_cross_language(windows: list[Window], embedder: FakeEmbedder) -> None:
    # вопрос по-английски, транскрипт по-русски: в общем векторном пространстве это не мешает
    assert rank_semantic(windows, "Who writes the report?", embedder, top_k=1) == [windows[2]]


def test_select_semantic_when_long(windows: list[Window], embedder: FakeEmbedder) -> None:
    ctx = select_context(windows, "Что с погодой?", max_chars=10_000, embedder=embedder)
    assert ctx.mode == "full"  # короткая запись: поиск не нужен
    assert embedder.calls == []

    ctx = select_context(windows, "Что с погодой?", max_chars=150, embedder=embedder, top_k=2)
    assert ctx.mode == "semantic"
    assert ctx.windows == [windows[1], windows[3]]  # в порядке времени


def test_semantic_trim_drops_least_relevant(windows: list[Window], embedder: FakeEmbedder) -> None:
    # оба погодных окна не влезают: остаётся самое близкое (окно 3), хоть оно и позже
    question = "Нужен ли зонт, какая погода?"
    ctx = select_context(windows, question, max_chars=80, embedder=embedder, top_k=2)
    assert ctx.windows == [windows[3]]


def test_best_match(windows: list[Window], embedder: FakeEmbedder) -> None:
    assert best_match("Нужен зонт", windows, embedder) == windows[3]
    assert best_match("Иван делает отчёт", windows, None) == windows[2]  # по словам
    assert best_match("ничего общего", windows, None) is None
    assert best_match("", windows, embedder) is None
    assert best_match("отчёт", [], embedder) is None
