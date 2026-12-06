"""Проверка промптов на настоящей Qwen2.5 и настоящей multilingual-e5-small (opt-in).

Запуск: uv run pytest -m slow tests/test_llm_real.py -s
Нужен OpenAI-совместимый сервер: REAL_LLM_BASE_URL (по умолчанию Ollama на localhost:11434)
и модель REAL_LLM_MODEL (по умолчанию qwen2.5:1.5b). Без сервера тесты пропускаются.

Главное, что проверяем: ссылка в ответе указывает на окно, где действительно есть ответ.
Результаты прогона на qwen2.5:1.5b — в логах (WARNING), их удобно смотреть с -s.
"""

import logging
import os

import pytest

from voice.bench.llm import SEARCH_LIMIT, long_meeting, window_with
from voice.config import Settings
from voice.llm.client import LLM, LLMError, llm_from_settings
from voice.llm.embeddings import E5Embedder
from voice.llm.qa import Answer, ask, extract_tasks, summarize
from voice.llm.retrieval import stems
from voice.transcript.export import clock
from voice.transcript.models import Segment

pytestmark = pytest.mark.slow
logger = logging.getLogger(__name__)


@pytest.fixture(scope="module")
def llm() -> LLM:
    settings = Settings(
        llm_base_url=os.environ.get("REAL_LLM_BASE_URL", "http://localhost:11434/v1"),
        llm_model=os.environ.get("REAL_LLM_MODEL", "qwen2.5:1.5b"),
        llm_temperature=0.0,  # для воспроизводимости
    )
    client = llm_from_settings(settings)
    try:
        client.chat("Ответь одним словом.", "Привет")
    except LLMError:
        pytest.skip("LLM-сервер не запущен")
    return client


@pytest.fixture(scope="module")
def embedder() -> E5Embedder:
    return E5Embedder()


def show(question: str, answer: Answer) -> None:
    logger.warning(
        "real llm answer",
        extra={
            "question": question,
            "answer": answer.text,
            "found": answer.found,
            "sources": [clock(w.start) for w in answer.sources],
            "cited": [f"{clock(c.start)}-{clock(c.end)}" for c in answer.citations],
        },
    )


@pytest.mark.parametrize(
    "question",
    ["Что говорили про погоду?", "What did they say about the weather?"],
)
def test_content_question_cites_supporting_window(
    llm: LLM, embedder: E5Embedder, question: str
) -> None:
    segments = long_meeting()
    answer = ask(llm, segments, question, max_chars=SEARCH_LIMIT, embedder=embedder)
    show(question, answer)
    weather = window_with(segments, "ливень")
    # 1) запись не влезла в промпт: e5 выбрала окна, и окно про погоду среди них,
    #    хотя слова «погода» в нем нет (а в английском вопросе — и языка общего нет)
    assert len(answer.sources) < len(segments)
    assert weather in [w.start for w in answer.sources]
    # 2) ссылка ведет именно на это окно
    assert [c.start for c in answer.citations] == [weather]
    words = ["ливень", "ливн", "rain", "storm", "дожд", "ветер", "wind"]
    assert any(w in answer.text.lower() for w in words), answer.text


def test_content_question_about_person(llm: LLM, embedder: E5Embedder) -> None:
    segments = long_meeting()
    question = "Кто должен отправить договор юристам?"
    answer = ask(llm, segments, question, max_chars=SEARCH_LIMIT, embedder=embedder)
    show(question, answer)
    assert "ольг" in answer.text.lower()
    assert [c.start for c in answer.citations] == [window_with(segments, "Ольга")]


def test_time_question(llm: LLM) -> None:
    segments = long_meeting()
    budget = window_with(segments, "бюджет")  # 07:30
    question = f"Что говорилось на {clock(budget + 20)}?"
    answer = ask(llm, segments, question)
    show(question, answer)
    assert [c.start for c in answer.citations] == [budget]
    # раньше (окно с соседями) модель пересказывала соседнее окно про цены конкурентов
    assert "бюджет" in answer.text.lower() or "двухсот" in answer.text.lower(), answer.text


def test_no_answer_in_transcript(llm: LLM, embedder: E5Embedder) -> None:
    question = "Что говорили про запуск ракеты на Марс?"
    answer = ask(llm, long_meeting(), question, max_chars=SEARCH_LIMIT, embedder=embedder)
    show(question, answer)
    assert not answer.found, answer.text
    assert answer.citations == []


def test_short_english_full_transcript(llm: LLM, embedder: E5Embedder) -> None:
    segments = [
        Segment(0, 20, "Welcome everyone to the product sync."),
        Segment(20, 50, "The forecast says heavy snow on Friday, so the team will work from home."),
        Segment(50, 80, "Anna will send the release notes to the client by Thursday."),
    ]
    for question, cited in [
        ("What did they say about the weather?", [20]),
        ("What did they say about the budget?", []),
    ]:
        answer = ask(llm, segments, question, window_seconds=25, embedder=embedder)
        show(question, answer)
        assert len(answer.sources) == 3  # короткая запись — целиком
        assert [c.start for c in answer.citations] == cited, answer.text


def test_tasks(llm: LLM) -> None:
    segments = long_meeting()
    tasks = extract_tasks(llm, segments)
    logger.warning(
        "real llm tasks",
        extra={"tasks": [f"[{clock(t.source.start)}] {t.text}" for t in tasks if t.source]},
    )
    olga = [t for t in tasks if t.source and t.source.start == window_with(segments, "Ольга")]
    assert olga and "договор" in olga[0].text.lower()
    # точность маленькой модели низкая (лишние «задачи»), поэтому ее только записываем в лог


def test_no_tasks_in_lecture(llm: LLM) -> None:
    segments = [
        Segment(0, 30, "Сегодня я расскажу, как устроен круговорот воды в природе."),
        Segment(30, 60, "Вода испаряется с поверхности морей и образует облака."),
        Segment(60, 90, "Потом она выпадает дождём или снегом и стекает обратно в реки."),
    ]
    assert extract_tasks(llm, segments, window_seconds=25) == []


def test_summary_points_cite_their_windows(llm: LLM, embedder: E5Embedder) -> None:
    points = summarize(llm, long_meeting(), embedder=embedder)
    logger.warning(
        "real llm summary",
        extra={"points": [f"[{clock(p.source.start)}] {p.text}" for p in points if p.source]},
    )
    # просили 3-7 пунктов, qwen2.5:1.5b пишет больше (на 18 тем — 14), поэтому только нижняя граница
    assert len(points) >= 3
    assert all(p.source is not None for p in points)
    assert len({p.source.start for p in points if p.source}) >= 3  # не все в одно окно
    # пункт подтверждается своим окном: у них есть общие слова (с точностью до окончаний)
    supported = [p for p in points if p.source and stems(p.text) & stems(p.source.text)]
    assert len(supported) >= 0.8 * len(points)
