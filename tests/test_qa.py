import pytest

from voice.llm import prompts
from voice.llm.qa import (
    Point,
    ask,
    bullets,
    clean,
    extract_tasks,
    grounded,
    is_no_answer,
    parse_task,
    parse_tasks,
    summarize,
)
from voice.llm.windows import Window
from voice.transcript.models import Segment

from .conftest import FakeEmbedder, FakeLLM, RuleLLM


@pytest.fixture
def meeting() -> list[Segment]:
    """~3 минуты планёрки; окна по 45 секунд совпадают с сегментами."""
    return [
        Segment(0, 20, "Добрый день, начинаем планёрку."),
        Segment(20, 50, "Завтра обещают сильный дождь."),
        Segment(50, 95, "Иван подготовит отчёт к пятнице."),
        Segment(95, 180, "Мария созвонится с заказчиком."),
    ]


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder([{"погод", "дожд", "weather", "rain"}, {"отчёт", "report"}, {"заказчик"}])


def test_ask_full_transcript_cites_supporting_window(
    meeting: list[Segment], embedder: FakeEmbedder
) -> None:
    llm = FakeLLM("Ответ: Обещают сильный дождь.")
    answer = ask(llm, meeting, "Что говорили про погоду?", embedder=embedder)

    assert answer.text == "Обещают сильный дождь."  # «Ответ:» убран
    assert answer.found
    assert len(answer.sources) == 4  # запись короткая — модель видела все окна
    # ссылку ставит код: окно, ближайшее по смыслу к ответу модели
    assert answer.citations == [Window(20, 50, "Завтра обещают сильный дождь.")]
    system, user = llm.calls[0]
    assert system == prompts.QA_SYSTEM
    assert "[00:00-00:20] Добрый день, начинаем планёрку.\n[00:20-00:50] Завтра" in user
    assert user.endswith("Вопрос: Что говорили про погоду?\nОтвет:")


def test_citation_is_the_supporting_sentence_not_a_diluted_window() -> None:
    # Настоящая запись: e5 сравнивала ответ с целыми окнами по 40 с. Окно, где перенос встречи
    # стоит среди других новостей, проиграло окну с другим «перенесли». Теперь ищем по сегментам.
    segments = [
        Segment(0, 8, "Встречу с заказчиком перенесли на 11:30."),
        Segment(8, 40, "Охват вырос, сайт обновили, продажи растут, логотип новый."),
        Segment(50, 58, "Совещание перенесли на пятницу."),
    ]
    embedder = FakeEmbedder(
        [{"встреч"}, {"совещан"}, {"перенес"}, {"охват", "сайт", "продаж", "логотип"}]
    )
    llm = FakeLLM("Встречу перенесли на 11:30.")
    answer = ask(llm, segments, "Встречу перенесли с 10:00 на 11:30?", embedder=embedder)
    assert answer.citations == [Window(0, 8, "Встречу с заказчиком перенесли на 11:30.")]


def test_ask_cites_by_words_without_embedder(meeting: list[Segment]) -> None:
    answer = ask(FakeLLM("Иван готовит отчёт."), meeting, "Кто готовит отчёт?")
    assert [c.start for c in answer.citations] == [50]


def test_ask_ignores_wrong_timestamp_from_model(
    meeting: list[Segment], embedder: FakeEmbedder
) -> None:
    # настоящая Qwen-1.5B путала тайм-коды; ссылка всё равно на окно, где говорят о дожде
    answer = ask(FakeLLM("Будет дождь [00:50]."), meeting, "Что с погодой?", embedder=embedder)
    assert [c.start for c in answer.citations] == [20]


def test_ask_about_time_cites_that_window(meeting: list[Segment]) -> None:
    llm = FakeLLM("Говорили, что Иван подготовит отчёт.")
    answer = ask(llm, meeting, "Что говорилось на 1:00?")
    # 1:00 попадает в окно 00:50-01:35; модель видит только его
    assert answer.sources == [Window(50, 95, "Иван подготовит отчёт к пятнице.")]
    assert answer.citations == answer.sources
    assert answer.text == "00:50–01:35: Говорили, что Иван подготовит отчёт."
    # модель только пересказывает окно; сам вопрос ей не показываем (его она повторяла)
    assert llm.calls == [
        (prompts.RETELL_SYSTEM, "Фрагмент:\nИван подготовит отчёт к пятнице.\nПересказ:")
    ]


def test_retell_drops_sentence_not_from_fragment(meeting: list[Segment]) -> None:
    llm = FakeLLM(
        "Во фрагменте говорится, что Иван подготовит отчёт к пятнице. "
        "Также компания открывает новый офис в Казани."  # этого во фрагменте нет
    )
    answer = ask(llm, meeting, "Что было на 1:00?")
    assert (
        answer.text == "00:50–01:35: Во фрагменте говорится, что Иван подготовит отчёт к пятнице."
    )


def test_retell_without_support_quotes_fragment(meeting: list[Segment]) -> None:
    answer = ask(FakeLLM("Обсуждали погоду в Сочи."), meeting, "Что было на 1:00?")
    assert answer.text == "00:50–01:35: «Иван подготовит отчёт к пятнице.»"


@pytest.mark.parametrize(
    ("retell", "expected"),
    [
        ("Ураган Катрина разрушил город.", "Ураган Катрина разрушил город."),
        ("Катрина. Марс колонизируют.", "Катрина."),
        ("Да.", "Да."),  # нет значимых слов — проверять нечего
    ],
)
def test_grounded(retell: str, expected: str) -> None:
    source = "В 2005 году ураган Катрина разрушил Новый Орлеан, город восстанавливали годами."
    assert grounded(retell, source) == expected


def test_deadline_is_not_a_moment_of_recording(meeting: list[Segment]) -> None:
    # «к 12:00» — срок; раньше код искал момент 12:00 в трёхминутной записи и отвечал «нет такого»
    answer = ask(FakeLLM("Иван подготовит отчёт к пятнице."), meeting, "Что сделать к 12:00?")
    assert answer.found
    assert answer.text == "Иван подготовит отчёт к пятнице."


def test_event_time_is_not_a_moment_of_recording(meeting: list[Segment]) -> None:
    # «на 11:30» здесь — новое время встречи; раньше это читалось как момент записи 11:30
    llm = FakeLLM("Встречу перенесли на 11:30.")
    answer = ask(llm, meeting, "Встречу перенесли с 10:00 на 11:30?")
    assert answer.found
    assert answer.text == "Встречу перенесли на 11:30."
    assert llm.calls[0][0] == prompts.QA_SYSTEM  # обычный вопрос, не пересказ момента


def test_time_outside_recording_does_not_call_llm(meeting: list[Segment]) -> None:
    llm = FakeLLM()
    answer = ask(llm, meeting, "Что было на 45:00?")
    assert answer.text == "В записи нет момента 45:00: она длится 03:00."
    assert not answer.found
    assert llm.calls == []


@pytest.mark.parametrize("reply", ["НЕТ ОТВЕТА", "Нет ответа.", "Ответ: НЕТ ОТВЕТА"])
def test_no_answer(meeting: list[Segment], embedder: FakeEmbedder, reply: str) -> None:
    answer = ask(FakeLLM(reply), meeting, "Что говорили про Марс?", embedder=embedder)
    assert not answer.found
    assert answer.text == "В записи нет ответа на этот вопрос."
    assert answer.citations == []  # нечего проигрывать


def test_no_answer_in_english(meeting: list[Segment]) -> None:
    answer = ask(FakeLLM("НЕТ ОТВЕТА"), meeting, "What about Mars?")
    assert answer.text == "The recording does not answer this question."


def test_nothing_found_does_not_call_llm(meeting: list[Segment]) -> None:
    llm = FakeLLM()
    answer = ask(llm, meeting, "Что говорили про самолёты?", max_chars=50)
    assert not answer.found
    assert llm.calls == []


def test_ask_long_recording_uses_semantic_search(
    meeting: list[Segment], embedder: FakeEmbedder
) -> None:
    # слова «погода» в записи нет, но эмбеддинги понимают, что дождь — это про погоду
    llm = FakeLLM("Обещают сильный дождь.")
    answer = ask(llm, meeting, "Что говорили про погоду?", max_chars=80, embedder=embedder)

    assert [w.start for w in answer.sources] == [20]
    assert "Завтра обещают сильный дождь" in llm.calls[0][1]
    assert "Иван" not in llm.calls[0][1]  # остальные окна в промпт не попали
    assert [c.start for c in answer.citations] == [20]


def test_empty_transcript() -> None:
    llm = FakeLLM()
    answer = ask(llm, [], "вопрос?")
    assert answer.text.startswith("Транскрипт пуст")
    assert summarize(llm, []) == []
    assert extract_tasks(llm, []) == []
    assert llm.calls == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Ответ: Ольга.", "Ольга."),
        ("answer: snow", "snow"),
        ("Вопрос: Что про ураган?\n\nОтвет: Были разногласия.", "Были разногласия."),  # эхо промпта
        ("Question: What?\nAnswer: Rain.", "Rain."),
        ("- пункт", "пункт"),
        ("2) пункт", "пункт"),
        ("На 07:50 говорили о ценах.", "На 07:50 говорили о ценах."),  # время в ответе остаётся
        ('"За церемонию. Были разногласия."', "За церемонию. Были разногласия."),
        ("«Ответ в кавычках»", "Ответ в кавычках"),
        (
            'Излагать свои взгляды на конкретные вопросы."',
            "Излагать свои взгляды на конкретные вопросы.",
        ),
        ('Спели песню "Хоп"', 'Спели песню "Хоп"'),  # парные кавычки — не трогаем
        ("Спели песню «Хоп».", "Спели песню «Хоп»."),  # кавычка только в конце — не трогаем
        # настоящее зацикливание Qwen-1.5B на пересказе: обрезаем до последнего предложения
        (
            "В Китае была особая династия. Учёные придерживались взглядов арктического "
            + "арктического " * 40
            + "арктическ",
            "В Китае была особая династия.",
        ),
        ("Взгляды учёных учёных, учёных учёных", "Взгляды…"),  # законченного предложения нет
        ("Это очень очень важно.", "Это очень очень важно."),  # повтор 2 раза — не цикл
    ],
)
def test_clean(text: str, expected: str) -> None:
    assert clean(text) == expected


def test_is_no_answer() -> None:
    assert is_no_answer("Нет ответа.")
    assert not is_no_answer("Нет, про Марс не говорили, говорили про дождь.")


def test_bullets_drop_model_timestamps() -> None:
    text = "Вот конспект:\n- [00:00-00:44] Переезд офиса.\n\n2. [05:15] Корпоратив перенесли.\n-"
    # «Вот конспект:» — вступление модели, а не пункт
    assert bullets(text) == ["Переезд офиса.", "Корпоратив перенесли."]
    # список без маркеров — каждая строка считается пунктом
    assert bullets("Переезд офиса.\nКорпоратив перенесли.") == [
        "Переезд офиса.",
        "Корпоратив перенесли.",
    ]


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        # время из разговора — часть смысла, его не трогаем
        ("- Совещание перенесли на 12:30.", "Совещание перенесли на 12:30."),
        ("- Перерыв с 13:00-14:00.", "Перерыв с 13:00-14:00."),
        # метки, которые модель ставит сама, убираем
        ("- [00:45] Переезд офиса.", "Переезд офиса."),
        ("- Переезд офиса [00:45-01:29].", "Переезд офиса."),
        ("- (1:02:03) Переезд офиса.", "Переезд офиса."),
        ("- 00:45 — Переезд офиса.", "Переезд офиса."),
        ("- 00:00-00:44: Переезд офиса.", "Переезд офиса."),
    ],
)
def test_bullets_keep_real_times(line: str, expected: str) -> None:
    assert bullets(line) == [expected]


def test_bullets_drop_repeated_and_cut_off_points() -> None:
    # настоящий ответ Qwen-3B на записи из несвязанных фраз FLEURS (сокращён)
    text = (
        "- Древний Китай и династии.\n"
        + "- Переносчик болезней свиньи и человек.\n" * 30
        + "- Переносчик болезней свиньи и"
    )
    assert bullets(text) == ["Древний Китай и династии.", "Переносчик болезней свиньи и человек."]
    # одинаковое начало, но разные пункты — оба остаются
    assert bullets("- Бюджет урезали.\n- Бюджет урезали до двухсот тысяч.") == [
        "Бюджет урезали.",
        "Бюджет урезали до двухсот тысяч.",
    ]


def test_summary_points_cite_matching_windows(
    meeting: list[Segment], embedder: FakeEmbedder
) -> None:
    # модель поставила неверные тайм-коды — код их убирает и находит окна сам
    llm = FakeLLM("- [00:00] Ожидается дождь.\n- [00:00] Иван готовит отчёт.")
    points = summarize(llm, meeting, embedder=embedder)
    assert [(p.text, p.source.start if p.source else None) for p in points] == [
        ("Ожидается дождь.", 20),
        ("Иван готовит отчёт.", 50),
    ]
    assert len(llm.calls) == 1
    assert llm.calls[0][0] == prompts.SUMMARY_SYSTEM


def test_summary_long_is_map_reduce(meeting: list[Segment]) -> None:
    llm = FakeLLM("- часть 1", "- часть 2", "- часть 3", "- часть 4", "- итог про отчёт")
    points = summarize(llm, meeting, max_chars=60, window_seconds=45)
    assert len(llm.calls) == 5  # 4 части (по окну в каждой) + объединение
    assert llm.calls[-1] == (
        prompts.SUMMARY_MERGE_SYSTEM,
        "- часть 1\n- часть 2\n- часть 3\n- часть 4",
    )
    assert [p.text for p in points] == ["итог про отчёт"]
    assert points[0].source is not None and points[0].source.start == 50


PART = "- первый длинный пункт части\n- второй длинный пункт части"


def test_summary_merge_stays_within_budget(meeting: list[Segment]) -> None:
    # пункты 4 частей вместе (8 × 28 символов) не влезают в 60: сжимаем пачками, потом итог
    squeezed = ["- сжато А", "- сжато Б", "- сжато В", "- сжато Г"]
    llm = FakeLLM(PART, PART, PART, PART, *squeezed, "- итог про отчёт")
    points = summarize(llm, meeting, max_chars=60, window_seconds=45)
    merges = [user for system, user in llm.calls if system == prompts.SUMMARY_MERGE_SYSTEM]
    assert all(len(user) <= 60 for user in merges)
    assert len(merges) == 5  # 4 пачки по 2 пункта + итоговое объединение
    assert merges[-1] == "\n".join(squeezed)
    assert [p.text for p in points] == ["итог про отчёт"]


def test_summary_merge_stops_if_model_does_not_shorten(meeting: list[Segment]) -> None:
    llm = FakeLLM(PART)  # на любой запрос — два длинных пункта
    points = summarize(llm, meeting, max_chars=60, window_seconds=45)
    assert len(llm.calls) == 4 + 3 * 4  # 4 части + не больше 3 кругов по 4 пачки
    assert points


@pytest.mark.parametrize(
    ("reply", "task"),
    [
        ("ЗАДАЧА: Иван — отчёт — к пятнице", "Иван — отчёт — к пятнице"),
        ("Ответ: ЗАДАЧА: Мария — звонок", "Мария — звонок"),
        ("НЕТ", None),
        ("ЗАДАЧА:", None),
        ("ЗАДАЧА: НЕТ", None),
        # маленькая модель иногда просто повторяет реплику — это не задача
        ("Иван подготовит отчёт к пятнице.", None),
    ],
)
def test_parse_task(reply: str, task: str | None) -> None:
    assert parse_task(reply) == task


def test_parse_tasks_one_per_line() -> None:
    reply = "ЗАДАЧА: Ольга — договор — до среды\nЗАДАЧА: Иван — отчёт — к пятнице\nЗАДАЧА: НЕТ"
    assert parse_tasks(reply) == ["Ольга — договор — до среды", "Иван — отчёт — к пятнице"]
    assert parse_tasks("НЕТ") == []


def test_tasks_are_extracted_per_window(meeting: list[Segment]) -> None:
    llm = RuleLLM(
        {
            "Фрагмент: Иван": "ЗАДАЧА: Иван — отчёт — к пятнице",
            "Фрагмент: Мария": "ЗАДАЧА: Мария — звонок",
            "Реплика: Иван": "ЗАДАЧА: Иван — отчёт — к пятнице",
            "Реплика: Мария": "ЗАДАЧА: Мария — звонок",
        }
    )
    tasks = extract_tasks(llm, meeting)
    assert [s for s, _ in llm.calls] == [prompts.TASK_SYSTEM] * 3 + [
        prompts.TASK_CHECK_SYSTEM,
        prompts.TASK_SYSTEM,
        prompts.TASK_CHECK_SYSTEM,
    ]  # по запросу на окно + проверка каждого кандидата
    assert llm.calls[2][1] == "Фрагмент: Иван подготовит отчёт к пятнице.\nОтвет:"
    assert llm.calls[3][1] == "Реплика: Иван подготовит отчёт к пятнице.\nОтвет:"
    assert [(t.text, t.source.start if t.source else None) for t in tasks] == [
        ("Иван — отчёт — к пятнице", 50),
        ("Мария — звонок", 95),
    ]


@pytest.fixture
def mixed_window() -> list[Segment]:
    """Одно окно, как в настоящей записи: новости вперемешку с двумя поручениями."""
    return [
        Segment(168, 175, "Открываемость писем двадцать два процента."),
        Segment(175, 183, "Ольга, до среды отправь договор юристам на проверку."),
        Segment(183, 194, "Иван, подготовь отчёт по продажам к пятнице."),
        Segment(194, 205, "Совещание по бюджету перенесли на 12:30 в четверг."),
    ]


def test_tasks_in_mixed_window_are_separate_and_checked(mixed_window: list[Segment]) -> None:
    # настоящая Qwen-3B на таком окне выдавала и поручения, и «задачи» из новостей
    window_reply = (
        "ЗАДАЧА: Ольга — отправить договор юристам — до среды\n"
        "ЗАДАЧА: Иван — подготовить отчёт по продажам — к пятнице\n"
        "ЗАДАЧА: Совещание по бюджету — перенести — на 12:30"
    )
    llm = RuleLLM(
        {
            "Фрагмент:": window_reply,
            "Реплика: Ольга": "ЗАДАЧА: Ольга — договор — до среды",
            "Реплика: Иван": "ЗАДАЧА: Иван — отчёт — к пятнице",
        }
    )
    tasks = extract_tasks(llm, mixed_window)
    # каждое поручение — отдельно, со своей фразой записи; перенос совещания — не поручение
    assert [(t.text, t.source) for t in tasks] == [
        (
            "Ольга — отправить договор юристам — до среды",
            Window(175, 183, "Ольга, до среды отправь договор юристам на проверку."),
        ),
        (
            "Иван — подготовить отчёт по продажам — к пятнице",
            Window(183, 194, "Иван, подготовь отчёт по продажам к пятнице."),
        ),
    ]
    checked = [u for s, u in llm.calls if s == prompts.TASK_CHECK_SYSTEM]
    assert checked[2] == "Реплика: Совещание по бюджету перенесли на 12:30 в четверг.\nОтвет:"


def test_facts_do_not_become_tasks(mixed_window: list[Segment]) -> None:
    # модель назвала задачей новость: проверка по фразе её отбрасывает
    llm = RuleLLM({"Фрагмент:": "ЗАДАЧА: Отдел — открываемость писем — двадцать два процента"})
    assert extract_tasks(llm, mixed_window) == []
    # кандидат без общих слов с записью даже не проверяется
    llm = RuleLLM({"Фрагмент:": "ЗАДАЧА: Пётр — купить билеты — завтра"})
    assert extract_tasks(llm, mixed_window) == []
    assert [s for s, _ in llm.calls] == [prompts.TASK_SYSTEM]


def test_no_tasks(meeting: list[Segment]) -> None:
    assert extract_tasks(FakeLLM("НЕТ"), meeting) == []


def test_format_points_for_terminal() -> None:
    from voice.cli import format_points

    points = [Point("отчёт", Window(50, 95, "...")), Point("без источника", None)]
    assert format_points(points) == "- [00:50] отчёт\n- без источника"
