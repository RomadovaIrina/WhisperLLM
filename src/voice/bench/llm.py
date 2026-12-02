"""Сравнение LLM на одной и той же «планёрке»: вопросы, пересказ момента, задачи, конспект.

Планёрка — 18 тем по 45 секунд (~13 минут). Для каждой темы заранее известно, где она,
поэтому качество считается автоматически:
- вопросы: в ответе есть нужное слово и ссылка ведёт на правильное окно
  (для вопроса, ответа на который в записи нет, — модель честно ответила «нет ответа»);
- пересказ «что было на мм:сс» для каждого окна: сколько ответов зациклились
  и сколько предложений отрезала проверка опоры на фрагмент (см. qa.grounded);
- задачи: в записи ровно одно поручение (Ольга — договор); считаем лишние;
- конспект: сколько пунктов и сколько из них подтверждаются своим окном.
Температура 0 — чтобы прогоны были воспроизводимы.
"""

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from voice.bench.wer import hardware
from voice.config import Settings
from voice.llm import prompts
from voice.llm.client import llm_from_settings
from voice.llm.embeddings import E5Embedder, Embedder
from voice.llm.qa import LOOP_RE, ChatModel, ask, clean, extract_tasks, grounded, summarize
from voice.llm.retrieval import stems
from voice.llm.windows import group_windows
from voice.transcript.export import clock
from voice.transcript.models import Segment

logger = logging.getLogger(__name__)

# лимит промпта для вопросов по смыслу: запись не влезает целиком, окна ищет e5
SEARCH_LIMIT = 2000

TOPICS = [
    "Добрый день, коллеги, начинаем еженедельную планёрку отдела маркетинга. Сегодня у нас "
    "много вопросов, постараемся уложиться в полчаса.",
    "Сначала про переезд офиса. Новое здание на Садовой готово, мебель привезут в понедельник, "
    "переезжать будем по этажам, начиная с бухгалтерии.",
    "По найму: мы закрыли вакансию дизайнера, новый сотрудник выходит через две недели. "
    "Вакансия аналитика пока открыта, кандидатов мало.",
    "Сайт компании обновили, скорость загрузки выросла почти вдвое. Осталось поправить мобильную "
    "версию каталога, там съезжают карточки товаров.",
    "Отзывы клиентов за месяц в целом хорошие, но жалуются на долгую доставку в регионы. "
    "Логисты обещали разобраться и предложить другого перевозчика.",
    "Социальные сети: охват вырос на пятнадцать процентов, лучше всего заходят короткие видео "
    "про то, как устроено производство.",
    "Теперь про выездной корпоратив. Синоптики обещают в субботу ливень и шквалистый ветер, "
    "так что поездку на озеро переносим на следующие выходные.",
    "Выставка в Казани: стенд заказан, макет баннера согласован, раздаточные материалы печатает "
    "типография, тираж пятьсот экземпляров.",
    "Партнёрская программа запущена, подключились уже двенадцать магазинов. Хотим к концу "
    "квартала дойти до тридцати.",
    "Конкуренты снизили цены на базовую линейку примерно на десять процентов. Мы пока цены "
    "не трогаем, сначала посмотрим на продажи за месяц.",
    "Рекламный бюджет на следующий квартал урезали до двухсот тысяч рублей, поэтому "
    "контекстную рекламу оставляем, а наружную отключаем.",
    "Новый логотип: дизайнеры прислали три варианта, голосование в общем чате до конца недели.",
    "По рассылке: открываемость писем двадцать два процента, кликабельность низкая. Попробуем "
    "персональные подборки товаров вместо общих новостей.",
    "Ольга, пожалуйста, до среды отправь договор с типографией юристам на проверку. "
    "Без их визы оплату не проведут.",
    "Аналитика: перешли на новую систему отчётов, старые дашборды отключим в конце месяца. "
    "Если чего-то не хватает, пишите в поддержку.",
    "Обучение: в следующем месяце будет внутренний курс по работе с нейросетями для текстов, "
    "записаться можно у отдела кадров.",
    "Программа лояльности: бонусы теперь сгорают через год, клиентов предупредим письмом "
    "и пуш-уведомлением заранее.",
    "Вопросы есть? Если нет, заканчиваем. Спасибо всем, следующая планёрка в то же время "
    "через неделю.",
]

TASK_WORDS = "Ольга"  # единственное поручение в записи


def long_meeting() -> list[Segment]:
    return [Segment(i * 45.0, i * 45.0 + 44.0, text) for i, text in enumerate(TOPICS)]


def window_with(segments: list[Segment], words: str) -> float:
    """Начало окна, в котором сказано words: туда и должна указывать ссылка."""
    return next(s.start for s in segments if words in s.text)


@dataclass
class Case:
    question: str
    words: list[str]  # хотя бы одно должно быть в ответе; [] — ответа в записи нет
    cited: str = ""  # слова из окна, на которое должна вести ссылка


CASES = [
    Case("Что говорили про погоду?", ["ливень", "ливн", "дожд", "ветер"], "ливень"),
    Case("What did they say about the weather?", ["rain", "storm", "wind", "ливн"], "ливень"),
    Case("Кто должен отправить договор юристам?", ["ольг"], "Ольга"),
    Case("Почему перенесли корпоратив?", ["ливн", "дожд", "ветер", "погод"], "ливень"),
    Case("Сколько магазинов подключилось к партнёрской программе?", ["двенадцат", "12"], "магазин"),
    Case("Насколько конкуренты снизили цены?", ["десят", "10"], "Конкуренты"),
    Case("Что говорилось на 07:50?", ["бюджет", "двухсот", "200"], "бюджет"),
    Case("Что говорили про запуск ракеты на Марс?", []),
]


@dataclass
class QAResult:
    question: str
    answer: str
    correct: bool
    seconds: float


@dataclass
class ModelResult:
    model: str
    qa: list[QAResult] = field(default_factory=list)
    retell_loops: int = 0  # ответов, где модель зациклилась
    retell_cut: int = 0  # ответов, где проверка опоры на фрагмент что-то отрезала
    retell_windows: int = 0
    retell_seconds: float = 0.0
    tasks: list[str] = field(default_factory=list)
    task_found: bool = False  # нашлось ли настоящее поручение (Ольга)
    task_extra: int = 0  # лишних «задач» на планёрке
    tasks_seconds: float = 0.0
    summary: list[str] = field(default_factory=list)
    summary_supported: int = 0  # пунктов, у которых есть общие слова со своим окном
    summary_seconds: float = 0.0

    @property
    def qa_correct(self) -> int:
        return sum(r.correct for r in self.qa)

    @property
    def qa_seconds(self) -> float:
        return sum(r.seconds for r in self.qa) / max(len(self.qa), 1)


def check_qa(llm: ChatModel, embedder: Embedder | None, case: Case) -> QAResult:
    segments = long_meeting()
    started = time.perf_counter()
    answer = ask(llm, segments, case.question, max_chars=SEARCH_LIMIT, embedder=embedder)
    seconds = time.perf_counter() - started
    if not case.words:
        correct = not answer.found
    else:
        text = answer.text.lower()
        right_window = [c.start for c in answer.citations] == [window_with(segments, case.cited)]
        correct = answer.found and right_window and any(w in text for w in case.words)
    return QAResult(case.question, answer.text, correct, seconds)


def measure(llm: ChatModel, model: str, embedder: Embedder | None) -> ModelResult:
    result = ModelResult(model)
    segments = long_meeting()
    for case in CASES:
        result.qa.append(check_qa(llm, embedder, case))

    started = time.perf_counter()
    for w in group_windows(segments):
        raw = llm.chat(prompts.RETELL_SYSTEM, prompts.RETELL_USER.format(transcript=w.text))
        result.retell_windows += 1
        result.retell_loops += LOOP_RE.search(raw) is not None
        text = clean(raw)
        result.retell_cut += grounded(text, w.text) != text
    result.retell_seconds = (time.perf_counter() - started) / max(result.retell_windows, 1)

    started = time.perf_counter()
    tasks = extract_tasks(llm, segments)
    result.tasks_seconds = time.perf_counter() - started
    real = window_with(segments, TASK_WORDS)
    result.tasks = [f"[{clock(t.source.start)}] {t.text}" for t in tasks if t.source]
    result.task_found = any(t.source and t.source.start == real for t in tasks)
    result.task_extra = sum(1 for t in tasks if t.source and t.source.start != real)

    started = time.perf_counter()
    points = summarize(llm, segments, embedder=embedder)
    result.summary_seconds = time.perf_counter() - started
    result.summary = [f"[{clock(p.source.start)}] {p.text}" if p.source else p.text for p in points]
    result.summary_supported = sum(
        1 for p in points if p.source and stems(p.text) & stems(p.source.text)
    )
    logger.info("llm measured", extra={"model": model, "qa_correct": result.qa_correct})
    return result


def run(models: list[str], base_url: str, out_dir: Path) -> list[ModelResult]:
    embedder = E5Embedder()
    results = []
    for model in models:
        settings = Settings(llm_base_url=base_url, llm_model=model, llm_temperature=0.0)
        results.append(measure(llm_from_settings(settings), model, embedder))
    meta = {"base_url": base_url, "temperature": 0.0, "hardware": hardware()}
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [asdict(r) for r in results]
    (out_dir / "llm.json").write_text(
        json.dumps({"meta": meta, "runs": rows}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (out_dir / "llm.md").write_text(table(results, meta), encoding="utf-8")
    return results


def table(results: list[ModelResult], meta: dict[str, object]) -> str:
    hw = meta["hardware"]
    assert isinstance(hw, dict)
    lines = [
        "# Сравнение LLM на планёрке (18 тем, ~13 минут)",
        "",
        f"Железо: {hw['cpu']}, {hw['ram_gb']} ГБ RAM, только CPU; сервер {meta['base_url']}, "
        "температура 0.",
        "",
        "| Модель | Вопросы верно | с/вопрос | Пересказ: циклы | Пересказ: отрезано | "
        "с/пересказ | Задачи: найдена / лишних | с на задачи | Конспект: пунктов "
        "(подтверждено) | с на конспект |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r.model} | {r.qa_correct}/{len(r.qa)} | {r.qa_seconds:.0f} | "
            f"{r.retell_loops}/{r.retell_windows} | {r.retell_cut}/{r.retell_windows} | "
            f"{r.retell_seconds:.0f} | {'да' if r.task_found else 'нет'} / {r.task_extra} | "
            f"{r.tasks_seconds:.0f} | {len(r.summary)} ({r.summary_supported}) | "
            f"{r.summary_seconds:.0f} |"
        )
    lines += [
        "",
        "Вопрос засчитан, если в ответе есть нужное слово и ссылка ведёт на окно с ответом;",
        "для вопроса про Марс (в записи его нет) — если модель ответила, что ответа нет.",
        "Поручение в записи одно (Ольга — договор юристам); «лишних» — остальные найденные задачи.",
        "",
    ]
    for r in results:
        lines += [f"## {r.model}", "", "| Вопрос | Ответ | Верно |", "|---|---|:-:|"]
        lines += [
            f"| {q.question} | {q.answer.replace('|', '/')} | {'✓' if q.correct else '✗'} |"
            for q in r.qa
        ]
        lines += ["", "Задачи:", *[f"- {t}" for t in r.tasks], "", "Конспект:"]
        lines += [f"- {p}" for p in r.summary] + [""]
    return "\n".join(lines)
