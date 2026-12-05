"""Интерфейс командной строки.

voice transcribe file.mp3 --format srt -o file.srt [--workers 4]
voice search "погода"
voice ask 1 "Что говорилось на 12:30?"
voice summary 1
voice tasks 1
voice benchmark wer       (WER tiny/base/small на FLEURS)
voice benchmark parallel  (1, 2, 4 процесса на часовой записи)
voice benchmark llm       (qwen2.5:1.5b и 3b: вопросы, пересказ, задачи, конспект)
voice serve               (веб-интерфейс http://127.0.0.1:8000/ui, API — /docs)
"""

import argparse
import io
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from voice import __version__
from voice.audio.convert import AudioConversionError
from voice.config import Settings, get_settings
from voice.llm.client import LLMError, llm_from_settings
from voice.llm.qa import Point, ask, extract_tasks, summarize
from voice.log import setup_logging
from voice.pipeline import get_embedder, pending_wav, save_transcript, transcribe_file
from voice.transcript import db
from voice.transcript.export import FORMATS, clock, export

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="voice", description="Голосовой ассистент: Whisper + LLM")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("transcribe", help="транскрибировать аудиофайл и сохранить в базу")
    p.add_argument("file", type=Path, help="путь к аудиофайлу (mp3, wav, ogg, ...)")
    p.add_argument("--format", choices=FORMATS, default="txt", help="формат вывода")
    p.add_argument("--model", default=None, help="модель whisper: tiny / base / small")
    p.add_argument("--language", default=None, help="язык записи (ru, en); по умолчанию — авто")
    p.add_argument("-o", "--output", type=Path, default=None, help="файл для результата")
    p.add_argument(
        "--workers",
        type=int,
        default=None,
        help="процессов для параллельной транскрипции (по умолчанию — из настроек, 1 — без пула)",
    )

    s = commands.add_parser("search", help="полнотекстовый поиск по сохранённым транскриптам")
    s.add_argument("query", help="слова для поиска")
    s.add_argument("--id", type=int, default=None, help="искать только в этом транскрипте")

    a = commands.add_parser("ask", help="задать вопрос по транскрипту (нужен LLM-сервер)")
    a.add_argument("id", type=int, help="id транскрипта (его пишет команда transcribe)")
    a.add_argument("question", help='например: "Что говорилось на 12:30?"')

    for name, help_text in [("summary", "конспект записи"), ("tasks", "список задач из записи")]:
        c = commands.add_parser(name, help=f"{help_text} (нужен LLM-сервер)")
        c.add_argument("id", type=int, help="id транскрипта")

    srv = commands.add_parser("serve", help="веб-интерфейс (/ui) и HTTP API (/docs)")
    srv.add_argument("--host", default=None, help="по умолчанию — VOICE_API_HOST (127.0.0.1)")
    srv.add_argument("--port", type=int, default=None, help="по умолчанию — VOICE_API_PORT (8000)")

    b = commands.add_parser("benchmark", help="замеры качества и скорости (нужен uv sync --dev)")
    bench = b.add_subparsers(dest="bench", required=True)
    w = bench.add_parser("wer", help="WER и RTF моделей whisper на выборке FLEURS")
    w.add_argument("--models", nargs="+", default=["tiny", "base", "small"])
    w.add_argument("--langs", nargs="+", default=["ru", "en"], choices=["ru", "en"])
    w.add_argument("-n", type=int, default=100, help="фраз на язык")
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--threads", type=int, default=4, help="потоков CTranslate2")
    w.add_argument("--out", type=Path, default=Path("benchmarks"))
    par = bench.add_parser("parallel", help="1, 2, 4 процесса на одной длинной записи")
    par.add_argument("--model", default="base")
    par.add_argument("--workers", nargs="+", type=int, default=[1, 2, 4])
    par.add_argument("--minutes", type=float, default=60)
    par.add_argument("--threads", type=int, default=4, help="потоков CTranslate2 на процесс")
    par.add_argument("--no-sequential", action="store_true", help="без прогона без нарезки")
    par.add_argument("--repeats", type=int, default=3, help="повторов каждого режима (медиана)")
    par.add_argument("--out", type=Path, default=Path("benchmarks"))
    lm = bench.add_parser("llm", help="LLM на планёрке: вопросы, пересказ, задачи, конспект")
    lm.add_argument("--models", nargs="+", default=["qwen2.5:1.5b", "qwen2.5:3b"])
    lm.add_argument("--base-url", default=None, help="по умолчанию — VOICE_LLM_BASE_URL")
    lm.add_argument("--out", type=Path, default=Path("benchmarks"))
    return parser


def run_transcribe(args: argparse.Namespace, settings: Settings) -> int:
    file: Path = args.file
    if not file.exists():
        logger.error("file not found", extra={"file": str(file)})
        return 1

    wav = pending_wav(settings)
    try:
        segments = transcribe_file(
            file,
            settings,
            model=args.model,
            language=args.language,
            workers=args.workers,
            keep_wav=wav,
        )
    except AudioConversionError as e:
        logger.error("audio conversion failed", extra={"file": str(file), "error": str(e)})
        return 1

    transcript_id = save_transcript(settings, file.name, segments, wav)
    logger.info("saved transcript", extra={"transcript_id": transcript_id})

    text = export(segments, args.format, title=file.name)
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


def run_search(args: argparse.Namespace, settings: Settings) -> int:
    conn = db.connect(settings.db_path)
    results = db.search(conn, args.query, transcript_id=args.id)
    conn.close()
    for transcript_id, seg in results:
        sys.stdout.write(f"#{transcript_id} [{clock(seg.start)}] {seg.text}\n")
    return 0 if results else 1


def format_points(points: list[Point]) -> str:
    """Пункты конспекта или задачи для терминала: «- [12:30] текст»."""
    return "\n".join(
        f"- [{clock(p.source.start)}] {p.text}" if p.source else f"- {p.text}" for p in points
    )


def run_llm_command(args: argparse.Namespace, settings: Settings) -> int:
    """Команды ask / summary / tasks: достать транскрипт из базы и спросить LLM."""
    conn = db.connect(settings.db_path)
    segments = db.get_segments(conn, args.id)
    conn.close()
    if not segments:
        logger.error("transcript not found or empty", extra={"transcript_id": args.id})
        return 1

    llm = llm_from_settings(settings)
    s = settings
    try:
        # модель эмбеддингов скачается и загрузится при первом обращении к ней
        embedder = get_embedder(settings.embedding_model)
        if args.command == "ask":
            answer = ask(
                llm,
                segments,
                args.question,
                max_chars=s.llm_max_context_chars,
                window_seconds=s.window_seconds,
                embedder=embedder,
                top_k=s.search_top_k,
            )
            # под ответом — фрагменты записи, на которых он основан (их и надо слушать)
            text = answer.text + "".join(
                f"\n  [{clock(c.start)}-{clock(c.end)}] {c.text}" for c in answer.citations
            )
        elif args.command == "summary":
            points = summarize(
                llm,
                segments,
                max_chars=s.llm_max_context_chars,
                window_seconds=s.window_seconds,
                embedder=embedder,
            )
            text = format_points(points) or "Не удалось составить конспект."
        else:
            tasks = extract_tasks(llm, segments, window_seconds=s.window_seconds, embedder=embedder)
            text = format_points(tasks) or "Задач и поручений в записи не найдено."
    except LLMError:
        return 1  # подробности уже записаны в лог клиентом LLM
    sys.stdout.write(text + "\n")
    return 0


def run_benchmark(args: argparse.Namespace, settings: Settings) -> int:
    # импорт здесь: модулям замеров нужны jiwer и psutil из dev-зависимостей
    if args.bench == "wer":
        from voice.bench import wer

        wer.run(args.models, args.langs, args.n, args.seed, args.threads, args.out)
        sys.stdout.write((args.out / "wer.md").read_text(encoding="utf-8"))
    elif args.bench == "llm":
        from voice.bench import llm

        llm.run(args.models, args.base_url or settings.llm_base_url, args.out)
        sys.stdout.write((args.out / "llm.md").read_text(encoding="utf-8"))
    else:
        from voice.bench import parallel

        parallel.run(
            args.model,
            args.workers,
            args.minutes,
            args.threads,
            not args.no_sequential,
            args.out,
            repeats=args.repeats,
        )
        sys.stdout.write((args.out / "parallel.md").read_text(encoding="utf-8"))
    return 0


def run_serve(args: argparse.Namespace, settings: Settings) -> int:
    import uvicorn

    from voice.api.app import create_app

    host, port = args.host or settings.api_host, args.port or settings.api_port
    # log_config=None: uvicorn пишет через наш JSON-логгер, а не через свой формат
    uvicorn.run(create_app(settings, ui=True), host=host, port=port, log_config=None)
    return 0


def use_utf8_stdout() -> None:
    """Вывод в файл (voice ... > out.txt) на Windows идёт в кодировке cp1251, и символы вроде
    «×» или иероглифов в транскрипте роняли команду с UnicodeEncodeError. Пишем всегда UTF-8."""
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    use_utf8_stdout()
    settings = get_settings()
    setup_logging(settings.log_level)
    args = build_parser().parse_args(argv)

    if args.command == "transcribe":
        return run_transcribe(args, settings)
    if args.command == "search":
        return run_search(args, settings)
    if args.command in ("ask", "summary", "tasks"):
        return run_llm_command(args, settings)
    if args.command == "benchmark":
        return run_benchmark(args, settings)
    if args.command == "serve":
        return run_serve(args, settings)
    return 1  # сюда не попадём: argparse сам ругается на неизвестную команду


if __name__ == "__main__":
    sys.exit(main())
