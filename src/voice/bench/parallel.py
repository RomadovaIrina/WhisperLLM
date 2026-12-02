"""Замер параллельной транскрипции: 1, 2, 4 процесса на одной и той же часовой записи.

Каждый режим прогоняется repeats раз, режимы чередуются (без нарезки, 1, 2, 4, без нарезки, 1, ...);
в таблицу идёт медиана времени и разброс. Один прогон ненадёжен: на ноутбуке с P- и E-ядрами
и фоновыми программами одна и та же транскрипция занимала от 33 до 68 с.

Запись собирается из фраз FLEURS (русский, test) с паузой 1 секунда между ними —
она воспроизводима, и для неё известен эталонный текст, поэтому заодно видно,
не портит ли нарезка на куски качество (WER).

Память: отдельный поток раз в 0.1 секунды суммирует RSS основного процесса и всех
процессов-исполнителей; в таблицу идёт пик этой суммы. RSS считает общие страницы
(библиотеки) в каждом процессе, поэтому это оценка сверху.
"""

import json
import logging
import statistics
import threading
import time
import wave
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from voice.audio.parallel import SAMPLE_RATE, transcribe_parallel
from voice.audio.transcribe import load_model, transcribe
from voice.bench import fleurs
from voice.bench.wer import corpus_wer, hardware
from voice.transcript.models import Segment

logger = logging.getLogger(__name__)

GAP_SECONDS = 1.0


def build_recording(seconds: float, out: Path) -> tuple[Path, str]:
    """Склеить фразы FLEURS в один wav длиной ~seconds. Возвращает путь и эталонный текст."""
    from faster_whisper import decode_audio

    rows = fleurs.load_seconds("ru", seconds)
    reference = " ".join(r.reference for r in rows)
    if out.exists():
        return out, reference
    gap = np.zeros(int(GAP_SECONDS * SAMPLE_RATE), dtype=np.float32)
    parts = []
    for r in rows:
        assert r.path is not None
        parts += [decode_audio(str(r.path), sampling_rate=SAMPLE_RATE), gap]
    audio = np.concatenate(parts)
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SAMPLE_RATE)
        f.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    logger.info(
        "recording built",
        extra={"file": str(out), "phrases": len(rows), "seconds": round(len(audio) / SAMPLE_RATE)},
    )
    return out, reference


class MemoryPeak:
    """Пик суммарной памяти (RSS) этого процесса и всех его дочерних процессов."""

    def __init__(self, interval: float = 0.1) -> None:
        import psutil

        self.process = psutil.Process()
        self.interval = interval
        self.peak_total = 0
        self.peak_processes = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        import psutil

        while not self._stop.is_set():
            total, count = 0, 0
            for p in [self.process, *self.process.children(recursive=True)]:
                try:
                    total += p.memory_info().rss
                    count += 1
                except psutil.Error:  # процесс успел завершиться
                    pass
            self.peak_total = max(self.peak_total, total)
            self.peak_processes = max(self.peak_processes, count)
            time.sleep(self.interval)

    def __enter__(self) -> "MemoryPeak":
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()


@dataclass
class Run:
    mode: str  # "sequential" — без нарезки, в основном процессе; "parallel" — через пул
    workers: int
    threads_per_worker: int
    elapsed_seconds: float
    audio_seconds: float
    peak_memory_mb: float
    processes: int
    segments: int
    wer: float
    times: list[float] = field(default_factory=list)  # время каждого повтора, с

    @property
    def rtf(self) -> float:
        return self.elapsed_seconds / self.audio_seconds


def measure(
    wav: Path,
    reference: str,
    model: str,
    workers: int | None,
    cpu_threads: int,
    audio_seconds: float,
) -> Run:
    started = time.perf_counter()
    with MemoryPeak() as memory:
        segments: list[Segment]
        if workers is None:
            segments = transcribe(load_model(model, cpu_threads), wav, language="ru")
        else:
            segments = transcribe_parallel(
                wav, model, workers, language="ru", cpu_threads=cpu_threads
            )
    elapsed = time.perf_counter() - started
    run = Run(
        mode="sequential" if workers is None else "parallel",
        workers=workers or 1,
        threads_per_worker=cpu_threads,
        elapsed_seconds=elapsed,
        audio_seconds=audio_seconds,
        peak_memory_mb=memory.peak_total / 2**20,
        processes=memory.peak_processes,
        segments=len(segments),
        wer=corpus_wer([reference], [" ".join(s.text for s in segments)]),
    )
    logger.info("parallel run measured", extra=asdict(run) | {"rtf": round(run.rtf, 4)})
    return run


def combine(repeats: list[Run]) -> Run:
    """Повторы одного режима -> одна строка таблицы: медиана времени, пик памяти по всем."""
    times = [r.elapsed_seconds for r in repeats]
    return replace(
        repeats[0],
        elapsed_seconds=statistics.median(times),
        peak_memory_mb=max(r.peak_memory_mb for r in repeats),
        times=times,
    )


def run(
    model: str,
    workers: list[int],
    minutes: float,
    cpu_threads: int,
    sequential: bool,
    out_dir: Path,
    data_dir: Path = Path("data"),
    repeats: int = 3,
) -> list[Run]:
    wav, reference = build_recording(minutes * 60, data_dir / f"fleurs_ru_{minutes:g}min.wav")
    with wave.open(str(wav)) as f:
        audio_seconds = f.getnframes() / f.getframerate()
        warmup = data_dir / "warmup.wav"
        with wave.open(str(warmup), "wb") as w:
            w.setparams(f.getparams())
            w.writeframes(f.readframes(30 * SAMPLE_RATE))
    # Прогрев в отдельном процессе: первая загрузка модели после скачивания бывает в разы дольше
    # (холодный дисковый кэш, проверка файла антивирусом) — без прогрева это попало бы в замер
    # того режима, что идёт первым. Модель в основном процессе не остаётся и память не искажает.
    transcribe_parallel(warmup, model, 1, language="ru", cpu_threads=cpu_threads)
    modes: list[int | None] = ([None] if sequential else []) + list(workers)
    measured: dict[int | None, list[Run]] = {m: [] for m in modes}
    for _ in range(repeats):  # режимы по очереди, чтобы нагрев и фон влияли на всех одинаково
        for m in modes:
            measured[m].append(measure(wav, reference, model, m, cpu_threads, audio_seconds))
    runs = [combine(measured[m]) for m in modes]

    meta = {
        "recording": f"{wav.name}: фразы {fleurs.FLEURS_REPO}@{fleurs.FLEURS_REVISION} "
        f"(ru_ru, test, по порядку имён файлов) + {GAP_SECONDS:g} с паузы между ними",
        "audio_seconds": round(audio_seconds, 1),
        "model": model,
        "whisper": "faster-whisper, CPU, int8, beam 5, язык ru",
        "chunks": "VAD Silero, паузы от 0.5 с, куски до 120 с",
        "repeats": repeats,
        "hardware": hardware(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "parallel.json").write_text(
        json.dumps(
            {"meta": meta, "runs": [asdict(r) | {"rtf": r.rtf} for r in runs]},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    (out_dir / "parallel.md").write_text(table(runs, meta), encoding="utf-8")
    return runs


def table(runs: list[Run], meta: dict[str, object]) -> str:
    hw = meta["hardware"]
    assert isinstance(hw, dict)
    base = next((r for r in runs if r.mode == "parallel" and r.workers == 1), runs[0])
    lines = [
        "# Параллельная транскрипция: 1, 2, 4 процесса",
        "",
        f"Запись: {meta['recording']}, {float(str(meta['audio_seconds'])) / 60:.1f} мин.",
        f"Модель: whisper {meta['model']} ({meta['whisper']}). Нарезка: {meta['chunks']}.",
        f"Железо: {hw['cpu']}, {hw['physical_cores']} ядер / {hw['logical_cores']} потоков, "
        f"{hw['ram_gb']} ГБ RAM; {hw['os']}.",
        "",
        "| Режим | Процессов | Потоков на процесс | Время, с | Разброс, с | RTF | Ускорение | "
        "Пик памяти, МБ | WER |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        mode = "без нарезки" if r.mode == "sequential" else "пул процессов"
        spread = f"{min(r.times):.0f}–{max(r.times):.0f}" if len(r.times) > 1 else "—"
        lines.append(
            f"| {mode} | {r.workers} | {r.threads_per_worker} | {r.elapsed_seconds:.0f} | "
            f"{spread} | {r.rtf:.3f} | {base.elapsed_seconds / r.elapsed_seconds:.2f}× | "
            f"{r.peak_memory_mb:.0f} | {r.wer:.1%} |"
        )
    lines += [
        "",
        f"Время — медиана {meta.get('repeats', 1)} повторов (режимы чередуются), "
        "от начала до конца, включая декодирование, VAD и загрузку моделей в процессах.",
        "Пик памяти — сумма RSS основного процесса и всех исполнителей (оценка сверху).",
        "Ускорение — относительно пула из 1 процесса.",
        "",
    ]
    return "\n".join(lines)
