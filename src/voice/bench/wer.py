"""WER и скорость моделей whisper на выборке FLEURS: таблица «точность против скорости».

WER (word error rate) = (замены + удаления + вставки) / число слов в эталоне.
Считаем по всей выборке сразу (corpus WER через jiwer), а не как среднее по фразам.
RTF (real-time factor) = время распознавания / длительность аудио: 0.1 — в 10 раз быстрее речи.

Нормализация текста (одинаковая для эталона и распознанного):
нижний регистр, «ё» -> «е», всё, кроме букв, цифр и апострофа, заменяется пробелом,
лишние пробелы убираются. Числа не переводятся в слова: «2015» и «две тысячи пятнадцатый»
засчитываются как ошибка — это немного завышает WER на фразах с числами.
"""

import json
import logging
import platform
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from voice.audio.transcribe import load_model, transcribe
from voice.bench import fleurs

logger = logging.getLogger(__name__)


def normalize(text: str) -> str:
    text = text.lower().replace("ё", "е")
    text = re.sub(r"[^\w']|_", " ", text)
    return " ".join(text.split())


def corpus_wer(references: list[str], hypotheses: list[str]) -> float:
    import jiwer  # только для замеров: в основном приложении не нужен

    refs = [normalize(t) for t in references]
    hyps = [normalize(t) for t in hypotheses]
    return float(jiwer.wer(refs, hyps))


@dataclass
class Result:
    model: str
    lang: str
    utterances: int
    audio_seconds: float
    transcribe_seconds: float
    load_seconds: float
    wer: float

    @property
    def rtf(self) -> float:
        return self.transcribe_seconds / self.audio_seconds


def cpu_name() -> str:
    """Название процессора: «Intel(R) Core(TM) Ultra 7 155H», а не «Intel64 Family 6 ...»."""
    if sys.platform == "win32":
        import winreg

        key = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        )
        return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def hardware() -> dict[str, object]:
    import psutil

    return {
        "cpu": cpu_name(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "os": platform.platform(),
        "python": platform.python_version(),
    }


def run(
    models: list[str], langs: list[str], n: int, seed: int, cpu_threads: int, out_dir: Path
) -> list[Result]:
    samples = {lang: fleurs.load(lang, n, seed) for lang in langs}
    results: list[Result] = []
    details: list[dict[str, object]] = []
    for name in models:
        started = time.perf_counter()
        model = load_model(name, cpu_threads)
        load_seconds = time.perf_counter() - started
        # прогрев: первый вызов дольше (инициализация), в замер его не включаем
        first = samples[langs[0]][0]
        assert first.path is not None
        transcribe(model, first.path, language=langs[0])

        for lang in langs:
            hyps, spent = [], 0.0
            for u in samples[lang]:
                assert u.path is not None
                t = time.perf_counter()
                segments = transcribe(model, u.path, language=lang)
                spent += time.perf_counter() - t
                hyp = " ".join(s.text for s in segments)
                hyps.append(hyp)
                details.append(
                    {
                        "model": name,
                        "lang": lang,
                        "file": u.file,
                        "reference": u.reference,
                        "hypothesis": hyp,
                    }
                )
            refs = [u.reference for u in samples[lang]]
            result = Result(
                model=name,
                lang=lang,
                utterances=len(refs),
                audio_seconds=sum(u.seconds for u in samples[lang]),
                transcribe_seconds=spent,
                load_seconds=load_seconds,
                wer=corpus_wer(refs, hyps),
            )
            logger.info("wer measured", extra={**asdict(result), "rtf": round(result.rtf, 3)})
            results.append(result)

    meta = {
        "dataset": f"{fleurs.FLEURS_REPO}@{fleurs.FLEURS_REVISION}",
        "split": "test",
        "seed": seed,
        "utterances_per_language": n,
        "sample_ids": {lang: [u.file for u in s] for lang, s in samples.items()},
        "whisper": {
            "device": "cpu",
            "compute_type": "int8",
            "cpu_threads": cpu_threads,
            "beam_size": 5,
            "vad_filter": True,
            "language": "задан явно",
        },
        "normalization": "lower, ё->е, keep letters/digits/apostrophe, collapse spaces",
        "hardware": hardware(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "wer.json").write_text(
        json.dumps(
            {
                "meta": meta,
                "results": [asdict(r) | {"rtf": r.rtf} for r in results],
                "utterances": details,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    (out_dir / "wer.md").write_text(table(results, meta), encoding="utf-8")
    return results


def table(results: list[Result], meta: dict[str, object]) -> str:
    hw = meta["hardware"]
    assert isinstance(hw, dict)
    lines = [
        "# WER и скорость whisper на FLEURS",
        "",
        f"Данные: `{meta['dataset']}`, split `{meta['split']}`, "
        f"{meta['utterances_per_language']} фраз на язык, seed {meta['seed']} "
        "(id фраз — в `wer.json`).",
        f"Железо: {hw['cpu']}, {hw['physical_cores']} ядер / {hw['logical_cores']} потоков, "
        f"{hw['ram_gb']} ГБ RAM; {hw['os']}.",
        f"Whisper: faster-whisper, CPU, int8, {meta['whisper']['cpu_threads']} потоков, "  # type: ignore[index]
        "beam 5, VAD, язык задан явно.",
        f"Нормализация: {meta['normalization']}.",
        "",
        "| Модель | Язык | Фраз | Аудио, с | Распознавание, с | RTF | WER |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r.model} | {r.lang} | {r.utterances} | {r.audio_seconds:.0f} | "
            f"{r.transcribe_seconds:.1f} | {r.rtf:.3f} | {r.wer:.1%} |"
        )
    lines += ["", "RTF — время распознавания / длительность аудио (меньше — быстрее).", ""]
    return "\n".join(lines)
