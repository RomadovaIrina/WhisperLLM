"""Выборка из копии Common Voice 17.0 на Hugging Face."""

import csv
import logging
from pathlib import Path

from faster_whisper import decode_audio
from huggingface_hub import hf_hub_download

from voice.bench.fleurs import SAMPLE_RATE, Utterance, extract, sample

logger = logging.getLogger(__name__)

CV_REPO = "fsicoli/common_voice_17_0"
CV_REVISION = "8262c16bf297c87a9cd88c51997c4758ed7a8ba2"  # коммит датасета на 2026-12-05


def read_tsv(path: Path) -> list[Utterance]:
    """Длительности в tsv нет, она считается после распаковки"""
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        return [
            Utterance(file=row["path"], reference=row["sentence"], seconds=0.0)
            for row in reader
            if row.get("path") and row.get("sentence")
        ]


def download(filename: str) -> Path:
    return Path(hf_hub_download(CV_REPO, filename, repo_type="dataset", revision=CV_REVISION))


def load(
    lang: str, n: int | None = 100, seed: int = 0, cache_dir: Path = Path("data/commonvoice")
) -> list[Utterance]:
    rows = sample(read_tsv(download(f"transcript/{lang}/test.tsv")), n, seed)
    out_dir = cache_dir / lang / "test"
    missing = {r.file for r in rows if not (out_dir / r.file).exists()}
    if missing:
        extract(download(f"audio/{lang}/test/{lang}_test_0.tar"), missing, out_dir)
    for r in rows:
        r.path = out_dir / r.file
        if not r.path.exists():
            raise FileNotFoundError(f"нет в архиве Common Voice: {r.file}")
        r.seconds = len(decode_audio(str(r.path), sampling_rate=SAMPLE_RATE)) / SAMPLE_RATE
    logger.info("commonvoice ready", extra={"lang": lang, "utterances": len(rows)})
    return rows
