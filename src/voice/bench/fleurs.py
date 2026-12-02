"""Воспроизводимая выборка из google/fleurs: аудио + эталонные расшифровки.

Без библиотеки datasets: скачиваем с Hugging Face два файла на язык —
test.tsv (расшифровки) и audio/test.tar.gz (wav 16 кГц), — и достаём из архива только нужные.
Версия датасета зафиксирована (FLEURS_REVISION), выборка — по seed: у всех одинаковые id.
"""

import logging
import random
import tarfile
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download

logger = logging.getLogger(__name__)

FLEURS_REPO = "google/fleurs"
FLEURS_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"  # коммит датасета на 2026-05-15
LANG_CODES = {"ru": "ru_ru", "en": "en_us"}
SAMPLE_RATE = 16000


@dataclass
class Utterance:
    file: str  # имя wav-файла в архиве FLEURS, он же id в выборке
    reference: str  # эталон: raw_transcription (с регистром, пунктуацией и цифрами)
    seconds: float
    path: Path | None = None  # где лежит wav после распаковки


def read_tsv(path: Path) -> list[Utterance]:
    """Колонки FLEURS: id, имя файла, raw transcription, transcription, символы, отсчёты, пол."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        cols = line.split("\t")
        if len(cols) < 6:
            continue
        rows.append(Utterance(file=cols[1], reference=cols[2], seconds=int(cols[5]) / SAMPLE_RATE))
    return rows


def sample(rows: list[Utterance], n: int | None, seed: int) -> list[Utterance]:
    """n случайных записей по seed (без повторов файлов), по порядку имён. None — все."""
    unique = sorted({r.file: r for r in rows}.values(), key=lambda r: r.file)
    if n is None or n >= len(unique):
        return unique
    picked = random.Random(seed).sample(unique, n)
    return sorted(picked, key=lambda r: r.file)


def extract(archive: Path, names: set[str], out_dir: Path) -> int:
    """Достать из tar.gz только файлы с именами из names.

    Архив скачан из интернета, поэтому не используем extractall: пишем каждый файл сами,
    под его коротким именем, в out_dir — пути вида ../../ из архива ничего не испортят.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    found = 0
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            name = Path(member.name).name
            if not member.isfile() or name not in names:
                continue
            data = tar.extractfile(member)
            if data is None:
                continue
            (out_dir / name).write_bytes(data.read())
            found += 1
    return found


def download(lang: str, split: str, filename: str) -> Path:
    code = LANG_CODES[lang]
    path = hf_hub_download(
        FLEURS_REPO,
        f"data/{code}/{filename}",
        repo_type="dataset",
        revision=FLEURS_REVISION,
    )
    return Path(path)


def load(
    lang: str,
    n: int | None = 100,
    seed: int = 0,
    split: str = "test",
    cache_dir: Path = Path("data/fleurs"),
) -> list[Utterance]:
    """Выборка FLEURS с распакованным аудио. Повторный вызов ничего не скачивает."""
    rows = sample(read_tsv(download(lang, split, f"{split}.tsv")), n, seed)
    return fetch(lang, rows, split, cache_dir)


def load_seconds(
    lang: str, seconds: float, split: str = "test", cache_dir: Path = Path("data/fleurs")
) -> list[Utterance]:
    """Первые по имени файла фразы, пока их суммарная длительность не наберёт seconds."""
    rows, total = [], 0.0
    for r in sample(read_tsv(download(lang, split, f"{split}.tsv")), None, 0):
        if total >= seconds:
            break
        rows.append(r)
        total += r.seconds
    return fetch(lang, rows, split, cache_dir)


def fetch(lang: str, rows: list[Utterance], split: str, cache_dir: Path) -> list[Utterance]:
    """Распаковать аудио для rows (если его ещё нет) и проставить пути."""
    out_dir = cache_dir / LANG_CODES[lang] / split
    missing = {r.file for r in rows if not (out_dir / r.file).exists()}
    if missing:
        archive = download(lang, split, f"audio/{split}.tar.gz")
        extract(archive, missing, out_dir)
    for r in rows:
        r.path = out_dir / r.file
    absent = [r.file for r in rows if not r.path or not r.path.exists()]
    if absent:
        raise FileNotFoundError(f"нет в архиве FLEURS: {absent[:5]}")
    logger.info("fleurs ready", extra={"lang": lang, "split": split, "utterances": len(rows)})
    return rows
