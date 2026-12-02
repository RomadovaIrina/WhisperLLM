import io
import tarfile
import time
from pathlib import Path

import pytest

from voice.bench import fleurs
from voice.bench.parallel import MemoryPeak, Run
from voice.bench.parallel import table as parallel_table
from voice.bench.wer import Result, corpus_wer, normalize
from voice.bench.wer import table as wer_table


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Привет, Ёлка!", "привет елка"),
        ("Don't  stop — 2015.", "don't stop 2015"),
        ("a_b\tc", "a b c"),
    ],
)
def test_normalize(text: str, expected: str) -> None:
    assert normalize(text) == expected


def test_corpus_wer() -> None:
    assert corpus_wer(["Привет, мир!"], ["привет мир"]) == 0.0
    # 1 замена на 4 слова эталона (2 фразы считаются вместе, а не усредняются)
    assert corpus_wer(["один два три", "четыре"], ["один два пять", "четыре"]) == 0.25


@pytest.fixture
def tsv(tmp_path: Path) -> Path:
    path = tmp_path / "test.tsv"
    rows = [
        f"{i}\t{name}.wav\tФраза {i}.\tфраза {i}\tф р а з а\t{16000 * (i + 1)}\tMALE"
        for i, name in enumerate(["c", "a", "b", "d", "e"])
    ]
    rows.append("9\ta.wav\tдубль\tдубль\tx\t16000\tFEMALE")  # тот же файл — не повторяем
    rows.append("битая строка")
    path.write_text("\n".join(rows), encoding="utf-8")
    return path


def test_read_tsv(tsv: Path) -> None:
    rows = fleurs.read_tsv(tsv)
    assert len(rows) == 6
    assert rows[0] == fleurs.Utterance(file="c.wav", reference="Фраза 0.", seconds=1.0)


def test_sample_is_reproducible(tsv: Path) -> None:
    rows = fleurs.read_tsv(tsv)
    first = fleurs.sample(rows, 3, seed=0)
    assert [r.file for r in first] == [r.file for r in fleurs.sample(rows, 3, seed=0)]
    assert [r.file for r in first] == sorted(r.file for r in first)
    assert len({r.file for r in first}) == 3
    assert [r.file for r in fleurs.sample(rows, None, 0)] == [
        "a.wav",
        "b.wav",
        "c.wav",
        "d.wav",
        "e.wav",
    ]


def add(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def test_extract_only_requested_files_by_basename(tmp_path: Path) -> None:
    archive = tmp_path / "audio.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        add(tar, "test/a.wav", b"A")
        add(tar, "../../evil/b.wav", b"B")  # путь из архива наружу не используется
        add(tar, "test/skip.wav", b"S")
    out = tmp_path / "out"
    assert fleurs.extract(archive, {"a.wav", "b.wav"}, out) == 2
    assert sorted(p.name for p in out.iterdir()) == ["a.wav", "b.wav"]
    assert (out / "b.wav").read_bytes() == b"B"
    assert not (tmp_path.parent / "evil").exists()


def test_load_seconds_and_fetch(monkeypatch: pytest.MonkeyPatch, tsv: Path, tmp_path: Path) -> None:
    archive = tmp_path / "audio.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name in "abcde":
            add(tar, f"test/{name}.wav", name.encode())
    monkeypatch.setattr(
        fleurs, "download", lambda lang, split, f: tsv if f.endswith(".tsv") else archive
    )
    # по порядку имён: a — 1 с (последняя строка с a.wav), b — 3 с; набираем не меньше 4 секунд
    rows = fleurs.load_seconds("ru", 4, cache_dir=tmp_path / "cache")
    assert [r.file for r in rows] == ["a.wav", "b.wav"]
    assert all(r.path and r.path.read_bytes() == r.file[0].encode() for r in rows)
    assert len(fleurs.load("ru", n=2, seed=1, cache_dir=tmp_path / "cache")) == 2


HARDWARE = {"cpu": "CPU", "physical_cores": 4, "logical_cores": 8, "ram_gb": 16, "os": "OS"}


def test_wer_table() -> None:
    result = Result("tiny", "ru", 100, 1000.0, 50.0, 1.0, 0.25)
    assert result.rtf == 0.05
    md = wer_table(
        [result],
        {
            "dataset": "fleurs",
            "split": "test",
            "utterances_per_language": 100,
            "seed": 0,
            "hardware": HARDWARE,
            "whisper": {"cpu_threads": 4},
            "normalization": "lower",
        },
    )
    assert "| tiny | ru | 100 | 1000 | 50.0 | 0.050 | 25.0% |" in md


def test_parallel_table() -> None:
    runs = [
        Run("sequential", 1, 4, 300.0, 3600.0, 500.0, 1, 900, 0.1),
        Run("parallel", 1, 4, 320.0, 3600.0, 700.0, 2, 900, 0.1),
        Run("parallel", 4, 4, 100.0, 3600.0, 1500.0, 5, 900, 0.1),
    ]
    md = parallel_table(
        runs,
        {
            "recording": "r",
            "audio_seconds": 3600.0,
            "model": "base",
            "whisper": "w",
            "chunks": "c",
            "hardware": HARDWARE,
        },
    )
    assert "| пул процессов | 4 | 4 | 100 | 0.028 | 3.20× | 1500 | 10.0% |" in md
    assert "| без нарезки | 1 | 4 | 300 | 0.083 | 1.07× | 500 | 10.0% |" in md


def test_memory_peak_sees_this_process() -> None:
    with MemoryPeak(interval=0.01) as memory:
        data = bytearray(50 * 2**20)  # 50 МБ
        data[-1] = 1
        time.sleep(0.1)  # дать потоку замера увидеть эту память
    assert memory.peak_total > 50 * 2**20
    assert memory.peak_processes >= 1
