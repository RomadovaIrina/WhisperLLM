import io
import tarfile
import time
from pathlib import Path

import pytest

from voice.bench import commonvoice, fleurs, parallel
from voice.bench.parallel import MemoryPeak, Run, combine
from voice.bench.parallel import table as parallel_table
from voice.bench.wer import Result, corpus_wer, normalize
from voice.bench.wer import table as wer_table

from .conftest import write_wav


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
    # по порядку имен: a — 1 с (последняя строка с a.wav), b — 3 с; набираем не меньше 4 секунд
    rows = fleurs.load_seconds("ru", 4, cache_dir=tmp_path / "cache")
    assert [r.file for r in rows] == ["a.wav", "b.wav"]
    assert all(r.path and r.path.read_bytes() == r.file[0].encode() for r in rows)
    assert len(fleurs.load("ru", n=2, seed=1, cache_dir=tmp_path / "cache")) == 2


def test_commonvoice_reads_columns_by_header_and_measures_audio(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    tsv = tmp_path / "test.tsv"
    tsv.write_text(
        "client_id\tpath\tsentence_id\tsentence\tup_votes\n"
        'x\tb.mp3\t1\tОн сказал "да".\t2\n'
        "y\ta.mp3\t2\tВторая фраза.\t3\n"
        "z\tc.mp3\t3\t\t0\n",  # без эталона — пропускаем
        encoding="utf-8",
    )
    rows = commonvoice.read_tsv(tsv)
    assert [(r.file, r.reference) for r in rows] == [
        ("b.mp3", 'Он сказал "да".'),
        ("a.mp3", "Вторая фраза."),
    ]

    archive = tmp_path / "ru_test_0.tar"  # у Common Voice архив без сжатия
    with tarfile.open(archive, "w") as tar:
        for name, seconds in [("a.mp3", 1.0), ("b.mp3", 2.0)]:
            wav = tmp_path / "src" / name
            write_wav(wav, seconds)  # содержимое — wav: decode_audio смотрит на данные, не на имя
            tar.add(wav, arcname=f"ru_test_0/{name}")
    monkeypatch.setattr(commonvoice, "download", lambda f: tsv if f.endswith(".tsv") else archive)
    loaded = commonvoice.load("ru", n=None, cache_dir=tmp_path / "cache")
    assert [(r.file, r.seconds) for r in loaded] == [("a.mp3", 1.0), ("b.mp3", 2.0)]
    assert all(r.path and r.path.parent == tmp_path / "cache/ru/test" for r in loaded)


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
        Run("parallel", 4, 4, 100.0, 3600.0, 1500.0, 5, 900, 0.1, times=[90.0, 100.0, 130.0]),
    ]
    md = parallel_table(
        runs,
        {
            "recording": "r",
            "audio_seconds": 3600.0,
            "model": "base",
            "whisper": "w",
            "chunks": "c",
            "repeats": 3,
            "hardware": HARDWARE,
        },
    )
    assert "| пул процессов | 4 | 4 | 100 | 90–130 | 0.028 | 3.20× | 1500 | 10.0% |" in md
    assert "| без нарезки | 1 | 4 | 300 | — | 0.083 | 1.07× | 500 | 10.0% |" in md
    assert "медиана 3 повторов" in md


def test_combine_takes_median_time_and_peak_memory() -> None:
    repeats = [
        Run("parallel", 2, 4, t, 3600.0, mem, 3, 900, 0.1)
        for t, mem in [(300.0, 900.0), (200.0, 1100.0), (250.0, 1000.0)]
    ]
    run = combine(repeats)
    assert run.elapsed_seconds == 250.0
    assert run.peak_memory_mb == 1100.0
    assert run.times == [300.0, 200.0, 250.0]


def test_modes_are_interleaved(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    order: list[int | None] = []

    def fake_measure(wav: Path, ref: str, model: str, workers: int | None, *_: object) -> Run:
        order.append(workers)
        return Run(
            "sequential" if workers is None else "parallel",
            workers or 1,
            4,
            10.0 + len(order),
            60.0,
            100.0,
            1,
            10,
            0.1,
        )

    wav = tmp_path / "rec.wav"
    write_wav(wav, 31)
    monkeypatch.setattr(parallel, "build_recording", lambda s, out: (wav, "текст"))
    monkeypatch.setattr(parallel, "transcribe_parallel", lambda *a, **k: [])
    monkeypatch.setattr(parallel, "measure", fake_measure)
    monkeypatch.setattr(parallel, "hardware", lambda: HARDWARE)
    runs = parallel.run("base", [1, 2], 1, 4, True, tmp_path / "out", tmp_path, repeats=2)

    assert order == [None, 1, 2, None, 1, 2]  # не «все повторы одного режима подряд»
    assert [r.times for r in runs] == [[11.0, 14.0], [12.0, 15.0], [13.0, 16.0]]
    assert "| пул процессов | 2 | 4 | 14 | 13–16 |" in (tmp_path / "out/parallel.md").read_text(
        encoding="utf-8"
    )


def test_memory_peak_sees_this_process() -> None:
    with MemoryPeak(interval=0.01) as memory:
        data = bytearray(50 * 2**20)  # 50 МБ
        data[-1] = 1
        time.sleep(0.1)  # дать потоку замера увидеть эту память
    assert memory.peak_total > 50 * 2**20
    assert memory.peak_processes >= 1


def test_llm_benchmark_scores_with_fake_model() -> None:
    from voice.bench import llm as bench_llm

    from .conftest import FakeLLM

    # модель на все отвечает «НЕТ ОТВЕТА»: верен вопрос про Марс и вопрос «что было на 07:50» —
    # пересказ «НЕТ ОТВЕТА» не опирается на фрагмент, и вместо него показана цитата фрагмента
    result = bench_llm.measure(FakeLLM("НЕТ ОТВЕТА"), "fake", embedder=None)
    correct = [q.question for q in result.qa if q.correct]
    assert correct == ["Что говорилось на 07:50?", "Что говорили про запуск ракеты на Марс?"]
    assert result.qa[6].answer.startswith("07:30–08:14: «Рекламный бюджет")
    assert result.retell_windows == len(bench_llm.TOPICS)
    assert (result.task_found, result.task_extra) == (False, 0)

    loop = FakeLLM("Ольга отправит договор " + "договор " * 10)
    looped = bench_llm.measure(loop, "loop", embedder=None)
    assert looped.retell_loops == len(bench_llm.TOPICS)

    md = bench_llm.table([result, looped], {"base_url": "u", "hardware": HARDWARE | {"ram_gb": 16}})
    assert "| fake | 2/8 |" in md
    assert "## loop" in md
