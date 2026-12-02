import numpy as np
import numpy.typing as npt
import pytest

from voice.llm.embeddings import E5Embedder, mean_pool


def test_mean_pool_ignores_padding_and_normalizes() -> None:
    hidden = np.array([[[1.0, 0.0], [3.0, 0.0], [100.0, 100.0]]], dtype=np.float32)
    mask = np.array([[1, 1, 0]], dtype=np.int64)  # третий токен — паддинг
    pooled = mean_pool(hidden, mask)
    assert pooled.shape == (1, 2)
    np.testing.assert_allclose(pooled[0], [1.0, 0.0])  # среднее (2, 0), нормированное


class FakeEncoding:
    def __init__(self, n: int) -> None:
        self.ids = [n, 0]
        self.attention_mask = [1, 0]


class FakeTokenizer:
    def encode_batch(self, texts: list[str]) -> list[FakeEncoding]:
        return [FakeEncoding(len(t)) for t in texts]


class FakeInput:
    def __init__(self, name: str) -> None:
        self.name = name


class FakeSession:
    """Как onnxruntime.InferenceSession: вектор токена = (id, 1)."""

    def __init__(self) -> None:
        self.batches: list[int] = []

    def get_inputs(self) -> list[FakeInput]:
        return [FakeInput("input_ids"), FakeInput("attention_mask"), FakeInput("token_type_ids")]

    def run(
        self, _: object, feeds: dict[str, npt.NDArray[np.int64]]
    ) -> list[npt.NDArray[np.float32]]:
        assert set(feeds) == {"input_ids", "attention_mask", "token_type_ids"}
        ids = feeds["input_ids"].astype(np.float32)
        self.batches.append(len(ids))
        return [np.stack([ids, np.ones_like(ids)], axis=-1)]


def test_embed_caches_and_batches() -> None:
    embedder = E5Embedder(batch_size=2)
    session = FakeSession()
    embedder._session, embedder._tokenizer = session, FakeTokenizer()

    vectors = embedder.embed(["a", "bb", "ccc", "a"])
    assert vectors.shape == (4, 2)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-6)
    np.testing.assert_allclose(vectors[0], vectors[3])
    assert session.batches == [2, 1]  # 3 разных текста пачками по 2

    embedder.embed(["bb", "a"])
    assert session.batches == [2, 1]  # всё уже в кэше: модель не вызывалась


@pytest.mark.slow
def test_real_e5_finds_weather() -> None:
    """Настоящая multilingual-e5-small (скачивается с Hugging Face при первом запуске)."""
    embedder = E5Embedder()
    passages = [
        "Добрый день, начинаем планёрку, все на месте.",
        "Завтра обещают сильный дождь, не забудьте зонты.",
        "Иван подготовит квартальный отчёт к пятнице.",
    ]
    p = embedder.embed([f"passage: {t}" for t in passages])
    for question in ["Что говорили про погоду?", "What did they say about the weather?"]:
        q = embedder.embed([f"query: {question}"])[0]
        assert int(np.argmax(p @ q)) == 1, question
