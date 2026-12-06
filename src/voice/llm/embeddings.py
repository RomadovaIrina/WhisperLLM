"""Семантический поиск: эмбеддинги multilingual-e5-small через onnxruntime.

Почему без torch: в репозитории модели на Hugging Face лежит ONNX-версия (onnx/model.onnx),
а onnxruntime и tokenizers уже ставятся вместе с faster-whisper. Образ остается легким.

Как получается вектор текста:
1. токенизатор режет текст на токены (не длиннее 512);
2. модель выдает вектор (384 числа) для каждого токена;
3. усредняем векторы токенов (mean pooling) и нормируем до длины 1 —
   тогда косинусная близость двух текстов — это просто скалярное произведение.

Модель e5 обучена с префиксами: "query: " для вопроса и "passage: " для фрагментов текста.
"""

import logging
import time
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

logger = logging.getLogger(__name__)

Vectors = npt.NDArray[np.float32]

E5_MODEL = "intfloat/multilingual-e5-small"


class Embedder(Protocol):
    """Все, что превращает список текстов в матрицу нормированных векторов (по строке на текст)."""

    def embed(self, texts: list[str]) -> Vectors: ...


def mean_pool(hidden: Vectors, mask: npt.NDArray[np.int64]) -> Vectors:
    """Среднее по настоящим токенам (паддинг не учитываем) + нормировка до длины 1."""
    weights = mask[:, :, None].astype(np.float32)  # (тексты, токены, 1)
    summed = (hidden * weights).sum(axis=1)
    counts = np.clip(weights.sum(axis=1), 1e-9, None)
    pooled = summed / counts
    norms = np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None)
    result: Vectors = (pooled / norms).astype(np.float32)
    return result


class E5Embedder:
    """multilingual-e5-small. Модель скачивается и загружается при первом вызове embed()."""

    def __init__(self, model_id: str = E5_MODEL, max_tokens: int = 512, batch_size: int = 16):
        self.model_id = model_id
        self.max_tokens = max_tokens
        self.batch_size = batch_size
        self.cache: dict[str, Vectors] = {}  # текст -> вектор: окна не пересчитываются
        self._tokenizer: Any = None
        self._session: Any = None

    def _load(self) -> None:
        # импорты здесь, чтобы команды без поиска не тратили время на загрузку onnxruntime
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        started = time.perf_counter()
        tokenizer = Tokenizer.from_file(hf_hub_download(self.model_id, "onnx/tokenizer.json"))
        tokenizer.enable_truncation(max_length=self.max_tokens)
        tokenizer.enable_padding(pad_id=tokenizer.token_to_id("<pad>"), pad_token="<pad>")
        model_path = hf_hub_download(self.model_id, "onnx/model.onnx")
        self._tokenizer = tokenizer
        # сессия — последней: по ней embed() решает, что модель уже загружена
        self._session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        logger.info(
            "embedding model loaded",
            extra={"model": self.model_id, "seconds": round(time.perf_counter() - started, 2)},
        )

    def _encode(self, texts: list[str]) -> Vectors:
        encodings = self._tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in encodings], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in {i.name for i in self._session.get_inputs()}:
            feeds["token_type_ids"] = np.zeros_like(ids)
        hidden = self._session.run(None, feeds)[0]  # (тексты, токены, 384)
        return mean_pool(hidden, mask)

    def embed(self, texts: list[str]) -> Vectors:
        if self._session is None:
            self._load()
        todo = list(dict.fromkeys(t for t in texts if t not in self.cache))
        for i in range(0, len(todo), self.batch_size):
            batch = todo[i : i + self.batch_size]
            for text, vector in zip(batch, self._encode(batch), strict=True):
                self.cache[text] = vector
        return np.stack([self.cache[t] for t in texts])
