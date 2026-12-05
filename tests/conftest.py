"""Общие фикстуры для тестов."""

import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from voice.audio.convert import AudioConversionError
from voice.audio.parallel import Progress
from voice.config import Settings
from voice.llm.embeddings import Vectors
from voice.transcript.models import Segment


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Тесты не зависят от окружения машины: свой рабочий каталог (база data/voice.db — там же)."""
    monkeypatch.chdir(tmp_path)  # чтобы не подхватился .env из корня проекта
    for name in [
        "VOICE_LLM_BASE_URL",
        "VOICE_LLM_MODEL",
        "VOICE_WHISPER_MODEL",
        "VOICE_DB_PATH",
    ]:
        monkeypatch.delenv(name, raising=False)
    # быстрые тесты не должны скачивать и загружать настоящую e5: поиск — по словам
    monkeypatch.setenv("VOICE_EMBEDDING_MODEL", "")


@pytest.fixture
def segments() -> list[Segment]:
    return [
        Segment(0.0, 2.5, "Привет, сегодня обсудим погоду."),
        Segment(2.5, 61.0, "Завтра обещают дождь и сильный ветер."),
        Segment(61.0, 3725.25, "Теперь про планы на неделю."),
    ]


@pytest.fixture
def audio_file(tmp_path: Path) -> Path:
    """3 секунды тишины в WAV 16 кГц моно."""
    path = tmp_path / "silence.wav"
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(16000)
        f.writeframes(b"\x00\x00" * 16000 * 3)
    return path


@dataclass
class FakeRawSegment:
    start: float
    end: float
    text: str


@dataclass
class FakeInfo:
    language: str = "ru"
    duration: float = 3.0


class FakeWhisperModel:
    """Подмена WhisperModel: отдаёт заранее заданные сегменты и запоминает аргументы вызова."""

    def __init__(self, raw: list[FakeRawSegment]) -> None:
        self.raw = raw
        self.calls: list[dict[str, object]] = []

    def transcribe(self, path: str, **kwargs: object) -> tuple[object, FakeInfo]:
        self.calls.append({"path": path, **kwargs})
        return iter(self.raw), FakeInfo()


class FakeLLM:
    """Подмена LLM для тестов логики: отдаёт ответы по очереди и запоминает промпты."""

    def __init__(self, *answers: str) -> None:
        self.answers = list(answers) or ["ответ [00:01]"]
        self.calls: list[tuple[str, str]] = []

    def chat(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.answers[min(len(self.calls) - 1, len(self.answers) - 1)]


class RuleLLM:
    """Подмена LLM, которая отвечает по тексту запроса: {"кусок запроса": "ответ"}.

    Нужна, когда порядок запросов зависит от ответов (задачи: окно, потом проверка кандидатов).
    """

    def __init__(self, rules: dict[str, str], default: str = "НЕТ") -> None:
        self.rules = rules
        self.default = default
        self.calls: list[tuple[str, str]] = []

    def chat(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return next((a for key, a in self.rules.items() if key in user), self.default)


def completion_json(content: str) -> dict[str, object]:
    """Ответ /v1/chat/completions в формате OpenAI — так отвечают Ollama, llama.cpp, vLLM."""
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


LLM_URL = "http://llm.test/v1"


@pytest.fixture
def fake_model() -> FakeWhisperModel:
    return FakeWhisperModel(
        [FakeRawSegment(0.0, 1.5, "  Привет мир "), FakeRawSegment(1.5, 3.0, "Про погоду.")]
    )


class FakeEmbedder:
    """Подмена e5: вектор текста — сколько слов каждого «понятия» из словаря в нём встретилось.

    Понятие — набор слов-синонимов, поэтому «дождь» и «погода» могут попасть в одно измерение,
    как это делает настоящая модель. Запоминает, какие тексты просили закодировать.
    """

    def __init__(self, concepts: list[set[str]]) -> None:
        self.concepts = concepts
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> Vectors:
        self.calls.append(texts)
        rows = []
        for text in texts:
            low = text.lower()
            v = np.array([sum(w in low for w in c) for c in self.concepts], dtype=np.float32)
            v = v + 1e-3  # чтобы не было нулевых векторов
            rows.append(v / np.linalg.norm(v))
        return np.stack(rows)


def write_wav(path: Path, seconds: float) -> None:
    """Тишина в WAV 16 кГц моно — как то, что сохраняет pipeline для прослушивания."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(16000)
        f.writeframes(bytes(2 * int(16000 * seconds)))  # нули — тишина


def fake_transcriber(
    file: Path,
    settings: Settings,
    model: str | None,
    language: str | None,
    workers: int | None,
    on_progress: Progress | None,
    keep_wav: Path | None = None,
) -> list[Segment]:
    """Подмена pipeline.transcribe_file: по содержимому файла — успех или ошибка."""
    if file.read_bytes() == b"not audio":
        raise AudioConversionError("Invalid data found")
    if file.read_bytes() == b"crash":
        raise RuntimeError("модель упала")
    if on_progress:
        on_progress(1, 2)
        on_progress(2, 2)
    if keep_wav:
        write_wav(keep_wav, 3)
    return [
        Segment(0.0, 5.0, "Привет, сегодня обсудим погоду."),
        Segment(5.0, 50.0, "Завтра обещают дождь и сильный ветер."),
        Segment(50.0, 90.0, f"Модель {model}, язык {language}, процессов {workers}."),
    ]
