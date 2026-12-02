import json
import os

import httpx
import pytest
import respx

from voice.config import Settings
from voice.llm.client import LLM, LLMError, llm_from_settings

from .conftest import LLM_URL, completion_json


@pytest.fixture
def llm() -> LLM:
    return LLM(base_url=LLM_URL, model="qwen-test", max_retries=0)


@respx.mock
def test_chat_sends_prompts_and_returns_text(llm: LLM) -> None:
    route = respx.post(f"{LLM_URL}/chat/completions").mock(
        return_value=httpx.Response(200, json=completion_json("  Говорили о погоде [00:01].\n"))
    )
    assert llm.chat("system text", "user text") == "Говорили о погоде [00:01]."

    body = json.loads(route.calls[0].request.content)
    assert body["model"] == "qwen-test"
    assert body["temperature"] == 0.2
    assert body["max_tokens"] == 512  # защита от зацикливания модели
    assert body["messages"] == [
        {"role": "system", "content": "system text"},
        {"role": "user", "content": "user text"},
    ]


@respx.mock
def test_empty_content(llm: LLM) -> None:
    data = completion_json("")
    data["choices"][0]["message"]["content"] = None  # type: ignore[index]
    respx.post(f"{LLM_URL}/chat/completions").mock(return_value=httpx.Response(200, json=data))
    assert llm.chat("s", "u") == ""


@respx.mock
@pytest.mark.parametrize(
    "mock",
    [
        {"return_value": httpx.Response(500, json={"error": "boom"})},
        {"return_value": httpx.Response(404, json={"error": "model not found"})},
        {"side_effect": httpx.ConnectError("connection refused")},
    ],
    ids=["server-error", "no-model", "no-connection"],
)
def test_errors_become_llm_error(llm: LLM, mock: dict[str, object]) -> None:
    respx.post(f"{LLM_URL}/chat/completions").mock(**mock)  # type: ignore[arg-type]
    with pytest.raises(LLMError):
        llm.chat("s", "u")


def test_from_settings() -> None:
    llm = llm_from_settings(Settings(llm_base_url=LLM_URL, llm_model="m", llm_temperature=0.0))
    assert llm.model == "m"
    assert llm.temperature == 0.0
    assert str(llm.client.base_url).rstrip("/") == LLM_URL


@pytest.mark.slow
def test_real_llm_server() -> None:
    """Интеграционный тест с настоящей моделью: REAL_LLM_BASE_URL или Ollama на localhost.

    VOICE_* в тестах сбрасываются фикстурой clean_env, поэтому адрес — в отдельной переменной.
    """
    settings = Settings(llm_base_url=os.environ.get("REAL_LLM_BASE_URL", Settings().llm_base_url))
    llm = llm_from_settings(settings)
    try:
        answer = llm.chat("Отвечай одним словом.", "Столица Франции?")
    except LLMError:
        pytest.skip("LLM-сервер не запущен")
    assert "париж" in answer.lower()
