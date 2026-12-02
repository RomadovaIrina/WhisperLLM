import pytest

from voice.config import get_settings


def test_defaults() -> None:
    settings = get_settings()
    assert settings.llm_base_url == "http://localhost:11434/v1"
    assert settings.whisper_model == "base"


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOICE_LLM_BASE_URL", "http://llm:8080/v1")
    monkeypatch.setenv("VOICE_LLM_MODEL", "qwen2.5-3b")
    settings = get_settings()
    assert settings.llm_base_url == "http://llm:8080/v1"
    assert settings.llm_model == "qwen2.5-3b"
