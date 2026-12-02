"""Клиент LLM через OpenAI-совместимый API (Ollama, llama.cpp, vLLM, OpenRouter...)."""

import logging
import time

import openai

from voice.config import Settings

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """LLM-сервер недоступен или вернул ошибку."""


class LLM:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "not-needed",
        temperature: float = 0.2,
        timeout: float = 300.0,
        max_retries: int = 2,
        max_tokens: int = 512,
    ) -> None:
        self.model = model
        self.temperature = temperature
        # без ограничения маленькая модель иногда зацикливается и пишет до таймаута (минуты на CPU)
        self.max_tokens = max_tokens
        self.client = openai.OpenAI(
            base_url=base_url, api_key=api_key, timeout=timeout, max_retries=max_retries
        )

    def chat(self, system: str, user: str) -> str:
        """Один запрос к модели: системный промпт + сообщение пользователя -> текст ответа."""
        started = time.perf_counter()
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
        except openai.APIError as e:  # сюда попадают и ошибки соединения, и ответы 4xx/5xx
            logger.error("llm request failed", extra={"model": self.model, "error": str(e)})
            raise LLMError(f"LLM-сервер недоступен или вернул ошибку: {e}") from e

        usage = response.usage
        logger.info(
            "llm answered",
            extra={
                "model": self.model,
                "elapsed_seconds": round(time.perf_counter() - started, 2),
                "prompt_tokens": usage.prompt_tokens if usage else None,
                "completion_tokens": usage.completion_tokens if usage else None,
            },
        )
        return (response.choices[0].message.content or "").strip()


def llm_from_settings(settings: Settings) -> LLM:
    return LLM(
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout,
        max_tokens=settings.llm_max_tokens,
    )
