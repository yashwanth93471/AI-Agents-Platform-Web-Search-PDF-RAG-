"""OpenAI implementation of the LLM client."""
from __future__ import annotations

from typing import Sequence

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from agent.llm.base import ChatMessage, LLMClient, LLMError
from config import settings
from utils.logger import get_logger

logger = get_logger(__name__)


class OpenAILLMClient(LLMClient):
    def __init__(self, model: str | None = None) -> None:
        # Imported lazily so tests can run without the dependency installed.
        from openai import OpenAI

        if not settings.openai_api_key:
            raise LLMError("OPENAI_API_KEY is not set; cannot use OpenAI provider.")

        self.model = model or settings.llm_model
        self._client = OpenAI(
            api_key=settings.openai_api_key,
            timeout=settings.llm_request_timeout,
        )
        logger.info("Initialised OpenAI client (model=%s)", self.model)

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception_type(Exception),
    )
    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": m.role, "content": m.content} for m in messages],
                temperature=settings.llm_temperature if temperature is None else temperature,
                max_tokens=max_tokens or settings.llm_max_tokens,
            )
        except Exception as exc:  # noqa: BLE001 - normalise to LLMError
            logger.exception("OpenAI completion failed: %s", exc)
            raise LLMError(f"OpenAI completion failed: {exc}") from exc

        choice = response.choices[0]
        text = (choice.message.content or "").strip()
        if not text:
            raise LLMError("OpenAI returned empty completion.")
        return text
