"""Anthropic Claude implementation of the LLM client."""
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


class AnthropicLLMClient(LLMClient):
    def __init__(self, model: str | None = None) -> None:
        from anthropic import Anthropic

        if not settings.anthropic_api_key:
            raise LLMError("ANTHROPIC_API_KEY is not set; cannot use Anthropic provider.")

        self.model = model or settings.llm_model
        self._client = Anthropic(
            api_key=settings.anthropic_api_key,
            timeout=settings.llm_request_timeout,
        )
        logger.info("Initialised Anthropic client (model=%s)", self.model)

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
        # Anthropic separates the system prompt from the message list.
        system_parts = [m.content for m in messages if m.role == "system"]
        chat_messages = [
            {"role": m.role, "content": m.content}
            for m in messages
            if m.role != "system"
        ]

        try:
            response = self._client.messages.create(
                model=self.model,
                system="\n\n".join(system_parts) or None,
                messages=chat_messages,
                temperature=settings.llm_temperature if temperature is None else temperature,
                max_tokens=max_tokens or settings.llm_max_tokens,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Anthropic completion failed: %s", exc)
            raise LLMError(f"Anthropic completion failed: {exc}") from exc

        text = "".join(
            block.text for block in response.content if getattr(block, "type", None) == "text"
        ).strip()
        if not text:
            raise LLMError("Anthropic returned empty completion.")
        return text
