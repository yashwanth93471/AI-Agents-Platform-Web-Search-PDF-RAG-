"""LLM client factory.

The configured provider is materialised once per process and shared. Tests
should patch `get_llm_client` rather than constructing real clients.
"""
from __future__ import annotations

from functools import lru_cache

from agent.llm.base import LLMClient, LLMError
from config import settings
from utils.logger import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def get_llm_client() -> LLMClient:
    provider = settings.llm_provider.lower()
    logger.info("Instantiating LLM client for provider=%s", provider)

    if provider == "openai":
        from agent.llm.openai_client import OpenAILLMClient
        return OpenAILLMClient()

    if provider == "anthropic":
        from agent.llm.anthropic_client import AnthropicLLMClient
        return AnthropicLLMClient()

    raise LLMError(f"Unsupported LLM_PROVIDER='{settings.llm_provider}'.")
