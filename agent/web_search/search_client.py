"""Tavily search client.

Wraps `tavily-python` with retries, timeouts, and a clean dataclass result
type. The rest of the app depends on `SearchResult`, not on Tavily's
response shape, so swapping providers is contained here.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from tenacity import retry, stop_after_attempt, wait_exponential

from config import settings
from utils.logger import get_logger
from utils.text_cleaner import clean_snippet

logger = get_logger(__name__)


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str
    score: float | None = None


class SearchClientError(RuntimeError):
    """Raised when the upstream search provider fails."""


class SearchClient(ABC):
    @abstractmethod
    def search(self, query: str, max_results: int | None = None) -> list[SearchResult]: ...


class TavilySearchClient(SearchClient):
    def __init__(self) -> None:
        from tavily import TavilyClient

        if not settings.tavily_api_key:
            raise SearchClientError(
                "TAVILY_API_KEY is not set; web search is unavailable."
            )
        self._client = TavilyClient(api_key=settings.tavily_api_key)
        logger.info("Initialised Tavily search client.")

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
    )
    def search(self, query: str, max_results: int | None = None) -> list[SearchResult]:
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")

        k = max_results or settings.search_max_results
        try:
            raw: dict[str, Any] = self._client.search(
                query=query,
                max_results=k,
                search_depth="advanced",
                include_answer=False,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Tavily search failed: %s", exc)
            raise SearchClientError(f"Tavily search failed: {exc}") from exc

        results: list[SearchResult] = []
        for item in raw.get("results", []):
            url = (item.get("url") or "").strip()
            title = (item.get("title") or "").strip()
            content = item.get("content") or item.get("snippet") or ""
            if not url or not title:
                continue
            results.append(
                SearchResult(
                    title=title,
                    url=url,
                    snippet=clean_snippet(content),
                    score=item.get("score"),
                )
            )

        logger.info("Search query=%r returned %d filtered results.", query, len(results))
        return results
