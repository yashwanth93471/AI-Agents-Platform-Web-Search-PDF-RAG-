"""Service wrapper around the web-search agent."""
from __future__ import annotations

from functools import lru_cache

from agent.web_search import WebSearchAgent, WebSearchAnswer, get_web_search_agent
from utils.logger import get_logger

logger = get_logger(__name__)


class SearchService:
    def __init__(self, agent: WebSearchAgent) -> None:
        self._agent = agent

    def search(self, query: str, max_results: int | None = None) -> WebSearchAnswer:
        logger.info("SearchService.search query=%r max_results=%s", query, max_results)
        return self._agent.answer(query, max_results=max_results)


@lru_cache(maxsize=1)
def get_search_service() -> SearchService:
    return SearchService(agent=get_web_search_agent())
