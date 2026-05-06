"""Orchestration: search → synthesise → return grounded answer."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from agent.llm import get_llm_client
from agent.web_search.search_client import SearchClient, TavilySearchClient
from agent.web_search.synthesizer import AnswerSynthesizer
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class WebSearchAnswer:
    answer: str
    summary: str
    sources: list[dict[str, Any]]


class WebSearchAgent:
    def __init__(self, search_client: SearchClient, synthesizer: AnswerSynthesizer) -> None:
        self.search_client = search_client
        self.synthesizer = synthesizer

    def answer(self, query: str, max_results: int | None = None) -> WebSearchAnswer:
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")
        query = query.strip()

        results = self.search_client.search(query, max_results=max_results)
        synthesis = self.synthesizer.synthesize(query, results)

        sources_payload = [
            {
                "index": i,
                "title": r.title,
                "url": r.url,
                "snippet": r.snippet,
                "score": r.score,
            }
            for i, r in enumerate(results, start=1)
        ]
        logger.info(
            "Web search answered query=%r with %d sources.", query, len(sources_payload),
        )
        return WebSearchAnswer(
            answer=synthesis.answer,
            summary=synthesis.summary,
            sources=sources_payload,
        )


@lru_cache(maxsize=1)
def get_web_search_agent() -> WebSearchAgent:
    return WebSearchAgent(
        search_client=TavilySearchClient(),
        synthesizer=AnswerSynthesizer(llm=get_llm_client()),
    )
