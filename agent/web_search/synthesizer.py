"""Synthesises a grounded answer from raw web search results."""
from __future__ import annotations

import re
from dataclasses import dataclass

from agent.llm import ChatMessage, LLMClient
from agent.llm.prompts import (
    WEB_SEARCH_SYSTEM,
    WEB_SEARCH_USER_TEMPLATE,
    format_numbered_block,
)
from agent.web_search.search_client import SearchResult
from utils.logger import get_logger

logger = get_logger(__name__)

_ANSWER_RE = re.compile(r"ANSWER:\s*(.+?)(?:\n\s*SUMMARY:|$)", re.DOTALL | re.IGNORECASE)
_SUMMARY_RE = re.compile(r"SUMMARY:\s*(.+)$", re.DOTALL | re.IGNORECASE)


@dataclass
class SynthesisOutput:
    answer: str
    summary: str


class AnswerSynthesizer:
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def synthesize(self, query: str, results: list[SearchResult]) -> SynthesisOutput:
        if not results:
            return SynthesisOutput(
                answer=(
                    "I couldn't find any relevant web results for that query. "
                    "Please try rephrasing or broadening your question."
                ),
                summary="No relevant search results were retrieved.",
            )

        sources_block = format_numbered_block(
            [self._render_source(r) for r in results]
        )
        messages = [
            ChatMessage("system", WEB_SEARCH_SYSTEM),
            ChatMessage(
                "user",
                WEB_SEARCH_USER_TEMPLATE.format(query=query, sources_block=sources_block),
            ),
        ]
        raw = self.llm.complete(messages)
        return self._parse_response(raw)

    @staticmethod
    def _render_source(result: SearchResult) -> str:
        return f"Title: {result.title}\nURL: {result.url}\nContent: {result.snippet}"

    @staticmethod
    def _parse_response(raw: str) -> SynthesisOutput:
        answer_match = _ANSWER_RE.search(raw)
        summary_match = _SUMMARY_RE.search(raw)

        answer = (answer_match.group(1).strip() if answer_match else raw.strip())
        summary = (summary_match.group(1).strip() if summary_match else "")

        # Fallback: derive a brief summary from the first sentence of the answer.
        if not summary:
            first_sentence = re.split(r"(?<=[.!?])\s+", answer, maxsplit=1)[0]
            summary = first_sentence.strip()

        return SynthesisOutput(answer=answer, summary=summary)
