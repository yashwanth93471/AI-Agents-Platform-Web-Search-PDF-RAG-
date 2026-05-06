"""Document summariser.

Selects representative chunks from the indexed document and asks the LLM
to compress them into a structured summary. For long documents we cap the
number of chunks to keep the prompt within reasonable context size.
"""
from __future__ import annotations

from agent.llm import ChatMessage, LLMClient
from agent.llm.prompts import (
    RAG_SUMMARY_SYSTEM,
    RAG_SUMMARY_USER_TEMPLATE,
    format_numbered_block,
)
from utils.logger import get_logger
from vectorstore import VectorStore

logger = get_logger(__name__)

_MAX_SUMMARY_CHUNKS = 24
_PER_CHUNK_CHAR_CAP = 1200


class Summarizer:
    def __init__(self, vector_store: VectorStore, llm: LLMClient) -> None:
        self.vector_store = vector_store
        self.llm = llm

    def summarize(self, document_id: str) -> str:
        chunks = self.vector_store.chunks_for_document(document_id)
        if not chunks:
            raise ValueError(f"No indexed chunks for document_id={document_id!r}")

        # Evenly sample across the document so the summary covers all of it.
        sampled = self._evenly_sample(chunks, _MAX_SUMMARY_CHUNKS)
        excerpts = [c.text[:_PER_CHUNK_CHAR_CAP] for c in sampled]

        messages = [
            ChatMessage("system", RAG_SUMMARY_SYSTEM),
            ChatMessage(
                "user",
                RAG_SUMMARY_USER_TEMPLATE.format(
                    context_block=format_numbered_block(excerpts)
                ),
            ),
        ]
        logger.info(
            "Summarising document=%s using %d/%d chunks",
            document_id, len(sampled), len(chunks),
        )
        return self.llm.complete(messages, max_tokens=1024).strip()

    @staticmethod
    def _evenly_sample(items, k):
        if len(items) <= k:
            return items
        step = len(items) / k
        return [items[int(i * step)] for i in range(k)]
