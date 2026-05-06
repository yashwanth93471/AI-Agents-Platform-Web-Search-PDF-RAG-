"""End-to-end RAG agent: retrieve relevant chunks then synthesise an answer.

After synthesis, citations are post-hoc verified against the retrieved
chunks so callers can detect off-by-one references and low-similarity
quotes that the strict prompt may have failed to prevent.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from agent.llm import ChatMessage, LLMClient, get_llm_client
from agent.llm.prompts import (
    RAG_QA_SYSTEM,
    RAG_QA_USER_TEMPLATE,
    format_numbered_block,
)
from agent.retrieval import Retriever, get_retriever
from config import settings
from utils.citation import CitationCheck, CitationVerifier
from utils.logger import get_logger
from vectorstore import SearchHit

logger = get_logger(__name__)


@dataclass
class RAGAnswer:
    answer: str
    sources: list[dict[str, Any]]
    used_context: bool
    citation_check: CitationCheck = field(default_factory=CitationCheck)


class RAGAgent:
    def __init__(
        self,
        retriever: Retriever,
        llm: LLMClient,
        verifier: CitationVerifier | None = None,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.verifier = verifier or CitationVerifier(
            embedder=retriever.embedder,
            threshold=settings.citation_threshold,
        )

    def answer(
        self,
        query: str,
        document_id: str | None = None,
        top_k: int | None = None,
    ) -> RAGAnswer:
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")

        hits = self.retriever.retrieve(query, top_k=top_k, document_id=document_id)
        if not hits:
            logger.info(
                "rag_no_hits query_len=%d document=%s",
                len(query), document_id,
            )
            return RAGAnswer(
                answer=(
                    "The document does not contain enough information to answer "
                    "this question."
                ),
                sources=[],
                used_context=False,
            )

        context_block = format_numbered_block([h.chunk.text for h in hits])
        messages = [
            ChatMessage("system", RAG_QA_SYSTEM),
            ChatMessage(
                "user",
                RAG_QA_USER_TEMPLATE.format(query=query.strip(), context_block=context_block),
            ),
        ]
        answer_text = self.llm.complete(messages).strip()

        check = self.verifier.verify(answer_text, hits)
        if check.invalid_indices or check.low_confidence_indices:
            logger.warning(
                "rag_citation_warning query_preview=%r invalid=%s low_conf=%s",
                query[:80], check.invalid_indices, check.low_confidence_indices,
            )

        return RAGAnswer(
            answer=answer_text,
            sources=[self._source_payload(i, h) for i, h in enumerate(hits, start=1)],
            used_context=True,
            citation_check=check,
        )

    @staticmethod
    def _source_payload(index: int, hit: SearchHit) -> dict[str, Any]:
        return {
            "index": index,
            "chunk_id": hit.chunk.chunk_id,
            "document_id": hit.chunk.document_id,
            "score": round(hit.score, 4),
            "preview": hit.chunk.text[:280],
            "metadata": hit.chunk.metadata,
        }


@lru_cache(maxsize=1)
def get_rag_agent() -> RAGAgent:
    return RAGAgent(retriever=get_retriever(), llm=get_llm_client())
