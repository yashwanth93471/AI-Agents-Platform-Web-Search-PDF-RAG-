"""Retriever: turns a query string into ranked vector-store hits."""
from __future__ import annotations

from functools import lru_cache

from agent.embeddings import Embedder, get_embedder
from config import settings
from utils.logger import get_logger
from vectorstore import SearchHit, VectorStore, get_vector_store

logger = get_logger(__name__)


class Retriever:
    """Embedding-based retriever over a `VectorStore`."""

    def __init__(self, embedder: Embedder, vector_store: VectorStore) -> None:
        self.embedder = embedder
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        document_id: str | None = None,
    ) -> list[SearchHit]:
        if not query or not query.strip():
            return []

        k = top_k or settings.vector_top_k
        vector = self.embedder.embed_one(query)
        hits = self.vector_store.search(vector, top_k=k, document_id=document_id)

        logger.info(
            "Retrieval: query_len=%d top_k=%d document=%s -> %d hits",
            len(query), k, document_id, len(hits),
        )
        return hits


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    return Retriever(embedder=get_embedder(), vector_store=get_vector_store())
