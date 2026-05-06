"""Service: PDF ingestion + RAG QA + summarisation.

Handles upload validation, persistence, chunking, embedding, indexing, and
delegates QA / summarisation to the RAG agent / summariser. Performs
content-hash deduplication so re-uploading the same PDF returns the
existing `document_id` instead of re-indexing.
"""
from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from agent.embeddings import Embedder, get_embedder
from agent.pdf_rag import (
    Chunker,
    PDFIngestor,
    RAGAgent,
    RAGAnswer,
    Summarizer,
    get_rag_agent,
)
from utils.logger import get_logger
from utils.pdf_utils import persist_pdf, validate_pdf_bytes
from vectorstore import Chunk, VectorStore, get_vector_store

logger = get_logger(__name__)


@dataclass
class UploadResult:
    document_id: str
    filename: str
    page_count: int
    chunk_count: int
    char_count: int
    deduplicated: bool = False


class RAGService:
    def __init__(
        self,
        ingestor: PDFIngestor,
        chunker: Chunker,
        embedder: Embedder,
        vector_store: VectorStore,
        rag_agent: RAGAgent,
    ) -> None:
        self._ingestor = ingestor
        self._chunker = chunker
        self._embedder = embedder
        self._vector_store = vector_store
        self._rag_agent = rag_agent

    # -------------------------- Upload / index -------------------------- #
    def upload_pdf(self, content: bytes, filename: str) -> UploadResult:
        validate_pdf_bytes(content, filename)

        # Content-hash dedup: skip ingestion if the exact bytes are indexed.
        content_hash = hashlib.sha256(content).hexdigest()
        existing_id = self._vector_store.find_document_by_hash(content_hash)
        if existing_id:
            chunks = self._vector_store.chunks_for_document(existing_id)
            existing_filename = (
                chunks[0].metadata.get("filename") if chunks else filename
            )
            logger.info(
                "pdf_dedup hit document_id=%s filename=%s chunks=%d",
                existing_id, existing_filename, len(chunks),
            )
            return UploadResult(
                document_id=existing_id,
                filename=existing_filename or filename,
                page_count=int(chunks[0].metadata.get("page_count", 0)) if chunks else 0,
                chunk_count=len(chunks),
                char_count=sum(len(c.text) for c in chunks),
                deduplicated=True,
            )

        path = persist_pdf(content, filename)
        try:
            ingestion = self._ingestor.extract(path)
        except Exception:
            self._safe_unlink(path)
            raise

        chunks = self._chunker.split(ingestion.text)
        if not chunks:
            self._safe_unlink(path)
            raise ValueError(
                f"PDF '{filename}' produced no usable chunks after cleaning."
            )

        document_id = uuid.uuid4().hex
        store_chunks = [
            Chunk(
                chunk_id=f"{document_id}:{c.index}",
                document_id=document_id,
                text=c.text,
                metadata={
                    "filename": filename,
                    "saved_path": str(path),
                    "chunk_index": c.index,
                    "start_char": c.start_char,
                    "end_char": c.end_char,
                    "content_hash": content_hash,
                    "page_count": ingestion.page_count,
                },
            )
            for c in chunks
        ]
        vectors = self._embedder.embed([c.text for c in store_chunks])
        self._vector_store.add(store_chunks, vectors)
        try:
            self._vector_store.save()
        except OSError as exc:
            logger.exception(
                "vector_store_save_failed document_id=%s err=%s", document_id, exc,
            )
            # Best-effort: roll back the in-memory add to keep state consistent.
            self._vector_store.delete_document(document_id)
            self._safe_unlink(path)
            raise

        logger.info(
            "pdf_indexed document_id=%s filename=%s pages=%d chunks=%d hash=%s",
            document_id, filename, ingestion.page_count, len(store_chunks),
            content_hash[:12],
        )
        return UploadResult(
            document_id=document_id,
            filename=filename,
            page_count=ingestion.page_count,
            chunk_count=len(store_chunks),
            char_count=ingestion.char_count,
            deduplicated=False,
        )

    # ------------------------------- Ask ------------------------------- #
    def ask(self, query: str, document_id: str | None = None, top_k: int | None = None) -> RAGAnswer:
        return self._rag_agent.answer(query=query, document_id=document_id, top_k=top_k)

    # ----------------------------- Summary ----------------------------- #
    def summarize(self, document_id: str) -> str:
        # Reuse the LLM already injected into the RAG agent so dependency
        # injection / test fakes apply uniformly across ask + summarize.
        llm = self._rag_agent.llm
        summarizer = Summarizer(vector_store=self._vector_store, llm=llm)
        return summarizer.summarize(document_id)

    # ------------------------ Document management ----------------------- #
    def list_documents(self) -> list[dict[str, Any]]:
        return self._vector_store.list_documents()

    def delete_document(self, document_id: str) -> int:
        removed = self._vector_store.delete_document(document_id)
        if removed:
            self._vector_store.save()
        return removed

    def stats(self) -> dict[str, int]:
        return self._vector_store.stats()

    # ------------------------------- Misc ------------------------------ #
    @staticmethod
    def _safe_unlink(path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("unlink_failed path=%s err=%s", path, exc)


@lru_cache(maxsize=1)
def get_rag_service() -> RAGService:
    return RAGService(
        ingestor=PDFIngestor(),
        chunker=Chunker(),
        embedder=get_embedder(),
        vector_store=get_vector_store(),
        rag_agent=get_rag_agent(),
    )
