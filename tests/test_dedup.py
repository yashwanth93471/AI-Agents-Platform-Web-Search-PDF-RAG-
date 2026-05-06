"""Tests for content-hash deduplication on PDF upload."""
from __future__ import annotations

import pytest

from agent.pdf_rag.agent import RAGAgent
from agent.pdf_rag.chunker import Chunker
from agent.pdf_rag.ingestion import PDFIngestor
from agent.retrieval.retriever import Retriever
from services.rag_service import RAGService
from vectorstore.faiss_store import FAISSVectorStore


@pytest.fixture
def rag_service(tmp_path, fake_embedder, fake_llm):
    vs = FAISSVectorStore(dim=8, store_dir=tmp_path / "vs")
    return RAGService(
        ingestor=PDFIngestor(),
        chunker=Chunker(),
        embedder=fake_embedder,
        vector_store=vs,
        rag_agent=RAGAgent(retriever=Retriever(fake_embedder, vs), llm=fake_llm),
    )


class _StubIngestor:
    """Bypass PDF parsing; produce deterministic text per filename."""

    def __init__(self, text: str = "Sentence one. Sentence two. Sentence three."):
        self._text = text

    def extract(self, path):
        from agent.pdf_rag.ingestion import IngestionResult
        return IngestionResult(text=self._text, page_count=1, char_count=len(self._text))


def _pdf_bytes(payload: bytes) -> bytes:
    return b"%PDF-1.4\n" + payload + b"\n%%EOF\n"


def test_duplicate_upload_returns_existing_document(rag_service, monkeypatch):
    # Use a stub ingestor so we don't depend on real PDF parsing.
    monkeypatch.setattr(rag_service, "_ingestor", _StubIngestor())

    payload = _pdf_bytes(b"identical content")
    first = rag_service.upload_pdf(payload, "doc.pdf")
    second = rag_service.upload_pdf(payload, "doc-renamed.pdf")

    assert first.deduplicated is False
    assert second.deduplicated is True
    assert first.document_id == second.document_id
    assert first.chunk_count == second.chunk_count

    # No new chunks were added on the second upload.
    docs = rag_service.list_documents()
    assert len(docs) == 1


def test_distinct_uploads_get_different_ids(rag_service, monkeypatch):
    monkeypatch.setattr(rag_service, "_ingestor", _StubIngestor())

    a = rag_service.upload_pdf(_pdf_bytes(b"file A"), "a.pdf")
    b = rag_service.upload_pdf(_pdf_bytes(b"file B"), "b.pdf")

    assert a.document_id != b.document_id
    assert a.deduplicated is False
    assert b.deduplicated is False
    assert len(rag_service.list_documents()) == 2
