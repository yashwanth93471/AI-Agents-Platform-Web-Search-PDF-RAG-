"""Pytest fixtures and shared test doubles.

Environment variables MUST be patched before importing config/app modules,
otherwise `config.settings` will capture real values at import time. We do
this at the top of conftest.py so it runs as soon as pytest loads it.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

# ------------------------------------------------------------------ #
# 1. Patch environment BEFORE any project imports.
# ------------------------------------------------------------------ #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_TEST_TMP = Path(tempfile.mkdtemp(prefix="ai_platform_tests_"))

os.environ.update(
    {
        "APP_ENV": "development",
        "LOG_LEVEL": "WARNING",
        "LOG_FORMAT": "text",
        "LLM_PROVIDER": "openai",
        "OPENAI_API_KEY": "test-key",
        "ANTHROPIC_API_KEY": "test-key",
        "TAVILY_API_KEY": "test-key",
        "EMBEDDING_DIM": "8",
        "VECTOR_STORE_DIR": str(_TEST_TMP / "vector_store"),
        "UPLOAD_DIR": str(_TEST_TMP / "uploads"),
        "CHUNK_SIZE": "200",
        "CHUNK_OVERLAP": "40",
        "MIN_CHUNK_CHARS": "10",
        # Disable rate limits for tests so we don't accidentally trip them.
        "RATE_LIMIT_ENABLED": "false",
        "STRICT_STARTUP_CHECKS": "true",
    }
)

# ------------------------------------------------------------------ #
# 2. Now safe to import project modules.
# ------------------------------------------------------------------ #
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


# ------------------------------------------------------------------ #
# Deterministic test doubles
# ------------------------------------------------------------------ #
class FakeEmbedder:
    """Hash-based embedder with stable vectors. No model download."""

    def __init__(self, dim: int = 8) -> None:
        self._dim = dim
        self.batch_size = 32

    @property
    def dimension(self) -> int:
        return self._dim

    def embed(self, texts):
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, t in enumerate(texts):
            rng = np.random.default_rng(abs(hash(t)) % (2**32))
            v = rng.standard_normal(self._dim).astype(np.float32)
            v /= np.linalg.norm(v) or 1.0
            out[i] = v
        return out

    def embed_one(self, text: str):
        return self.embed([text])[0]


class FakeLLMClient:
    """Echo-style LLM that gives a deterministic, parseable answer."""

    def __init__(self, response: str | None = None) -> None:
        self.response = response
        self.calls: list[list[dict]] = []

    def complete(self, messages, *, temperature=None, max_tokens=None):
        self.calls.append([{"role": m.role, "content": m.content} for m in messages])
        if self.response is not None:
            return self.response

        last = messages[-1].content
        if "ANSWER:" in last and "SUMMARY:" in last:
            return (
                "ANSWER:\nGrounded synthesised answer with citation [1].\n\n"
                "SUMMARY:\nBrief one-line summary."
            )
        return "Test answer based on context [1]."


class FakeSearchClient:
    def __init__(self, results=None) -> None:
        self.results = results or []
        self.calls: list[str] = []

    def search(self, query, max_results=None):
        self.calls.append(query)
        return list(self.results)


@pytest.fixture
def fake_embedder():
    return FakeEmbedder(dim=8)


@pytest.fixture
def fake_llm():
    return FakeLLMClient()


@pytest.fixture
def fake_search_client():
    return FakeSearchClient()


@pytest.fixture
def tmp_vector_store(tmp_path):
    from vectorstore.faiss_store import FAISSVectorStore
    return FAISSVectorStore(dim=8, store_dir=tmp_path / "vs")


# ------------------------------------------------------------------ #
# FastAPI test client with all dependencies overridden by fakes.
# ------------------------------------------------------------------ #
@pytest.fixture
def client(tmp_path, fake_embedder, fake_llm, fake_search_client):
    from agent.pdf_rag.agent import RAGAgent
    from agent.pdf_rag.chunker import Chunker
    from agent.pdf_rag.ingestion import PDFIngestor
    from agent.retrieval.retriever import Retriever
    from agent.web_search.agent import WebSearchAgent
    from agent.web_search.search_client import SearchResult
    from agent.web_search.synthesizer import AnswerSynthesizer
    from api.dependencies import rag_service_dep, search_service_dep
    from main import create_app
    from services.rag_service import RAGService
    from services.search_service import SearchService
    from vectorstore.faiss_store import FAISSVectorStore

    fake_search_client.results = [
        SearchResult(title="Doc", url="https://example.com", snippet="text", score=0.5),
    ]

    vector_store = FAISSVectorStore(dim=8, store_dir=tmp_path / "vs")

    search_svc = SearchService(
        agent=WebSearchAgent(fake_search_client, AnswerSynthesizer(fake_llm))
    )
    rag_svc = RAGService(
        ingestor=PDFIngestor(),
        chunker=Chunker(),
        embedder=fake_embedder,
        vector_store=vector_store,
        rag_agent=RAGAgent(
            retriever=Retriever(fake_embedder, vector_store),
            llm=fake_llm,
        ),
    )

    app = create_app()
    app.dependency_overrides[search_service_dep] = lambda: search_svc
    app.dependency_overrides[rag_service_dep] = lambda: rag_svc

    with TestClient(app) as test_client:
        test_client.rag_service = rag_svc
        yield test_client

    app.dependency_overrides.clear()
