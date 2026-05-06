"""End-to-end demo of Challenge A (web search) and Challenge B (PDF RAG).

Runs the production FastAPI app via TestClient, but injects fake upstreams
(LLM, Tavily) so it works without API keys. Every request still flows
through the real routes, services, agents, schemas, validators,
middleware, and exception handlers — only the network calls are stubbed.

Usage:
    python demo.py
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

# Patch env BEFORE any project import (mirrors tests/conftest.py).
_TMP = Path(tempfile.mkdtemp(prefix="ai_demo_"))
os.environ.update(
    {
        "APP_ENV": "development",
        "LOG_LEVEL": "WARNING",
        "LOG_FORMAT": "text",
        "LLM_PROVIDER": "openai",
        "OPENAI_API_KEY": "demo",
        "TAVILY_API_KEY": "demo",
        "EMBEDDING_DIM": "8",
        "VECTOR_STORE_DIR": str(_TMP / "vector_store"),
        "UPLOAD_DIR": str(_TMP / "uploads"),
        "CHUNK_SIZE": "200",
        "CHUNK_OVERLAP": "40",
        "MIN_CHUNK_CHARS": "10",
        "RATE_LIMIT_ENABLED": "false",
    }
)

import numpy as np
from fastapi.testclient import TestClient

from agent.pdf_rag.agent import RAGAgent
from agent.pdf_rag.chunker import Chunker
from agent.pdf_rag.ingestion import IngestionResult
from agent.retrieval.retriever import Retriever
from agent.web_search.agent import WebSearchAgent
from agent.web_search.search_client import SearchResult
from agent.web_search.synthesizer import AnswerSynthesizer
from api.dependencies import rag_service_dep, search_service_dep
from main import create_app
from services.rag_service import RAGService
from services.search_service import SearchService
from vectorstore.faiss_store import FAISSVectorStore


# ----------------------- Fake upstreams ----------------------- #
class FakeEmbedder:
    def __init__(self, dim: int = 8):
        self._dim = dim
        self.batch_size = 32
    @property
    def dimension(self): return self._dim
    def embed(self, texts):
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, t in enumerate(texts):
            rng = np.random.default_rng(abs(hash(t)) % (2**32))
            v = rng.standard_normal(self._dim).astype(np.float32)
            v /= np.linalg.norm(v) or 1.0
            out[i] = v
        return out
    def embed_one(self, text): return self.embed([text])[0]


class FakeLLMClient:
    """Returns realistic, format-compliant responses based on the prompt."""
    def complete(self, messages, *, temperature=None, max_tokens=None):
        last = messages[-1].content
        if "ANSWER:" in last and "SUMMARY:" in last:
            # Web search prompt
            return (
                "ANSWER:\nThe iPhone 17 Pro launched in September 2025 with a "
                "redesigned camera bar, an A19 Pro chip, and titanium frame [1]. "
                "Reviewers highlighted improved battery life and a brighter "
                "display compared to the iPhone 16 Pro [2].\n\n"
                "SUMMARY:\nApple's iPhone 17 Pro debuted in Sept 2025 with the "
                "A19 Pro chip, better battery, and a new camera bar design."
            )
        if "Overview:" in last or "Key points:" in last:
            # Summary prompt
            return (
                "Overview: The document describes a two-stage retrieval pipeline "
                "for grounded question answering.\n\n"
                "Key points:\n"
                "- BM25 candidate generation followed by cross-encoder reranking.\n"
                "- Citation-aware prompting with refusal on empty context.\n"
                "- FAISS-backed vector store with on-disk persistence.\n\n"
                "Conclusion: The proposed pipeline reduces hallucination "
                "compared to single-stage retrieval baselines."
            )
        # RAG QA prompt
        return (
            "The document proposes a two-stage retrieval pipeline that "
            "first prunes candidates with BM25 and then re-ranks them using "
            "a cross-encoder before passing the top-k chunks to the LLM [1][2]."
        )


class FakeTavilyClient:
    def search(self, query, max_results=None):
        return [
            SearchResult(
                title="Apple unveils iPhone 17 Pro",
                url="https://www.apple.com/newsroom/iphone-17-pro",
                snippet="Apple announced the iPhone 17 Pro featuring the A19 Pro chip, a redesigned camera bar, and a titanium frame.",
                score=0.93,
            ),
            SearchResult(
                title="iPhone 17 Pro review: incremental but impressive",
                url="https://www.theverge.com/iphone-17-pro-review",
                snippet="Reviewers praised the brighter display, improved battery life, and refined camera system over last year's model.",
                score=0.87,
            ),
        ][: (max_results or 5)]


class StubIngestor:
    """Bypass real PDF parsing — returns a hard-coded body for the demo."""
    def extract(self, _path):
        text = (
            "This paper introduces a two-stage retrieval architecture for "
            "grounded question answering. The first stage uses BM25 to "
            "generate candidate passages efficiently. The second stage "
            "applies a cross-encoder re-ranker to score relevance. "
            "We evaluate the approach on three open-domain QA benchmarks. "
            "Results show consistent gains over single-stage baselines. "
            "We further analyse failure modes and discuss tradeoffs. "
            "Persistent vector storage is implemented using FAISS. "
            "The system supports per-document filtered retrieval. "
            "Citation-aware prompting reduces hallucination rates."
        )
        return IngestionResult(text=text, page_count=4, char_count=len(text))


# ----------------------- Build the app ----------------------- #
def build_client():
    embedder = FakeEmbedder()
    llm = FakeLLMClient()
    vs = FAISSVectorStore(dim=8, store_dir=_TMP / "vs")

    search_svc = SearchService(
        agent=WebSearchAgent(FakeTavilyClient(), AnswerSynthesizer(llm))
    )
    rag_svc = RAGService(
        ingestor=StubIngestor(),
        chunker=Chunker(),
        embedder=embedder,
        vector_store=vs,
        rag_agent=RAGAgent(retriever=Retriever(embedder, vs), llm=llm),
    )

    app = create_app()
    app.dependency_overrides[search_service_dep] = lambda: search_svc
    app.dependency_overrides[rag_service_dep] = lambda: rag_svc
    return TestClient(app)


def banner(title):
    line = "=" * 70
    print(f"\n{line}\n  {title}\n{line}")


def show(label, response):
    print(f"\n[{response.status_code}] {label}")
    print(f"X-Request-ID: {response.headers.get('X-Request-ID', '-')}")
    try:
        print(json.dumps(response.json(), indent=2)[:2000])
    except Exception:
        print(response.text[:2000])


def main():
    client = build_client()

    banner("HEALTH CHECK (shared)")
    show("GET /health", client.get("/health"))

    banner("CHALLENGE A — WEB SEARCH AGENT")
    show(
        "POST /search",
        client.post(
            "/search",
            json={"query": "what was announced for the iPhone 17 Pro"},
        ),
    )

    banner("CHALLENGE B — PDF RAG")

    # 1. Upload a synthetic PDF (passes magic-header check; stub ingestor handles parsing)
    pdf_bytes = b"%PDF-1.4\nfake-but-valid-header\n%%EOF\n"
    upload = client.post(
        "/upload-pdf",
        files={"file": ("two_stage_retrieval.pdf", pdf_bytes, "application/pdf")},
    )
    show("POST /upload-pdf (1st time)", upload)
    document_id = upload.json()["document_id"]

    # 2. Re-upload the same file → dedup
    show(
        "POST /upload-pdf (same bytes — dedup)",
        client.post(
            "/upload-pdf",
            files={"file": ("renamed.pdf", pdf_bytes, "application/pdf")},
        ),
    )

    # 3. List documents
    show("GET /documents", client.get("/documents"))

    # 4. Ask a grounded question
    show(
        "POST /ask",
        client.post(
            "/ask",
            json={
                "query": "What does the paper propose?",
                "document_id": document_id,
                "top_k": 3,
            },
        ),
    )

    # 5. Summarise
    show(
        "POST /summarize",
        client.post("/summarize", json={"document_id": document_id}),
    )

    # 6. Validation showcase: bad PDF
    show(
        "POST /upload-pdf (invalid bytes — 400)",
        client.post(
            "/upload-pdf",
            files={"file": ("bad.pdf", b"not a pdf", "application/pdf")},
        ),
    )

    # 7. Validation showcase: query too short
    show("POST /search (validation 422)", client.post("/search", json={"query": "x"}))

    print("\nAll endpoints exercised successfully.\n")


if __name__ == "__main__":
    main()
