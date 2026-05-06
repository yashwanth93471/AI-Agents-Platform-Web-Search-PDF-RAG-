"""Unit tests for the RAG agent and summariser."""
from __future__ import annotations

import pytest

from agent.pdf_rag.agent import RAGAgent
from agent.pdf_rag.summarizer import Summarizer
from agent.retrieval.retriever import Retriever
from vectorstore.base import Chunk


def _seed_store(store, embedder, doc_id="doc-1", n=4):
    chunks = [
        Chunk(
            chunk_id=f"{doc_id}:{i}",
            document_id=doc_id,
            text=f"Important fact {i}: the answer involves topic {i}.",
            metadata={"filename": "x.pdf", "chunk_index": i},
        )
        for i in range(n)
    ]
    store.add(chunks, embedder.embed([c.text for c in chunks]))


def test_rag_agent_rejects_empty_query(tmp_vector_store, fake_embedder, fake_llm):
    retriever = Retriever(fake_embedder, tmp_vector_store)
    agent = RAGAgent(retriever=retriever, llm=fake_llm)
    with pytest.raises(ValueError):
        agent.answer("")


def test_rag_agent_returns_grounded_answer(tmp_vector_store, fake_embedder, fake_llm):
    _seed_store(tmp_vector_store, fake_embedder)
    retriever = Retriever(fake_embedder, tmp_vector_store)
    agent = RAGAgent(retriever=retriever, llm=fake_llm)

    result = agent.answer("What is fact 2?", top_k=3)
    assert result.used_context
    assert result.sources, "Expected at least one source."
    assert all("preview" in s for s in result.sources)


def test_rag_agent_no_results_returns_canned_response(tmp_vector_store, fake_embedder, fake_llm):
    retriever = Retriever(fake_embedder, tmp_vector_store)
    agent = RAGAgent(retriever=retriever, llm=fake_llm)

    result = agent.answer("anything")
    assert not result.used_context
    assert result.sources == []
    assert "does not contain" in result.answer.lower()


def test_summarizer_uses_indexed_chunks(tmp_vector_store, fake_embedder, fake_llm):
    fake_llm.response = "Overview: doc summary.\nKey points:\n- A\nConclusion: ok."
    _seed_store(tmp_vector_store, fake_embedder, doc_id="doc-S", n=6)
    summary = Summarizer(tmp_vector_store, fake_llm).summarize("doc-S")
    assert "doc summary" in summary


def test_summarizer_raises_for_unknown_doc(tmp_vector_store, fake_llm):
    with pytest.raises(ValueError):
        Summarizer(tmp_vector_store, fake_llm).summarize("missing")
