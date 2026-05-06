"""Unit tests for the Retriever."""
from __future__ import annotations

import numpy as np

from agent.retrieval.retriever import Retriever
from vectorstore.base import Chunk


def test_retriever_returns_empty_for_empty_query(tmp_vector_store, fake_embedder):
    r = Retriever(embedder=fake_embedder, vector_store=tmp_vector_store)
    assert r.retrieve("") == []
    assert r.retrieve("   ") == []


def test_retriever_returns_top_k_hits(tmp_vector_store, fake_embedder):
    chunks = [
        Chunk(chunk_id=f"c{i}", document_id="doc1", text=f"alpha bravo {i}")
        for i in range(5)
    ]
    vectors = fake_embedder.embed([c.text for c in chunks])
    tmp_vector_store.add(chunks, vectors)

    r = Retriever(embedder=fake_embedder, vector_store=tmp_vector_store)
    hits = r.retrieve("alpha bravo 2", top_k=3)
    assert len(hits) == 3


def test_retriever_filters_by_document(tmp_vector_store, fake_embedder):
    chunks = [
        Chunk(chunk_id=f"a{i}", document_id="doc-A", text=f"foo {i}") for i in range(3)
    ] + [
        Chunk(chunk_id=f"b{i}", document_id="doc-B", text=f"bar {i}") for i in range(3)
    ]
    vectors = fake_embedder.embed([c.text for c in chunks])
    tmp_vector_store.add(chunks, vectors)

    r = Retriever(embedder=fake_embedder, vector_store=tmp_vector_store)
    hits = r.retrieve("anything", top_k=5, document_id="doc-B")
    assert hits
    assert all(h.chunk.document_id == "doc-B" for h in hits)
