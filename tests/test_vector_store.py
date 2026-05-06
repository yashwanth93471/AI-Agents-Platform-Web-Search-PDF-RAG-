"""Unit tests for FAISS vector store: add, search, delete, persistence."""
from __future__ import annotations

import numpy as np

from vectorstore.base import Chunk
from vectorstore.faiss_store import FAISSVectorStore


def _vec(seed: int, dim: int = 8) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / (np.linalg.norm(v) or 1.0)


def _make_chunks(prefix: str, n: int, doc_id: str = "doc-1") -> list[Chunk]:
    return [
        Chunk(
            chunk_id=f"{prefix}:{i}",
            document_id=doc_id,
            text=f"{prefix} chunk {i}",
            metadata={"i": i},
        )
        for i in range(n)
    ]


def test_add_and_search(tmp_path):
    store = FAISSVectorStore(dim=8, store_dir=tmp_path / "vs")
    chunks = _make_chunks("a", 5)
    vectors = np.stack([_vec(i) for i in range(5)])
    store.add(chunks, vectors)

    hits = store.search(vectors[2], top_k=3)
    assert len(hits) == 3
    assert hits[0].chunk.chunk_id == "a:2"  # exact match → highest score


def test_search_filter_by_document(tmp_path):
    store = FAISSVectorStore(dim=8, store_dir=tmp_path / "vs")
    store.add(_make_chunks("a", 3, doc_id="doc-A"), np.stack([_vec(i) for i in range(3)]))
    store.add(_make_chunks("b", 3, doc_id="doc-B"), np.stack([_vec(10 + i) for i in range(3)]))

    hits = store.search(_vec(11), top_k=2, document_id="doc-B")
    assert hits
    assert all(h.chunk.document_id == "doc-B" for h in hits)


def test_delete_document_rebuilds_index(tmp_path):
    store = FAISSVectorStore(dim=8, store_dir=tmp_path / "vs")
    store.add(_make_chunks("a", 3, doc_id="doc-A"), np.stack([_vec(i) for i in range(3)]))
    store.add(_make_chunks("b", 2, doc_id="doc-B"), np.stack([_vec(10 + i) for i in range(2)]))

    removed = store.delete_document("doc-A")
    assert removed == 3

    hits = store.search(_vec(10), top_k=5)
    assert all(h.chunk.document_id == "doc-B" for h in hits)


def test_persistence_round_trip(tmp_path):
    store = FAISSVectorStore(dim=8, store_dir=tmp_path / "vs")
    store.add(_make_chunks("a", 4), np.stack([_vec(i) for i in range(4)]))
    store.save()

    store2 = FAISSVectorStore(dim=8, store_dir=tmp_path / "vs")
    hits = store2.search(_vec(1), top_k=2)
    assert hits[0].chunk.chunk_id == "a:1"
    assert len(store2.list_documents()) == 1


def test_search_empty_store_returns_empty(tmp_path):
    store = FAISSVectorStore(dim=8, store_dir=tmp_path / "vs")
    assert store.search(_vec(0), top_k=3) == []
