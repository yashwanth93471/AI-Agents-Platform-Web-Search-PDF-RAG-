"""Tests for the citation verifier."""
from __future__ import annotations

import numpy as np

from utils.citation import CitationVerifier
from vectorstore.base import Chunk, SearchHit


def _hit(text: str, doc_id: str = "d1", idx: int = 0) -> SearchHit:
    return SearchHit(
        chunk=Chunk(chunk_id=f"{doc_id}:{idx}", document_id=doc_id, text=text),
        score=1.0,
    )


def test_verifier_returns_empty_for_no_hits(fake_embedder):
    v = CitationVerifier(fake_embedder)
    out = v.verify("Some answer [1].", [])
    assert out.cited_indices == []
    assert out.invalid_indices == []
    assert out.low_confidence_indices == []


def test_verifier_flags_invalid_indices(fake_embedder):
    v = CitationVerifier(fake_embedder)
    hits = [_hit("alpha"), _hit("bravo")]
    out = v.verify("Cites real and fake [1] [2] [9].", hits)
    assert 9 in out.invalid_indices
    assert 1 not in out.invalid_indices
    assert 2 not in out.invalid_indices


def test_verifier_flags_low_confidence(monkeypatch, fake_embedder):
    # Threshold = 0.99 forces "low confidence" for anything but identical text.
    v = CitationVerifier(fake_embedder, threshold=0.99)
    hits = [_hit("completely unrelated content")]
    out = v.verify("Different topic entirely [1].", hits)
    assert 1 in out.low_confidence_indices
    assert out.similarities[1] < 0.99


def test_verifier_passes_high_confidence(fake_embedder):
    v = CitationVerifier(fake_embedder, threshold=0.0)  # always pass
    hits = [_hit("alpha bravo")]
    out = v.verify("Answer [1].", hits)
    assert out.low_confidence_indices == []
    assert 1 in out.similarities


def test_verifier_dedupes_repeated_citations(fake_embedder):
    v = CitationVerifier(fake_embedder, threshold=0.0)
    hits = [_hit("a"), _hit("b")]
    out = v.verify("Multi cite [1] [1] [2] [2].", hits)
    assert sorted(out.similarities.keys()) == [1, 2]
    # cited_indices preserves duplicates (raw parse), similarities deduped.
    assert out.cited_indices.count(1) == 2
    assert out.cited_indices.count(2) == 2
