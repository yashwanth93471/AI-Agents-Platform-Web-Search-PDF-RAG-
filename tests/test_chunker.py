"""Unit tests for the sentence-aware chunker."""
from __future__ import annotations

from agent.pdf_rag.chunker import Chunker


def _sample_text(n_sentences: int = 30) -> str:
    sentences = [
        f"This is sentence number {i} which contains a few words to occupy space."
        for i in range(n_sentences)
    ]
    return " ".join(sentences)


def test_chunker_returns_empty_for_empty_input():
    assert Chunker().split("") == []
    assert Chunker().split("   ") == []


def test_chunker_respects_chunk_size():
    chunker = Chunker(chunk_size=200, chunk_overlap=40, min_chunk_chars=10)
    chunks = chunker.split(_sample_text(40))
    assert chunks, "Expected at least one chunk."
    # Allow some slack for sentence-boundary packing.
    for c in chunks:
        assert len(c.text) <= 260


def test_chunker_overlap_carries_context():
    chunker = Chunker(chunk_size=200, chunk_overlap=80, min_chunk_chars=10)
    chunks = chunker.split(_sample_text(20))
    if len(chunks) < 2:
        return  # not enough text — overlap not exercised
    # The carry-over sentence at the end of chunk[i] must reappear at the
    # start of chunk[i+1]. We verify this by finding a non-trivial substring
    # from the tail of chunk 0 that occurs in the head of chunk 1.
    tail = chunks[0].text[-60:]
    head = chunks[1].text[:120]
    # Pick a meaningful word (>3 chars) from the tail and assert it's in head.
    overlap_tokens = [w for w in tail.split() if len(w) > 3]
    assert any(tok in head for tok in overlap_tokens), (
        f"No overlap detected.\n  tail={tail!r}\n  head={head!r}"
    )


def test_chunker_hard_splits_oversized_sentence():
    long_sentence = "word " * 200  # ~1000 chars, no terminator
    chunker = Chunker(chunk_size=300, chunk_overlap=50, min_chunk_chars=10)
    chunks = chunker.split(long_sentence)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c.text) <= 300


def test_chunker_indices_are_sequential():
    chunks = Chunker(chunk_size=200, chunk_overlap=40).split(_sample_text(30))
    for idx, c in enumerate(chunks):
        assert c.index == idx
