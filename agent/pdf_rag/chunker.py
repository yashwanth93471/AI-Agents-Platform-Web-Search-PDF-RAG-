"""Sentence-aware chunker with overlap.

The chunker walks sentences and packs them into windows of approximately
`chunk_size` characters with `chunk_overlap` characters of carry-over.
This is *sentence-aware* (not embedding-similarity-based "semantic"
chunking) — it respects sentence boundaries so chunks remain readable and
useful for retrieval, without the cost of a tokeniser or a model-backed
boundary detector.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from config import settings
from utils.logger import get_logger

logger = get_logger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


@dataclass(frozen=True)
class TextChunk:
    text: str
    index: int
    start_char: int
    end_char: int


class Chunker:
    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        min_chunk_chars: int | None = None,
    ) -> None:
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        self.min_chunk_chars = min_chunk_chars or settings.min_chunk_chars

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")

    def split(self, text: str) -> list[TextChunk]:
        if not text or not text.strip():
            return []

        sentences = self._split_sentences(text)
        chunks: list[TextChunk] = []
        buffer: list[str] = []
        buffer_len = 0
        chunk_index = 0
        cursor = 0  # absolute character cursor into `text`
        chunk_start_char = 0

        for sentence in sentences:
            sentence_len = len(sentence) + 1  # +1 for joining space

            # Sentence alone exceeds chunk_size: hard-split it.
            if sentence_len > self.chunk_size:
                if buffer:
                    chunks.append(self._materialise(buffer, chunk_index, chunk_start_char))
                    chunk_index += 1
                    buffer, buffer_len = [], 0
                hard = self._hard_split(sentence, chunk_index, cursor)
                chunks.extend(hard)
                chunk_index += len(hard)
                cursor += sentence_len
                chunk_start_char = cursor
                continue

            if buffer_len + sentence_len > self.chunk_size and buffer:
                chunks.append(self._materialise(buffer, chunk_index, chunk_start_char))
                chunk_index += 1
                buffer, buffer_len = self._carry_overlap(buffer)
                chunk_start_char = cursor - buffer_len

            buffer.append(sentence)
            buffer_len += sentence_len
            cursor += sentence_len

        if buffer:
            chunks.append(self._materialise(buffer, chunk_index, chunk_start_char))

        # Drop chunks shorter than the configured minimum to avoid noise.
        chunks = [c for c in chunks if len(c.text) >= self.min_chunk_chars] or chunks
        logger.info(
            "Chunker produced %d chunks (size=%d overlap=%d) from %d chars",
            len(chunks), self.chunk_size, self.chunk_overlap, len(text),
        )
        return chunks

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        # Split on paragraph breaks first so paragraph boundaries are kept.
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        sentences: list[str] = []
        for p in paragraphs:
            sentences.extend(s.strip() for s in _SENTENCE_SPLIT_RE.split(p) if s.strip())
        return sentences

    def _materialise(self, buffer: list[str], index: int, start_char: int) -> TextChunk:
        text = " ".join(buffer).strip()
        return TextChunk(
            text=text,
            index=index,
            start_char=start_char,
            end_char=start_char + len(text),
        )

    def _carry_overlap(self, buffer: list[str]) -> tuple[list[str], int]:
        """Return the trailing sentences whose total length ≈ overlap."""
        if self.chunk_overlap == 0 or not buffer:
            return [], 0

        carry: list[str] = []
        carry_len = 0
        for sentence in reversed(buffer):
            sentence_len = len(sentence) + 1
            if carry_len + sentence_len > self.chunk_overlap and carry:
                break
            carry.insert(0, sentence)
            carry_len += sentence_len
        return carry, carry_len

    def _hard_split(self, sentence: str, base_index: int, base_offset: int) -> list[TextChunk]:
        out: list[TextChunk] = []
        step = self.chunk_size - self.chunk_overlap
        for i, start in enumerate(range(0, len(sentence), step)):
            piece = sentence[start : start + self.chunk_size]
            if not piece.strip():
                continue
            out.append(
                TextChunk(
                    text=piece,
                    index=base_index + i,
                    start_char=base_offset + start,
                    end_char=base_offset + start + len(piece),
                )
            )
        return out
