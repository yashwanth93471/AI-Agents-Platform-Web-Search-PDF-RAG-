"""Post-hoc citation verification for RAG answers.

Goal: detect two failure modes that the prompt alone cannot prevent —
  * the LLM cites an index that doesn't exist (off-by-one, fabrication),
  * the LLM cites a real chunk that isn't actually relevant to the answer.

We parse `[n]` markers from the answer, validate ranges, and compute a
cosine similarity between the answer text and each cited chunk. Any cited
chunk below the configured threshold is flagged as low-confidence. The
result is attached to the response and (separately) logged for monitoring.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from agent.embeddings import Embedder
from utils.logger import get_logger
from vectorstore import SearchHit

logger = get_logger(__name__)

_CITATION_RE = re.compile(r"\[(\d+)\]")


@dataclass
class CitationCheck:
    cited_indices: list[int] = field(default_factory=list)
    invalid_indices: list[int] = field(default_factory=list)
    low_confidence_indices: list[int] = field(default_factory=list)
    similarities: dict[int, float] = field(default_factory=dict)


class CitationVerifier:
    def __init__(self, embedder: Embedder, threshold: float = 0.3) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        self.embedder = embedder
        self.threshold = threshold

    def verify(self, answer: str, hits: Sequence[SearchHit]) -> CitationCheck:
        if not answer or not hits:
            return CitationCheck()

        cited = self._parse_citations(answer)
        max_index = len(hits)

        invalid = sorted({n for n in cited if n < 1 or n > max_index})
        valid_unique = sorted({n for n in cited if 1 <= n <= max_index})

        if not valid_unique:
            return CitationCheck(
                cited_indices=cited,
                invalid_indices=invalid,
            )

        try:
            answer_vec = self.embedder.embed_one(answer)
            chunk_texts = [hits[n - 1].chunk.text for n in valid_unique]
            chunk_vecs = self.embedder.embed(chunk_texts)
        except Exception as exc:  # noqa: BLE001 - never break the request on this
            logger.warning("citation_verification_skipped reason=%s", exc)
            return CitationCheck(
                cited_indices=cited,
                invalid_indices=invalid,
            )

        similarities: dict[int, float] = {}
        low_conf: list[int] = []
        for n, vec in zip(valid_unique, chunk_vecs):
            sim = float(np.dot(answer_vec, vec))
            similarities[n] = round(sim, 4)
            if sim < self.threshold:
                low_conf.append(n)

        if invalid or low_conf:
            logger.warning(
                "citation_check invalid=%s low_confidence=%s sims=%s",
                invalid, low_conf, similarities,
            )

        return CitationCheck(
            cited_indices=cited,
            invalid_indices=invalid,
            low_confidence_indices=low_conf,
            similarities=similarities,
        )

    @staticmethod
    def _parse_citations(answer: str) -> list[int]:
        return [int(m) for m in _CITATION_RE.findall(answer)]
