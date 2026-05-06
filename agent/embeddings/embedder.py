"""Sentence-transformer based embedder.

Wraps `sentence-transformers` so the rest of the app depends on a small,
stable interface. The model is lazy-loaded once per process and reused.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import numpy as np

from config import settings
from utils.logger import get_logger

logger = get_logger(__name__)


class Embedder:
    """Thin wrapper around a sentence-transformers model."""

    def __init__(self, model_name: str | None = None, batch_size: int | None = None) -> None:
        # Imported lazily so unit tests that mock the embedder don't pay the
        # multi-second model-load cost on import.
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name or settings.embedding_model
        self.batch_size = batch_size or settings.embedding_batch_size
        logger.info("Loading embedding model: %s", self.model_name)
        self._model = SentenceTransformer(self.model_name)
        self._dim = int(self._model.get_sentence_embedding_dimension())
        logger.info("Embedding model ready (dim=%d)", self._dim)

    @property
    def dimension(self) -> int:
        return self._dim

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Embed a batch of texts. Returns L2-normalised float32 vectors."""
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)

        vectors = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_one(self, text: str) -> np.ndarray:
        """Embed a single string and return a 1-D vector."""
        return self.embed([text])[0]


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """Return a process-wide embedder singleton."""
    return Embedder()
