"""Vector-store interface and shared data classes.

Defining the contract here lets the rest of the app remain agnostic to the
underlying engine. Swapping FAISS for Chroma is a matter of providing a
different `VectorStore` implementation.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class Chunk:
    """A single retrievable text fragment with metadata."""

    chunk_id: str
    document_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchHit:
    """A retrieval result: a chunk plus its similarity score."""

    chunk: Chunk
    score: float


class VectorStore(ABC):
    """Persistent vector index keyed by document/chunk metadata."""

    @abstractmethod
    def add(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None: ...

    @abstractmethod
    def search(
        self,
        query_vector: np.ndarray,
        top_k: int,
        document_id: str | None = None,
    ) -> list[SearchHit]: ...

    @abstractmethod
    def delete_document(self, document_id: str) -> int:
        """Remove all chunks belonging to `document_id`. Returns count removed."""

    @abstractmethod
    def list_documents(self) -> list[dict[str, Any]]:
        """Return summary metadata for indexed documents."""

    @abstractmethod
    def chunks_for_document(self, document_id: str) -> list[Chunk]:
        """Return all chunks belonging to `document_id`, in insertion order."""

    @abstractmethod
    def find_document_by_hash(self, content_hash: str) -> str | None:
        """Return an existing document_id for the given SHA-256, or None."""

    @abstractmethod
    def stats(self) -> dict[str, int]:
        """Return summary counts (documents, chunks)."""

    @abstractmethod
    def save(self) -> None: ...

    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def reset(self) -> None: ...
