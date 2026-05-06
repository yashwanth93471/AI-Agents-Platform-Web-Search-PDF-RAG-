"""FAISS-backed vector store with on-disk persistence.

Vectors are stored in a flat inner-product index. Embedders are expected to
return L2-normalised vectors so inner-product equals cosine similarity.

Metadata is persisted alongside the FAISS index in a JSON sidecar so we can
reconstruct chunk → document mappings on reload. For large corpora a proper
DB would be wiser; the JSON sidecar is intentional simplicity for take-home
scope.
"""
from __future__ import annotations

import json
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import faiss
import numpy as np

from config import settings
from utils.logger import get_logger
from vectorstore.base import Chunk, SearchHit, VectorStore

logger = get_logger(__name__)

_INDEX_FILE = "index.faiss"
_META_FILE = "metadata.json"


class FAISSVectorStore(VectorStore):
    def __init__(
        self,
        dim: int | None = None,
        store_dir: Path | None = None,
    ) -> None:
        self.dim = dim or settings.embedding_dim
        self.store_dir = (store_dir or settings.vector_store_dir).resolve()
        self.store_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._index: faiss.Index = faiss.IndexFlatIP(self.dim)
        # Parallel arrays: index position -> chunk metadata.
        self._chunks: list[Chunk] = []

        self.load()

    # ------------------------------------------------------------------ #
    # Mutation
    # ------------------------------------------------------------------ #
    def add(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors length mismatch")
        if vectors.size == 0:
            return
        if vectors.shape[1] != self.dim:
            raise ValueError(
                f"vector dim {vectors.shape[1]} != index dim {self.dim}"
            )

        with self._lock:
            self._index.add(vectors.astype(np.float32))
            self._chunks.extend(chunks)
        logger.info(
            "Indexed %d chunks (total=%d) for documents=%s",
            len(chunks),
            len(self._chunks),
            sorted({c.document_id for c in chunks}),
        )

    def delete_document(self, document_id: str) -> int:
        """Remove all chunks for a document and rebuild the FAISS index.

        Flat indexes don't support in-place removal of arbitrary ids, so we
        rebuild. Acceptable for take-home scope; for production with many
        deletes use IndexIDMap2 + ID-based remove or a tombstone approach.
        """
        with self._lock:
            keep_mask = [c.document_id != document_id for c in self._chunks]
            removed = len(self._chunks) - sum(keep_mask)
            if removed == 0:
                return 0

            kept_chunks = [c for c, k in zip(self._chunks, keep_mask) if k]

            if kept_chunks:
                vectors = self._reconstruct_vectors(keep_mask)
                new_index = faiss.IndexFlatIP(self.dim)
                new_index.add(vectors)
                self._index = new_index
                self._chunks = kept_chunks
            else:
                self._index = faiss.IndexFlatIP(self.dim)
                self._chunks = []

        logger.info("Removed %d chunks for document %s", removed, document_id)
        return removed

    def reset(self) -> None:
        with self._lock:
            self._index = faiss.IndexFlatIP(self.dim)
            self._chunks = []
        self.save()
        logger.info("Vector store reset.")

    # ------------------------------------------------------------------ #
    # Search
    # ------------------------------------------------------------------ #
    def search(
        self,
        query_vector: np.ndarray,
        top_k: int,
        document_id: str | None = None,
    ) -> list[SearchHit]:
        if self._index.ntotal == 0:
            return []

        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)
        if query_vector.shape[1] != self.dim:
            raise ValueError(
                f"query dim {query_vector.shape[1]} != index dim {self.dim}"
            )

        # When filtering by document we may need more candidates than top_k.
        candidate_k = top_k * 4 if document_id else top_k

        with self._lock:
            scores, idxs = self._index.search(
                query_vector.astype(np.float32),
                min(candidate_k, max(self._index.ntotal, 1)),
            )

        hits: list[SearchHit] = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            chunk = self._chunks[idx]
            if document_id and chunk.document_id != document_id:
                continue
            hits.append(SearchHit(chunk=chunk, score=float(score)))
            if len(hits) >= top_k:
                break
        return hits

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self) -> None:
        with self._lock:
            faiss.write_index(self._index, str(self.store_dir / _INDEX_FILE))
            meta = {
                "dim": self.dim,
                "chunks": [
                    {
                        "chunk_id": c.chunk_id,
                        "document_id": c.document_id,
                        "text": c.text,
                        "metadata": c.metadata,
                    }
                    for c in self._chunks
                ],
            }
            (self.store_dir / _META_FILE).write_text(
                json.dumps(meta, ensure_ascii=False), encoding="utf-8"
            )
        logger.debug("Saved vector store to %s (n=%d)", self.store_dir, len(self._chunks))

    def load(self) -> None:
        index_path = self.store_dir / _INDEX_FILE
        meta_path = self.store_dir / _META_FILE
        if not index_path.exists() or not meta_path.exists():
            logger.info("No persisted vector store at %s; starting empty.", self.store_dir)
            return

        try:
            with self._lock:
                self._index = faiss.read_index(str(index_path))
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                self.dim = int(meta.get("dim", self.dim))
                self._chunks = [
                    Chunk(
                        chunk_id=c["chunk_id"],
                        document_id=c["document_id"],
                        text=c["text"],
                        metadata=c.get("metadata", {}),
                    )
                    for c in meta.get("chunks", [])
                ]
            logger.info(
                "Loaded vector store from %s (n=%d, dim=%d)",
                self.store_dir, len(self._chunks), self.dim,
            )
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Failed to load vector store: %s. Starting empty.", exc)
            self._index = faiss.IndexFlatIP(self.dim)
            self._chunks = []

    def chunks_for_document(self, document_id: str) -> list[Chunk]:
        return [c for c in self._chunks if c.document_id == document_id]

    def find_document_by_hash(self, content_hash: str) -> str | None:
        if not content_hash:
            return None
        for c in self._chunks:
            if c.metadata.get("content_hash") == content_hash:
                return c.document_id
        return None

    def stats(self) -> dict[str, int]:
        documents = {c.document_id for c in self._chunks}
        return {"documents": len(documents), "chunks": len(self._chunks)}

    def list_documents(self) -> list[dict[str, Any]]:
        agg: dict[str, dict[str, Any]] = {}
        for c in self._chunks:
            entry = agg.setdefault(
                c.document_id,
                {
                    "document_id": c.document_id,
                    "filename": c.metadata.get("filename"),
                    "chunk_count": 0,
                },
            )
            entry["chunk_count"] += 1
        return list(agg.values())

    # ------------------------------------------------------------------ #
    # Internal
    # ------------------------------------------------------------------ #
    def _reconstruct_vectors(self, keep_mask: list[bool]) -> np.ndarray:
        vectors = np.zeros((sum(keep_mask), self.dim), dtype=np.float32)
        out_idx = 0
        for i, keep in enumerate(keep_mask):
            if keep:
                vectors[out_idx] = self._index.reconstruct(i)
                out_idx += 1
        return vectors


@lru_cache(maxsize=1)
def get_vector_store() -> FAISSVectorStore:
    """Process-wide vector-store singleton."""
    return FAISSVectorStore()
