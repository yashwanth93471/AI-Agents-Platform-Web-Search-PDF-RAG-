"""Vector-store abstraction and concrete backends."""
from vectorstore.base import Chunk, SearchHit, VectorStore
from vectorstore.faiss_store import FAISSVectorStore, get_vector_store

__all__ = ["Chunk", "SearchHit", "VectorStore", "FAISSVectorStore", "get_vector_store"]
