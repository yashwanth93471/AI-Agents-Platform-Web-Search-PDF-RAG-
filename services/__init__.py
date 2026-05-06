"""Service layer: orchestrates agents, persistence, and side effects.

The API layer talks to services, never directly to agents. This keeps
controllers thin and allows reuse of the same workflow from a CLI, a
worker, or a different transport.
"""
from services.rag_service import RAGService, get_rag_service
from services.search_service import SearchService, get_search_service

__all__ = ["RAGService", "SearchService", "get_rag_service", "get_search_service"]
