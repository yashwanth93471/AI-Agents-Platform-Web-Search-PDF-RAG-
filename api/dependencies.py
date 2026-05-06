"""FastAPI dependency providers.

Routes depend on these instead of constructing services themselves, so
tests can override providers via `app.dependency_overrides`.
"""
from __future__ import annotations

from fastapi import Request

from config import settings
from services.rag_service import RAGService, get_rag_service
from services.search_service import SearchService, get_search_service
from utils.rate_limit import RateLimiter


def search_service_dep() -> SearchService:
    return get_search_service()


def rag_service_dep() -> RAGService:
    return get_rag_service()


# ------------------------------------------------------------------ #
# Rate limiters — instantiated once per process, reused as Depends().
# ------------------------------------------------------------------ #
class _NoopLimiter:
    """No-op limiter used when rate limiting is disabled (e.g. in tests)."""

    def __call__(self, request: Request) -> None:
        return None


def _make_limiter(per_minute: int):
    return RateLimiter(max_per_minute=per_minute) if settings.rate_limit_enabled else _NoopLimiter()


search_rate_limiter = _make_limiter(settings.rate_limit_search_per_minute)
ask_rate_limiter = _make_limiter(settings.rate_limit_ask_per_minute)
upload_rate_limiter = _make_limiter(settings.rate_limit_upload_per_minute)

