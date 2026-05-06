"""Health-check endpoint with dependency status reporting."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response, status

from api.dependencies import rag_service_dep
from api.schemas import HealthCheck, HealthResponse
from config import settings
from services.rag_service import RAGService
from utils.runtime import run_checks

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(
    request: Request,
    response: Response,
    service: RAGService = Depends(rag_service_dep),
) -> HealthResponse:
    # Prefer cached checks captured at startup; re-run if absent.
    cached = getattr(request.app.state, "startup_checks", None)
    checks = cached if cached is not None else run_checks()

    critical_failed = any(
        not c.ok and c.name in {"vector_store", "uploads"} for c in checks
    )
    soft_failed = any(not c.ok for c in checks)

    if critical_failed:
        status_label = "unhealthy"
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    elif soft_failed:
        status_label = "degraded"
    else:
        status_label = "ok"

    return HealthResponse(
        status=status_label,
        app_name=settings.app_name,
        environment=settings.app_env,
        version=settings.app_version,
        llm_provider=settings.llm_provider,
        vector_store=settings.vector_store,
        checks=[HealthCheck(name=c.name, ok=c.ok, detail=c.detail) for c in checks],
        stats=service.stats(),
    )
