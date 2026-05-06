"""Web-search endpoint."""
from __future__ import annotations

from fastapi import APIRouter, Depends, status

from api.dependencies import search_rate_limiter, search_service_dep
from api.schemas import SearchRequest, SearchResponse, SearchSource
from services.search_service import SearchService

router = APIRouter(prefix="", tags=["web-search"])


@router.post(
    "/search",
    response_model=SearchResponse,
    status_code=status.HTTP_200_OK,
    summary="Answer a natural-language query using grounded web search.",
    dependencies=[Depends(search_rate_limiter)],
)
def search(
    payload: SearchRequest,
    service: SearchService = Depends(search_service_dep),
) -> SearchResponse:
    result = service.search(payload.query, max_results=payload.max_results)
    return SearchResponse(
        answer=result.answer,
        summary=result.summary,
        sources=[SearchSource(**s) for s in result.sources],
    )
