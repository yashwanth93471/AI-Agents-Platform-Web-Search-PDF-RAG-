"""Pydantic request and response schemas for the HTTP API."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------- #
# Common
# ---------------------------------------------------------------- #
class ErrorResponse(BaseModel):
    detail: str
    error_code: str | None = None


class HealthCheck(BaseModel):
    name: str
    ok: bool
    detail: str = ""


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "unhealthy"]
    app_name: str
    environment: str
    version: str
    llm_provider: str
    vector_store: str
    checks: list[HealthCheck]
    stats: dict[str, int]


# ---------------------------------------------------------------- #
# Web Search
# ---------------------------------------------------------------- #
class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=500)
    max_results: int | None = Field(default=None, ge=1, le=20)


class SearchSource(BaseModel):
    index: int
    title: str
    url: str
    snippet: str
    score: float | None = None


class SearchResponse(BaseModel):
    answer: str
    summary: str
    sources: list[SearchSource]


# ---------------------------------------------------------------- #
# PDF RAG
# ---------------------------------------------------------------- #
class UploadResponse(BaseModel):
    document_id: str
    filename: str
    page_count: int
    chunk_count: int
    char_count: int
    deduplicated: bool = False
    message: str = "PDF ingested and indexed successfully."


class AskRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    document_id: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)


class RAGSource(BaseModel):
    index: int
    chunk_id: str
    document_id: str
    score: float
    preview: str
    metadata: dict[str, Any]


class CitationCheckSchema(BaseModel):
    cited_indices: list[int] = Field(default_factory=list)
    invalid_indices: list[int] = Field(default_factory=list)
    low_confidence_indices: list[int] = Field(default_factory=list)
    similarities: dict[int, float] = Field(default_factory=dict)


class AskResponse(BaseModel):
    answer: str
    used_context: bool
    sources: list[RAGSource]
    citation_check: CitationCheckSchema = Field(default_factory=CitationCheckSchema)


class SummarizeRequest(BaseModel):
    document_id: str = Field(..., min_length=1)


class SummarizeResponse(BaseModel):
    document_id: str
    summary: str


class DocumentInfo(BaseModel):
    document_id: str
    filename: str | None = None
    chunk_count: int


class DocumentListResponse(BaseModel):
    documents: list[DocumentInfo]


class DeleteResponse(BaseModel):
    document_id: str
    chunks_removed: int
