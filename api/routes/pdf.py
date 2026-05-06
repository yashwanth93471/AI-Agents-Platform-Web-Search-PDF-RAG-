"""PDF RAG endpoints: upload, ask, summarize, list, delete."""
from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status

from api.dependencies import (
    ask_rate_limiter,
    rag_service_dep,
    upload_rate_limiter,
)
from api.schemas import (
    AskRequest,
    AskResponse,
    CitationCheckSchema,
    DeleteResponse,
    DocumentInfo,
    DocumentListResponse,
    RAGSource,
    SummarizeRequest,
    SummarizeResponse,
    UploadResponse,
)
from config import settings
from services.rag_service import RAGService

router = APIRouter(prefix="", tags=["pdf-rag"])

_ACCEPTED_PDF_CONTENT_TYPES = {
    "application/pdf",
    "application/x-pdf",
    "application/octet-stream",
}


@router.post(
    "/upload-pdf",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload, chunk, and index a PDF for retrieval.",
    dependencies=[Depends(upload_rate_limiter)],
)
async def upload_pdf(
    request: Request,
    file: UploadFile = File(..., description="PDF file to ingest."),
    service: RAGService = Depends(rag_service_dep),
) -> UploadResponse:
    if file.content_type not in _ACCEPTED_PDF_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported content type: {file.content_type}. "
                "Expected application/pdf."
            ),
        )

    # Reject oversized uploads BEFORE buffering them into memory.
    declared_length = request.headers.get("content-length")
    if declared_length and declared_length.isdigit():
        if int(declared_length) > settings.max_pdf_size_bytes:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"Uploaded file exceeds maximum size of "
                    f"{settings.max_pdf_size_mb} MB."
                ),
            )

    content = await file.read()
    result = service.upload_pdf(content=content, filename=file.filename or "upload.pdf")
    message = (
        "PDF already indexed; returning existing document."
        if result.deduplicated
        else "PDF ingested and indexed successfully."
    )
    return UploadResponse(
        document_id=result.document_id,
        filename=result.filename,
        page_count=result.page_count,
        chunk_count=result.chunk_count,
        char_count=result.char_count,
        deduplicated=result.deduplicated,
        message=message,
    )


@router.post(
    "/ask",
    response_model=AskResponse,
    summary="Ask a question grounded in indexed PDF chunks.",
    dependencies=[Depends(ask_rate_limiter)],
)
def ask(
    payload: AskRequest,
    service: RAGService = Depends(rag_service_dep),
) -> AskResponse:
    answer = service.ask(payload.query, document_id=payload.document_id, top_k=payload.top_k)
    return AskResponse(
        answer=answer.answer,
        used_context=answer.used_context,
        sources=[RAGSource(**s) for s in answer.sources],
        citation_check=CitationCheckSchema(
            cited_indices=answer.citation_check.cited_indices,
            invalid_indices=answer.citation_check.invalid_indices,
            low_confidence_indices=answer.citation_check.low_confidence_indices,
            similarities=answer.citation_check.similarities,
        ),
    )


@router.post(
    "/summarize",
    response_model=SummarizeResponse,
    summary="Summarise an indexed PDF document.",
    dependencies=[Depends(ask_rate_limiter)],
)
def summarize(
    payload: SummarizeRequest,
    service: RAGService = Depends(rag_service_dep),
) -> SummarizeResponse:
    summary = service.summarize(payload.document_id)
    return SummarizeResponse(document_id=payload.document_id, summary=summary)


@router.get(
    "/documents",
    response_model=DocumentListResponse,
    summary="List indexed PDF documents.",
)
def list_documents(service: RAGService = Depends(rag_service_dep)) -> DocumentListResponse:
    docs = service.list_documents()
    return DocumentListResponse(documents=[DocumentInfo(**d) for d in docs])


@router.delete(
    "/documents/{document_id}",
    response_model=DeleteResponse,
    summary="Remove an indexed document and its chunks.",
)
def delete_document(
    document_id: str,
    service: RAGService = Depends(rag_service_dep),
) -> DeleteResponse:
    removed = service.delete_document(document_id)
    if removed == 0:
        raise HTTPException(status_code=404, detail=f"Document {document_id} not found.")
    return DeleteResponse(document_id=document_id, chunks_removed=removed)
