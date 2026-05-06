"""Centralised exception → HTTP response handling."""
from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from agent.llm.base import LLMError
from agent.web_search.search_client import SearchClientError
from utils.logger import get_logger
from utils.pdf_utils import InvalidPDFError

logger = get_logger(__name__)


def register_exception_handlers(app: FastAPI) -> None:
    """Attach JSON-formatted exception handlers to the app."""

    @app.exception_handler(InvalidPDFError)
    async def _invalid_pdf(_: Request, exc: InvalidPDFError):
        return JSONResponse(
            status_code=400,
            content={"detail": str(exc), "error_code": "invalid_pdf"},
        )

    @app.exception_handler(ValueError)
    async def _value_error(_: Request, exc: ValueError):
        return JSONResponse(
            status_code=400,
            content={"detail": str(exc), "error_code": "value_error"},
        )

    @app.exception_handler(SearchClientError)
    async def _search_error(_: Request, exc: SearchClientError):
        logger.error("Search client error: %s", exc)
        return JSONResponse(
            status_code=502,
            content={"detail": str(exc), "error_code": "search_provider_error"},
        )

    @app.exception_handler(LLMError)
    async def _llm_error(_: Request, exc: LLMError):
        logger.error("LLM error: %s", exc)
        return JSONResponse(
            status_code=502,
            content={"detail": str(exc), "error_code": "llm_provider_error"},
        )

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content={"detail": exc.errors(), "error_code": "validation_error"},
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_exc(_: Request, exc: StarletteHTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail, "error_code": "http_error"},
        )

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception):
        logger.exception("Unhandled exception: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error.", "error_code": "internal_error"},
        )
