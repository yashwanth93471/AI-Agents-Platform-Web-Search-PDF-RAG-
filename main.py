"""FastAPI application entrypoint.

Run with:
    uvicorn main:app --reload
"""
from __future__ import annotations

from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.exceptions import register_exception_handlers
from api.middleware import RequestIDMiddleware
from api.routes import health, pdf, search
from config import settings
from utils.logger import get_logger
from utils.runtime import validate_at_startup

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown hooks (FastAPI lifespan API)."""
    settings.ensure_dirs()
    logger.info(
        "startup app=%s env=%s version=%s provider=%s vector_store=%s",
        settings.app_name,
        settings.app_env,
        settings.app_version,
        settings.llm_provider,
        settings.vector_store,
    )
    checks = validate_at_startup(strict_disk=settings.strict_startup_checks)
    app.state.startup_checks = checks
    try:
        yield
    finally:
        logger.info("shutdown app=%s", settings.app_name)


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "AI Agents Platform — unified API for grounded web search "
            "and PDF Retrieval-Augmented Generation."
        ),
        lifespan=lifespan,
    )

    # Order matters: RequestID first so subsequent middleware/handlers see it.
    app.add_middleware(RequestIDMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)

    app.include_router(health.router)
    app.include_router(search.router)
    app.include_router(pdf.router)

    return app


app = create_app()


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.app_env == "development",
    )
