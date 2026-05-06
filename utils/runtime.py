"""Runtime validation of configuration and infrastructure prerequisites.

Called at app startup (via the FastAPI lifespan). Checks are non-fatal by
default: missing API keys produce warnings (the corresponding routes will
fail with a clean error), but disk-write failures abort startup because
nothing useful can run without a writable vector-store directory.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from config import settings
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class RuntimeCheck:
    name: str
    ok: bool
    detail: str = ""


def _check_llm() -> RuntimeCheck:
    if settings.llm_provider == "openai":
        ok = bool(settings.openai_api_key)
        return RuntimeCheck("llm", ok, "" if ok else "OPENAI_API_KEY not set")
    if settings.llm_provider == "anthropic":
        ok = bool(settings.anthropic_api_key)
        return RuntimeCheck("llm", ok, "" if ok else "ANTHROPIC_API_KEY not set")
    return RuntimeCheck("llm", False, f"Unknown LLM_PROVIDER='{settings.llm_provider}'")


def _check_search() -> RuntimeCheck:
    ok = bool(settings.tavily_api_key)
    return RuntimeCheck("search", ok, "" if ok else "TAVILY_API_KEY not set")


def _check_vector_store_writable() -> RuntimeCheck:
    try:
        settings.vector_store_dir.mkdir(parents=True, exist_ok=True)
        probe = settings.vector_store_dir / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return RuntimeCheck("vector_store", True, str(settings.vector_store_dir))
    except OSError as exc:
        return RuntimeCheck("vector_store", False, f"not writable: {exc}")


def _check_upload_dir_writable() -> RuntimeCheck:
    try:
        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        probe = settings.upload_dir / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return RuntimeCheck("uploads", True, str(settings.upload_dir))
    except OSError as exc:
        return RuntimeCheck("uploads", False, f"not writable: {exc}")


def run_checks() -> list[RuntimeCheck]:
    """Run all checks and return the result list."""
    return [
        _check_llm(),
        _check_search(),
        _check_vector_store_writable(),
        _check_upload_dir_writable(),
    ]


def validate_at_startup(strict_disk: bool = True) -> list[RuntimeCheck]:
    """Log a startup banner and abort if disk prerequisites fail.

    Returns the list of checks so the lifespan can stash them on app.state
    for the /health endpoint.
    """
    checks = run_checks()
    logger.info(
        "startup_checks app=%s env=%s provider=%s vector_store=%s",
        settings.app_name, settings.app_env, settings.llm_provider, settings.vector_store,
    )
    for c in checks:
        if c.ok:
            logger.info("check_ok name=%s detail=%s", c.name, c.detail or "ready")
        else:
            level = logger.warning if c.name in {"llm", "search"} else logger.error
            level("check_failed name=%s detail=%s", c.name, c.detail)

    if strict_disk:
        for c in checks:
            if c.name in {"vector_store", "uploads"} and not c.ok:
                raise RuntimeError(
                    f"Startup aborted: {c.name} check failed ({c.detail})"
                )
    return checks
