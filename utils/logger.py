"""Structured logging with optional JSON output and request-ID tracing.

Loggers obtained via `get_logger(__name__)` automatically include:
  * `request_id` — propagated from the request-ID middleware via a ContextVar
  * `app` — the configured app name
  * ISO-8601 timestamp

Toggle `LOG_FORMAT=json` for machine-readable output (production-friendly)
or `text` for the human-readable single-line format (good for local dev).
"""
from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar
from logging import Logger

from config import settings

# ContextVar so the active request ID is visible to any logger call inside
# the same async task / thread context, without plumbing it through args.
request_id_var: ContextVar[str] = ContextVar("request_id", default="-")

_INITIALISED = False

_TEXT_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | rid=%(request_id)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S%z"


class _RequestIdFilter(logging.Filter):
    """Inject the current request_id ContextVar into every record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


class _JsonFormatter(logging.Formatter):
    """One-line JSON formatter suitable for log aggregators."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, _DATE_FORMAT),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", "-"),
            "app": settings.app_name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def _build_handler() -> logging.Handler:
    handler = logging.StreamHandler(stream=sys.stdout)
    fmt_choice = getattr(settings, "log_format", "text").lower()
    if fmt_choice == "json":
        handler.setFormatter(_JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter(_TEXT_FORMAT, datefmt=_DATE_FORMAT))
    handler.addFilter(_RequestIdFilter())
    return handler


def _init_root_logger() -> None:
    global _INITIALISED
    if _INITIALISED:
        return

    root = logging.getLogger()
    root.setLevel(settings.log_level.upper())

    for handler in list(root.handlers):
        root.removeHandler(handler)

    root.addHandler(_build_handler())

    for noisy in ("httpx", "httpcore", "urllib3", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _INITIALISED = True


def get_logger(name: str) -> Logger:
    """Return a namespaced logger using the platform's configured format."""
    _init_root_logger()
    return logging.getLogger(name)


def set_request_id(request_id: str) -> object:
    """Set the active request_id and return a token for resetting."""
    return request_id_var.set(request_id)


def reset_request_id(token: object) -> None:
    request_id_var.reset(token)  # type: ignore[arg-type]
