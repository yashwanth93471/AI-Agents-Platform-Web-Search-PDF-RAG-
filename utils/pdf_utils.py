"""PDF validation and on-disk persistence helpers."""
from __future__ import annotations

import uuid
from pathlib import Path

from config import settings
from utils.logger import get_logger

logger = get_logger(__name__)

PDF_MAGIC = b"%PDF-"


class InvalidPDFError(ValueError):
    """Raised when an uploaded file fails PDF validation."""


def validate_pdf_bytes(content: bytes, filename: str | None = None) -> None:
    """Validate a PDF payload before persisting it.

    Checks size limits and the PDF magic header. The header check rejects
    files renamed to `.pdf` that are actually images, executables, etc.
    """
    if not content:
        raise InvalidPDFError("Empty file uploaded.")

    size = len(content)
    if size > settings.max_pdf_size_bytes:
        raise InvalidPDFError(
            f"File exceeds maximum size of {settings.max_pdf_size_mb} MB "
            f"(got {size / (1024 * 1024):.2f} MB)."
        )

    if not content.startswith(PDF_MAGIC):
        raise InvalidPDFError(
            f"File '{filename or 'upload'}' is not a valid PDF "
            f"(missing %PDF- header)."
        )


def persist_pdf(content: bytes, original_filename: str) -> Path:
    """Write a validated PDF to the upload directory and return its path.

    The filename on disk is namespaced by a uuid to prevent collisions and
    path-traversal from malicious upload names.
    """
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(original_filename).suffix.lower() or ".pdf"
    if suffix != ".pdf":
        suffix = ".pdf"

    unique_name = f"{uuid.uuid4().hex}{suffix}"
    target = settings.upload_dir / unique_name
    target.write_bytes(content)
    logger.info(
        "Persisted PDF upload: original=%s saved=%s bytes=%d",
        original_filename,
        target.name,
        len(content),
    )
    return target
