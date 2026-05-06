"""Unit tests for PDF validation and persistence helpers."""
from __future__ import annotations

import pytest

from utils.pdf_utils import InvalidPDFError, persist_pdf, validate_pdf_bytes


def _valid_pdf_bytes(payload: bytes = b"hello") -> bytes:
    return b"%PDF-1.4\n" + payload + b"\n%%EOF\n"


def test_validate_rejects_empty():
    with pytest.raises(InvalidPDFError):
        validate_pdf_bytes(b"", "x.pdf")


def test_validate_rejects_non_pdf_header():
    with pytest.raises(InvalidPDFError):
        validate_pdf_bytes(b"not a pdf", "x.pdf")


def test_validate_accepts_pdf_header():
    validate_pdf_bytes(_valid_pdf_bytes(), "x.pdf")


def test_persist_writes_unique_file(tmp_path, monkeypatch):
    from config import settings
    monkeypatch.setattr(settings, "upload_dir", tmp_path)

    p1 = persist_pdf(_valid_pdf_bytes(b"a"), "report.pdf")
    p2 = persist_pdf(_valid_pdf_bytes(b"b"), "report.pdf")

    assert p1.exists() and p2.exists()
    assert p1 != p2
    assert p1.suffix == ".pdf"
