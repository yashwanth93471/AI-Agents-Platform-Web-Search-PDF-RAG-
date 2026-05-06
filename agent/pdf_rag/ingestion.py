"""PDF text extraction.

Uses `pdfplumber` as the primary extractor (better layout handling) and
falls back to `PyPDF2` when pdfplumber fails on a particular document.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from utils.logger import get_logger
from utils.text_cleaner import clean_pdf_text

logger = get_logger(__name__)


@dataclass(frozen=True)
class IngestionResult:
    text: str
    page_count: int
    char_count: int


class PDFIngestor:
    """Extract clean text from a PDF file on disk."""

    def extract(self, pdf_path: Path) -> IngestionResult:
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        try:
            text, pages = self._extract_with_pdfplumber(pdf_path)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "pdfplumber failed for %s (%s). Falling back to PyPDF2.",
                pdf_path.name, exc,
            )
            text, pages = self._extract_with_pypdf2(pdf_path)

        cleaned = clean_pdf_text(text)
        if not cleaned:
            raise ValueError(
                f"PDF '{pdf_path.name}' contained no extractable text "
                f"(it may be a scanned image)."
            )

        result = IngestionResult(text=cleaned, page_count=pages, char_count=len(cleaned))
        logger.info(
            "Ingested PDF %s: pages=%d chars=%d", pdf_path.name, pages, len(cleaned),
        )
        return result

    @staticmethod
    def _extract_with_pdfplumber(pdf_path: Path) -> tuple[str, int]:
        import pdfplumber

        chunks: list[str] = []
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                if page_text.strip():
                    chunks.append(page_text)
            return "\n\n".join(chunks), len(pdf.pages)

    @staticmethod
    def _extract_with_pypdf2(pdf_path: Path) -> tuple[str, int]:
        from PyPDF2 import PdfReader

        reader = PdfReader(str(pdf_path))
        chunks: list[str] = []
        for page in reader.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                chunks.append(page_text)
        return "\n\n".join(chunks), len(reader.pages)
