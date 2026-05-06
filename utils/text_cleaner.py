"""Text-cleaning helpers shared by ingestion and retrieval pipelines.

The functions here are intentionally conservative: they normalise whitespace
and strip control characters but preserve sentence boundaries so downstream
chunkers can split on them.
"""
from __future__ import annotations

import re
import unicodedata

# Strip C0/C1 control chars except common whitespace (\t \n \r).
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_WHITESPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
# Common PDF artefact: hyphen at line break, e.g. "knowl-\nedge".
_HYPHENATED_LINEBREAK_RE = re.compile(r"(\w+)-\n(\w+)")


def normalize_text(text: str) -> str:
    """Normalise unicode and remove control characters."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    return _CONTROL_RE.sub("", text)


def clean_pdf_text(text: str) -> str:
    """Apply normalisation tuned to PDF extractor output.

    Joins hyphenated line breaks, collapses repeated whitespace, and
    compresses runs of blank lines while preserving paragraph structure.
    """
    if not text:
        return ""

    text = normalize_text(text)
    text = _HYPHENATED_LINEBREAK_RE.sub(r"\1\2", text)
    text = _MULTI_WHITESPACE_RE.sub(" ", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def clean_snippet(text: str, max_len: int = 500) -> str:
    """Compact a search-result snippet to a single readable line."""
    if not text:
        return ""
    cleaned = normalize_text(text).replace("\n", " ").strip()
    cleaned = _MULTI_WHITESPACE_RE.sub(" ", cleaned)
    return cleaned[: max_len - 1] + "…" if len(cleaned) > max_len else cleaned
