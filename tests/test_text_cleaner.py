"""Unit tests for text cleaning utilities."""
from utils.text_cleaner import clean_pdf_text, clean_snippet, normalize_text


def test_normalize_strips_control_chars():
    text = "hello\x00 \x07world"
    assert normalize_text(text) == "hello world"


def test_clean_pdf_text_joins_hyphenated_linebreaks():
    raw = "knowl-\nedge is power."
    assert "knowledge" in clean_pdf_text(raw)


def test_clean_pdf_text_collapses_multi_blank_lines():
    raw = "line one\n\n\n\n\nline two"
    cleaned = clean_pdf_text(raw)
    assert "\n\n\n" not in cleaned


def test_clean_snippet_truncates_with_ellipsis():
    long = "x" * 600
    s = clean_snippet(long, max_len=100)
    assert s.endswith("…")
    assert len(s) <= 100


def test_clean_snippet_collapses_whitespace():
    s = clean_snippet("  multiple   spaces\nhere  ")
    assert s == "multiple spaces here"
