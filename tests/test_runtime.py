"""Tests for startup runtime validation."""
from __future__ import annotations

import pytest

from utils.runtime import run_checks, validate_at_startup


def test_run_checks_returns_named_results():
    checks = run_checks()
    names = {c.name for c in checks}
    assert {"llm", "search", "vector_store", "uploads"}.issubset(names)


def test_run_checks_all_ok_with_test_env():
    # conftest sets all required env vars and writable temp dirs.
    checks = run_checks()
    by_name = {c.name: c for c in checks}
    assert by_name["llm"].ok
    assert by_name["search"].ok
    assert by_name["vector_store"].ok
    assert by_name["uploads"].ok


def test_validate_at_startup_logs_and_returns_checks():
    checks = validate_at_startup(strict_disk=True)
    assert len(checks) >= 4
    assert all(hasattr(c, "ok") for c in checks)


def test_validate_at_startup_aborts_on_unwritable_disk(monkeypatch, tmp_path):
    # Point vector_store_dir at a path inside a read-only file -> mkdir fails.
    blocker = tmp_path / "blocker"
    blocker.write_text("not a dir")  # exists as a file
    bad_path = blocker / "subdir"

    from config import settings
    monkeypatch.setattr(settings, "vector_store_dir", bad_path)

    with pytest.raises(RuntimeError):
        validate_at_startup(strict_disk=True)


def test_validate_at_startup_does_not_abort_on_missing_keys(monkeypatch):
    # Soft-fail on missing keys: routes will return clean errors at call time.
    from config import settings
    monkeypatch.setattr(settings, "tavily_api_key", None)
    checks = validate_at_startup(strict_disk=True)
    assert any(c.name == "search" and not c.ok for c in checks)
