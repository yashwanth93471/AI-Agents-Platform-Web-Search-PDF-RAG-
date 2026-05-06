"""Tests for the in-process rate limiter."""
from __future__ import annotations

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from utils.rate_limit import RateLimiter


def _request(ip: str = "1.2.3.4") -> Request:
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/",
        "headers": [],
        "client": (ip, 0),
    }
    return Request(scope)


def test_rate_limiter_blocks_after_limit():
    limiter = RateLimiter(max_per_minute=2)
    req = _request()
    limiter(req)  # 1
    limiter(req)  # 2
    with pytest.raises(HTTPException) as exc:
        limiter(req)  # 3 -> blocked
    assert exc.value.status_code == 429
    assert "Retry-After" in exc.value.headers


def test_rate_limiter_separates_clients():
    limiter = RateLimiter(max_per_minute=1)
    limiter(_request("1.1.1.1"))
    # different IP, fresh bucket
    limiter(_request("2.2.2.2"))


def test_rate_limiter_uses_x_forwarded_for():
    limiter = RateLimiter(max_per_minute=1)
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/",
        "headers": [(b"x-forwarded-for", b"5.5.5.5, 6.6.6.6")],
        "client": ("127.0.0.1", 0),
    }
    req = Request(scope)
    limiter(req)
    with pytest.raises(HTTPException):
        limiter(req)


def test_rate_limiter_rejects_invalid_limit():
    with pytest.raises(ValueError):
        RateLimiter(max_per_minute=0)
