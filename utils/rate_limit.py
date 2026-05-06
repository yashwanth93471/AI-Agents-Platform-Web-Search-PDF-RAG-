"""Lightweight in-process rate limiter.

Intended as a FastAPI dependency. Uses a sliding-window counter keyed by
client IP. This is sufficient for a single-replica deployment; for
multi-replica use, swap to a Redis-backed limiter behind the same callable.
"""
from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request, status

from utils.logger import get_logger

logger = get_logger(__name__)


class RateLimiter:
    """Sliding-window rate limiter callable, usable as a FastAPI dependency."""

    def __init__(self, max_per_minute: int, window_seconds: int = 60) -> None:
        if max_per_minute <= 0:
            raise ValueError("max_per_minute must be positive")
        self.max_per_minute = max_per_minute
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def __call__(self, request: Request) -> None:
        key = self._client_key(request)
        now = time.monotonic()
        cutoff = now - self.window_seconds

        with self._lock:
            bucket = self._buckets[key]
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_per_minute:
                retry_after = int(self.window_seconds - (now - bucket[0])) + 1
                logger.warning(
                    "rate_limit_block client=%s limit=%d window=%ds",
                    key, self.max_per_minute, self.window_seconds,
                )
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=(
                        f"Rate limit exceeded: max {self.max_per_minute} "
                        f"requests per {self.window_seconds}s."
                    ),
                    headers={"Retry-After": str(max(retry_after, 1))},
                )
            bucket.append(now)

    @staticmethod
    def _client_key(request: Request) -> str:
        # Prefer X-Forwarded-For when behind a known proxy. Take the first
        # entry — clients can spoof the header on direct exposure, which is
        # acceptable for take-home scope (see README "Known limitations").
        fwd = request.headers.get("x-forwarded-for")
        if fwd:
            return fwd.split(",")[0].strip()
        if request.client and request.client.host:
            return request.client.host
        return "unknown"

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()
