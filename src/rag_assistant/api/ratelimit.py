"""In-memory sliding-window rate limiter, keyed by API key or client IP."""

from __future__ import annotations

import math
import time
from collections import defaultdict, deque
from collections.abc import Callable

from fastapi import HTTPException, Request, status

from rag_assistant.api.auth import API_KEY_HEADER


class RateLimiter:
    """Allow at most ``limit`` requests per ``window`` seconds for each key.

    Each key keeps a queue of its recent request times. On every call the
    times older than the window are dropped, so the queue length is the number
    of requests in the last ``window`` seconds. State lives in one process, which
    suits a single-instance deployment; several replicas would need a shared
    store such as Redis.
    """

    def __init__(
        self,
        limit: int,
        window: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if window <= 0:
            raise ValueError("window must be positive")
        self.limit = limit
        self.window = window
        self._clock = clock
        self._hits: defaultdict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        """Record a request for ``key`` and say whether it is within the limit."""
        now = self._clock()
        hits = self._hits[key]
        while hits and hits[0] <= now - self.window:
            hits.popleft()
        if len(hits) >= self.limit:
            return False
        hits.append(now)
        return True

    def retry_after(self, key: str) -> float:
        """Seconds until ``key`` may send another request (0 if it may now)."""
        hits = self._hits.get(key)
        if not hits or len(hits) < self.limit:
            return 0.0
        return max(0.0, hits[0] + self.window - self._clock())


def client_key(request: Request) -> str:
    """Bucket requests by API key when one is sent, otherwise by client IP."""
    api_key = request.headers.get(API_KEY_HEADER)
    if api_key:
        return f"key:{api_key}"
    host = request.client.host if request.client else "unknown"
    return f"ip:{host}"


def rate_limit_guard(limiter: RateLimiter | None) -> Callable[[Request], None]:
    """Build a dependency that answers 429 once a client goes over the limit.

    With no limiter (``RAG_RATE_LIMIT_PER_MINUTE`` unset) every request passes.
    """

    def check(request: Request) -> None:
        if limiter is None:
            return
        key = client_key(request)
        if not limiter.allow(key):
            # Round up so clients never retry a fraction of a second too early.
            wait = max(1, math.ceil(limiter.retry_after(key)))
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS,
                "Rate limit exceeded, try again later",
                headers={"Retry-After": str(wait)},
            )

    return check
