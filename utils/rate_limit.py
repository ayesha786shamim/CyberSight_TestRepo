"""
Simple in-memory rate limiting: max N requests per minute per IP.
Used when RATE_LIMIT_ENABLED is True in config.
"""
import time
from collections import defaultdict
from typing import Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse


# Per-IP list of request timestamps in the last window (we prune older than 60s)
_store: dict[str, list[float]] = defaultdict(list)
_WINDOW_SEC = 60


def _get_client_ip(request: Request) -> str:
    """Prefer X-Forwarded-For if behind a proxy, else client host."""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Rejects requests when the client IP exceeds max_requests_per_minute in a 60s window."""

    def __init__(self, app, max_requests_per_minute: int):
        super().__init__(app)
        self.max_requests = max_requests_per_minute

    async def dispatch(self, request: Request, call_next: Callable):
        if self.max_requests <= 0:
            return await call_next(request)

        ip = _get_client_ip(request)
        now = time.monotonic()
        # Prune timestamps older than 60 seconds
        _store[ip] = [t for t in _store[ip] if now - t < _WINDOW_SEC]

        if len(_store[ip]) >= self.max_requests:
            return JSONResponse(
                status_code=429,
                content={
                    "error": "Too Many Requests",
                    "detail": f"Rate limit exceeded. Max {self.max_requests} requests per minute.",
                },
            )

        _store[ip].append(now)
        return await call_next(request)
