"""EDGAR-specific HTTP client.

SEC rejects requests without a descriptive User-Agent (name + email) and caps
traffic at 10 requests/second, so this subclass enforces both up front.
"""
from __future__ import annotations

from ..http import HttpClient, HttpError, RateLimiter

EdgarError = HttpError  # one error type across sources

__all__ = ["EdgarClient", "EdgarError", "RateLimiter"]


class EdgarClient(HttpClient):
    def __init__(self, user_agent: str, max_requests_per_sec: float = 8, **kw):
        if not user_agent or "@" not in user_agent:
            raise EdgarError(
                "SEC requires a User-Agent with contact email, e.g. "
                "'Your Name you@example.com'. Set edgar.user_agent in config/local.toml."
            )
        if max_requests_per_sec > 10:
            raise EdgarError("max_requests_per_sec must not exceed SEC's limit of 10")
        super().__init__(user_agent, max_requests_per_sec=max_requests_per_sec, **kw)
