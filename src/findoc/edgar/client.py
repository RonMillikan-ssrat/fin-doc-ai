"""Polite HTTP client for SEC EDGAR.

Mechanics:
- SEC rejects requests without a descriptive User-Agent (name + email), so we
  refuse to construct a client without one.
- SEC's fair-access policy caps traffic at 10 requests/second. A simple
  minimum-interval limiter keeps us under a configurable rate.
- 429 and 5xx responses are retried with exponential backoff; other 4xx
  errors are raised immediately (retrying a 404 is pointless).

The session, clock and sleep function are injectable so tests run offline
and instantly.
"""
from __future__ import annotations

import logging
import time
from typing import Callable, Protocol

import requests

log = logging.getLogger(__name__)

RETRY_STATUSES = {429, 500, 502, 503, 504}


class HttpSession(Protocol):
    def get(self, url: str, headers: dict, timeout: float): ...


class EdgarError(RuntimeError):
    pass


class RateLimiter:
    """Enforces a minimum interval between calls."""

    def __init__(
        self,
        max_per_sec: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if max_per_sec <= 0:
            raise ValueError("max_per_sec must be > 0")
        self.min_interval = 1.0 / max_per_sec
        self._clock = clock
        self._sleep = sleep
        self._last: float | None = None

    def wait(self) -> None:
        now = self._clock()
        if self._last is not None:
            remaining = self.min_interval - (now - self._last)
            if remaining > 0:
                self._sleep(remaining)
                now = self._clock()
        self._last = now


class EdgarClient:
    def __init__(
        self,
        user_agent: str,
        max_requests_per_sec: float = 8,
        session: HttpSession | None = None,
        max_retries: int = 4,
        backoff_base: float = 1.0,
        timeout: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if not user_agent or "@" not in user_agent:
            raise EdgarError(
                "SEC requires a User-Agent with contact email, e.g. "
                "'Your Name you@example.com'. Set edgar.user_agent in config/local.toml."
            )
        if max_requests_per_sec > 10:
            raise EdgarError("max_requests_per_sec must not exceed SEC's limit of 10")
        self.headers = {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}
        self.session = session or requests.Session()
        self.limiter = RateLimiter(max_requests_per_sec, clock=clock, sleep=sleep)
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.timeout = timeout
        self._sleep = sleep

    def get(self, url: str) -> bytes:
        """GET a URL and return the body bytes, retrying transient failures."""
        attempt = 0
        while True:
            self.limiter.wait()
            try:
                resp = self.session.get(url, headers=self.headers, timeout=self.timeout)
                status = resp.status_code
            except requests.ConnectionError as exc:
                status, resp = None, None
                log.warning("connection error on %s: %s", url, exc)

            if status is not None and status < 400:
                return resp.content
            if status is not None and status not in RETRY_STATUSES:
                raise EdgarError(f"GET {url} failed with HTTP {status}")
            if attempt >= self.max_retries:
                raise EdgarError(f"GET {url} failed after {attempt + 1} attempts (last status {status})")
            delay = self.backoff_base * (2**attempt)
            log.warning("GET %s -> %s; retry %d in %.1fs", url, status, attempt + 1, delay)
            self._sleep(delay)
            attempt += 1

    def get_json(self, url: str):
        import json

        return json.loads(self.get(url))
