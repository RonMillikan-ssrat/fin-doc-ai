"""Offline test doubles: no test touches the network unless marked `network`."""
from __future__ import annotations

import json

import pytest

from findoc.edgar.client import EdgarClient


class FakeResponse:
    def __init__(self, status_code: int, content: bytes):
        self.status_code = status_code
        self.content = content


class FakeSession:
    """Serves canned responses. A route may hold a list of responses, consumed in order."""

    def __init__(self, routes: dict):
        self.routes = {k: (v if isinstance(v, list) else [v]) for k, v in routes.items()}
        self.calls: list[tuple[str, dict]] = []

    def get(self, url, headers, timeout):
        self.calls.append((url, headers))
        if url not in self.routes:
            return FakeResponse(404, b"not found")
        queue = self.routes[url]
        status, body = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        return FakeResponse(status, body)


class FakeClock:
    def __init__(self):
        self.t = 0.0
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def make_client(clock):
    def _make(routes: dict, **kw) -> tuple[EdgarClient, FakeSession]:
        session = FakeSession(routes)
        client = EdgarClient(
            "Test User test@example.com",
            session=session,
            clock=clock.now,
            sleep=clock.sleep,
            **kw,
        )
        return client, session

    return _make


def columns(rows: list[dict]) -> dict:
    """Build EDGAR column-oriented block from row dicts."""
    keys = ["accessionNumber", "form", "filingDate", "reportDate", "primaryDocument"]
    return {k: [r[k] for r in rows] for k in keys}


def row(acc, form, filing_date, doc="doc.htm", report_date=""):
    return {
        "accessionNumber": acc,
        "form": form,
        "filingDate": filing_date,
        "reportDate": report_date,
        "primaryDocument": doc,
    }
