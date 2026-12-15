import hashlib
import json
from datetime import date

import pytest

from findoc.edgar.client import EdgarError
from findoc.edgar.filings import SUBMISSIONS_PAGE_URL, SUBMISSIONS_URL, TICKERS_URL
from findoc.edgar.ingest import download_filings, list_filings
from tests.conftest import columns, row

CIK = 66740
TICKERS = {"0": {"cik_str": CIK, "ticker": "MMM", "title": "3M CO"}}


def doc_url(acc, doc="doc.htm"):
    return f"https://www.sec.gov/Archives/edgar/data/{CIK}/{acc.replace('-', '')}/{doc}"


def routes_for(recent_rows, older=None, docs=None):
    older = older or {}
    subs = {
        "filings": {
            "recent": columns(recent_rows),
            "files": [
                {"name": name, "filingFrom": "2010-01-01", "filingTo": "2019-12-31"} for name in older
            ],
        }
    }
    routes = {TICKERS_URL: (200, TICKERS), SUBMISSIONS_URL.format(cik=CIK): (200, subs)}
    for name, rows in older.items():
        routes[SUBMISSIONS_PAGE_URL.format(name=name)] = (200, columns(rows))
    for url, body in (docs or {}).items():
        routes[url] = body
    return routes


def test_list_filings_merges_older_pages(make_client):
    recent = [row("0000066740-23-000014", "10-K", "2023-02-08"), row("x", "4", "2023-03-01")]
    older = {"CIK0000066740-submissions-001.json": [row("0000066740-16-000001", "10-K", "2016-02-09")]}
    client, _ = make_client(routes_for(recent, older))
    got = list_filings(client, ["mmm"], {"10-K"}, date(2015, 1, 1), date(2023, 12, 31))
    assert [f.accession for f in got] == ["0000066740-16-000001", "0000066740-23-000014"]
    assert all(f.ticker == "MMM" and f.company == "3M CO" for f in got)


def test_list_filings_unknown_ticker(make_client):
    client, _ = make_client(routes_for([]))
    with pytest.raises(EdgarError, match="ZZZZ"):
        list_filings(client, ["ZZZZ"], {"10-K"}, date(2015, 1, 1), date(2023, 12, 31))


def _two_filings(make_client):
    a, b = "0000066740-20-000001", "0000066740-21-000001"
    docs = {doc_url(a): (200, b"<html>A</html>"), doc_url(b): (200, b"<html>B</html>")}
    client, session = make_client(routes_for([row(a, "10-K", "2020-02-01"), row(b, "10-K", "2021-02-01")], docs=docs))
    filings = list_filings(client, ["MMM"], {"10-K"}, date(2015, 1, 1), date(2023, 12, 31))
    return client, session, filings, a, b


def test_download_writes_files_and_manifest(make_client, tmp_path):
    client, _, filings, a, _ = _two_filings(make_client)
    res = download_filings(client, filings, tmp_path)
    assert len(res.downloaded) == 2 and not res.skipped and not res.failed

    stored = tmp_path / "raw/edgar" / str(CIK) / a / "doc.htm"
    assert stored.read_bytes() == b"<html>A</html>"
    assert not list(tmp_path.rglob("*.part"))  # no partial files left behind

    lines = [json.loads(l) for l in (tmp_path / "raw/edgar/manifest.jsonl").read_text().splitlines()]
    rec = next(r for r in lines if r["accession"] == a)
    assert rec["sha256"] == hashlib.sha256(b"<html>A</html>").hexdigest()
    assert rec["filing_date"] == "2020-02-01"
    assert rec["path"] == f"{CIK}/{a}/doc.htm"


def test_download_is_incremental(make_client, tmp_path):
    client, session, filings, _, _ = _two_filings(make_client)
    download_filings(client, filings, tmp_path)
    n_calls = len(session.calls)

    res = download_filings(client, filings, tmp_path)
    assert len(res.skipped) == 2 and not res.downloaded
    assert len(session.calls) == n_calls  # no new HTTP requests


def test_failed_download_not_in_manifest(make_client, tmp_path):
    a = "0000066740-20-000001"
    client, _ = make_client(routes_for([row(a, "10-K", "2020-02-01")]))  # no doc route -> 404
    filings = list_filings(client, ["MMM"], {"10-K"}, date(2015, 1, 1), date(2023, 12, 31))
    res = download_filings(client, filings, tmp_path)
    assert res.failed and res.failed[0][0] == a
    assert not (tmp_path / "raw/edgar/manifest.jsonl").exists()
