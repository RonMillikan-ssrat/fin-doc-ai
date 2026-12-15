"""Live tests (SEC, GitHub). Skipped unless FINDOC_USER_AGENT is set.

    FINDOC_USER_AGENT="Your Name you@example.com" pytest -m network
"""
import os
from datetime import date

import pytest

from findoc.edgar.client import EdgarClient
from findoc.edgar.ingest import list_filings

pytestmark = pytest.mark.network

UA = os.environ.get("FINDOC_USER_AGENT", "")


@pytest.mark.skipif(not UA, reason="set FINDOC_USER_AGENT to run live SEC test")
def test_mmm_10k_listing_live():
    client = EdgarClient(UA, max_requests_per_sec=5)
    filings = list_filings(client, ["MMM"], {"10-K"}, date(2015, 1, 1), date(2023, 12, 31))
    years = {f.filing_date[:4] for f in filings}
    # One annual report per year is expected; check the window is covered.
    assert {"2015", "2019", "2023"} <= years, years


FB_REF = "cc39aeb4afdf33909ee1412188bf89035950c2eb"


@pytest.mark.skipif(not UA, reason="set FINDOC_USER_AGENT to run live tests")
def test_financebench_page_index_is_zero_based_live():
    """Re-checks the fact our golden set relies on, against the pinned data."""
    import difflib
    import io
    import json
    import re

    pypdf = pytest.importorskip("pypdf")
    from findoc.financebench.dataset import QUESTIONS_FILE, data_url, pdf_url
    from findoc.http import HttpClient

    client = HttpClient(UA, max_requests_per_sec=2)
    rows = [json.loads(l) for l in client.get(data_url(FB_REF, QUESTIONS_FILE)).decode().splitlines() if l.strip()]
    row = next(r for r in rows if r["financebench_id"] == "financebench_id_03029")
    ev = row["evidence"][0]
    reader = pypdf.PdfReader(io.BytesIO(client.get(pdf_url(FB_REF, ev["doc_name"]))))
    norm = lambda s: re.sub(r"\s+", "", s)
    target = norm(ev["evidence_text_full_page"])
    n = ev["evidence_page_num"]
    score = lambda i: difflib.SequenceMatcher(None, norm(reader.pages[i].extract_text()), target).ratio()
    assert score(n) > 0.95
    assert score(n) > score(n - 1) and score(n) > score(n + 1)
