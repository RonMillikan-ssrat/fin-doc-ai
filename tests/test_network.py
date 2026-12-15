"""Live smoke test against SEC. Skipped unless FINDOC_USER_AGENT is set.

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
