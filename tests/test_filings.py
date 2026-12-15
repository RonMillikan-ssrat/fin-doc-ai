from datetime import date

import pytest

from findoc.edgar.filings import (
    Filing,
    older_page_names,
    rows_from_columns,
    select_filings,
    ticker_to_cik,
)
from tests.conftest import columns, row


def test_ticker_to_cik():
    data = {"0": {"cik_str": 66740, "ticker": "mmm", "title": "3M CO"}}
    assert ticker_to_cik(data) == {"MMM": (66740, "3M CO")}


def test_rows_from_columns_roundtrip():
    rows = [row("a", "10-K", "2020-02-01"), row("b", "8-K", "2020-03-01")]
    assert rows_from_columns(columns(rows)) == rows


def test_rows_from_columns_length_mismatch():
    block = columns([row("a", "10-K", "2020-02-01")])
    block["form"].append("8-K")
    with pytest.raises(ValueError, match="mismatch"):
        rows_from_columns(block)


def _select(rows, forms=("10-K",), start="2015-01-01", end="2023-12-31"):
    return select_filings(
        rows,
        cik=1,
        ticker="T",
        company="Co",
        forms=set(forms),
        start=date.fromisoformat(start),
        end=date.fromisoformat(end),
    )


def test_select_filters_form_exactly():
    rows = [row("a", "10-K", "2020-02-01"), row("b", "10-K/A", "2020-03-01"), row("c", "4", "2020-03-01")]
    assert [f.accession for f in _select(rows)] == ["a"]


def test_select_filing_date_window_inclusive():
    rows = [
        row("early", "10-K", "2014-12-31"),
        row("start", "10-K", "2015-01-01"),
        row("end", "10-K", "2023-12-31"),
        row("late", "10-K", "2024-01-01"),
    ]
    assert [f.accession for f in _select(rows)] == ["start", "end"]


def test_select_dedupes_and_sorts():
    rows = [row("b", "10-K", "2021-02-01"), row("a", "10-K", "2020-02-01"), row("b", "10-K", "2021-02-01")]
    assert [f.accession for f in _select(rows)] == ["a", "b"]


def test_select_skips_missing_primary_document():
    assert _select([row("a", "10-K", "2020-02-01", doc="")]) == []


def test_filing_url_strips_dashes():
    f = Filing(66740, "MMM", "3M CO", "0000066740-23-000014", "10-K", "2023-02-08", "", "mmm-20221231.htm")
    assert f.url == (
        "https://www.sec.gov/Archives/edgar/data/66740/000006674023000014/mmm-20221231.htm"
    )


def test_older_page_names_skips_pages_before_window():
    subs = {
        "filings": {
            "files": [
                {"name": "p1.json", "filingFrom": "2016-01-01", "filingTo": "2019-12-31"},
                {"name": "p2.json", "filingFrom": "2005-01-01", "filingTo": "2014-06-30"},
            ]
        }
    }
    assert older_page_names(subs, date(2015, 1, 1)) == ["p1.json"]
