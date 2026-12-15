"""Turn EDGAR's submissions JSON into Filing records.

EDGAR layout (data.sec.gov/submissions/CIK##########.json):
- filings.recent: column-oriented arrays (accessionNumber[], form[], filingDate[], ...)
  holding the most recent filings.
- filings.files: list of older pages, each its own JSON whose top level has the
  same column arrays. Big filers (lots of Form 4s) push 2015-era 10-Ks into
  these older pages, so we must read them too.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SUBMISSIONS_PAGE_URL = "https://data.sec.gov/submissions/{name}"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc_nodash}/{doc}"


@dataclass(frozen=True)
class Filing:
    cik: int
    ticker: str
    company: str
    accession: str          # e.g. 0000066740-23-000014
    form: str
    filing_date: str        # ISO date; this is the point-in-time "available as of" date
    report_date: str        # period of report; may be ""
    primary_document: str

    @property
    def url(self) -> str:
        return ARCHIVE_URL.format(
            cik=self.cik, acc_nodash=self.accession.replace("-", ""), doc=self.primary_document
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["url"] = self.url
        return d


def ticker_to_cik(tickers_json: dict) -> dict[str, tuple[int, str]]:
    """Map upper-case ticker -> (cik, company title) from company_tickers.json."""
    out = {}
    for row in tickers_json.values():
        out[row["ticker"].upper()] = (int(row["cik_str"]), row["title"])
    return out


def rows_from_columns(block: dict) -> list[dict]:
    """Convert EDGAR's column arrays into a list of row dicts."""
    keys = ["accessionNumber", "form", "filingDate", "reportDate", "primaryDocument"]
    n = len(block.get("accessionNumber", []))
    for k in keys:
        if len(block.get(k, [])) != n:
            raise ValueError(f"column {k!r} length mismatch in submissions block")
    return [{k: block[k][i] for k in keys} for i in range(n)]


def select_filings(
    rows: list[dict],
    *,
    cik: int,
    ticker: str,
    company: str,
    forms: set[str],
    start: date,
    end: date,
) -> list[Filing]:
    """Filter rows by form and filing-date window; dedupe by accession; sort by date."""
    seen: set[str] = set()
    out: list[Filing] = []
    for r in rows:
        if r["form"] not in forms:
            continue  # exact match: "10-K/A" is excluded unless listed explicitly
        fd = date.fromisoformat(r["filingDate"])
        if not (start <= fd <= end):
            continue
        if not r["primaryDocument"]:
            continue
        if r["accessionNumber"] in seen:
            continue
        seen.add(r["accessionNumber"])
        out.append(
            Filing(
                cik=cik,
                ticker=ticker,
                company=company,
                accession=r["accessionNumber"],
                form=r["form"],
                filing_date=r["filingDate"],
                report_date=r.get("reportDate") or "",
                primary_document=r["primaryDocument"],
            )
        )
    out.sort(key=lambda f: (f.filing_date, f.accession))
    return out


def older_page_names(submissions: dict, start: date) -> list[str]:
    """Older pages worth fetching: those whose date range reaches back to `start` or later."""
    names = []
    for f in submissions.get("filings", {}).get("files", []):
        filing_to = f.get("filingTo")
        if filing_to and date.fromisoformat(filing_to) < start:
            continue  # whole page predates our window
        names.append(f["name"])
    return names
