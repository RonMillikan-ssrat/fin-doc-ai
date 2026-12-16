"""Incremental, immutable download of EDGAR filings.

Storage layout under data_dir:
    raw/edgar/{cik}/{accession}/{primary_document}   # bytes exactly as served
    raw/edgar/manifest.jsonl                         # one line per stored document

Rules:
- Raw files are never overwritten. Re-running skips anything already in the
  manifest, so the job is safe to repeat and to resume after a crash.
- The manifest line is written only after the file is fully on disk (write to
  a temp file, then rename), so a crash never leaves a manifest entry pointing
  at a partial file.
- sha256 is recorded so later stages (and lineage) can verify inputs.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from ..storage import Manifest, atomic_write, sha256, utc_now
from .client import EdgarClient, EdgarError
from .filings import (
    SUBMISSIONS_PAGE_URL,
    SUBMISSIONS_URL,
    TICKERS_URL,
    Filing,
    older_page_names,
    rows_from_columns,
    select_filings,
    ticker_to_cik,
)

log = logging.getLogger(__name__)


@dataclass
class IngestResult:
    downloaded: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)


def list_filings(
    client: EdgarClient,
    tickers: list[str],
    forms: set[str],
    start: date,
    end: date,
) -> list[Filing]:
    mapping = ticker_to_cik(client.get_json(TICKERS_URL))
    filings: list[Filing] = []
    for t in tickers:
        t = t.upper()
        if t not in mapping:
            raise EdgarError(f"ticker {t} not found in SEC company_tickers.json")
        cik, company = mapping[t]
        subs = client.get_json(SUBMISSIONS_URL.format(cik=cik))
        rows = rows_from_columns(subs["filings"]["recent"])
        for name in older_page_names(subs, start):
            rows += rows_from_columns(client.get_json(SUBMISSIONS_PAGE_URL.format(name=name)))
        chosen = select_filings(
            rows, cik=cik, ticker=t, company=company, forms=forms, start=start, end=end
        )
        log.info("%s (CIK %d): %d filings selected", t, cik, len(chosen))
        filings += chosen
    return filings


def download_filings(
    client: EdgarClient, filings: list[Filing], data_dir: Path, run_id: str | None = None
) -> IngestResult:
    root = data_dir / "raw" / "edgar"
    manifest = Manifest(root / "manifest.jsonl", key="accession")
    result = IngestResult()
    for f in filings:
        if f.accession in manifest:
            result.skipped.append(f.accession)
            continue
        try:
            body = client.get(f.url)
        except EdgarError as exc:
            log.error("failed %s: %s", f.accession, exc)
            result.failed.append((f.accession, str(exc)))
            continue
        rel = Path(str(f.cik)) / f.accession / f.primary_document
        atomic_write(root / rel, body)
        record = f.to_dict() | {
            "path": str(rel),
            "bytes": len(body),
            "sha256": sha256(body),
            "fetched_at": utc_now(),
            "run_id": run_id,
        }
        manifest.append(record)
        result.downloaded.append(f.accession)
    return result
