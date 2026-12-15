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

import hashlib
import json
import logging
import os
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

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


class Manifest:
    def __init__(self, path: Path):
        self.path = path
        self.accessions: set[str] = set()
        if path.exists():
            with path.open() as fh:
                for line in fh:
                    if line.strip():
                        self.accessions.add(json.loads(line)["accession"])

    def __contains__(self, accession: str) -> bool:
        return accession in self.accessions

    def append(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
        self.accessions.add(record["accession"])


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


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with tmp.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)


def download_filings(client: EdgarClient, filings: list[Filing], data_dir: Path) -> IngestResult:
    root = data_dir / "raw" / "edgar"
    manifest = Manifest(root / "manifest.jsonl")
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
        _atomic_write(root / rel, body)
        record = f.to_dict() | {
            "path": str(rel),
            "bytes": len(body),
            "sha256": hashlib.sha256(body).hexdigest(),
            "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        manifest.append(record)
        result.downloaded.append(f.accession)
    return result
