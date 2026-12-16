"""Download FinanceBench (pinned commit) and build the golden set.

Layout under data_dir:
    raw/financebench/{ref}/data/*.jsonl          as served
    raw/financebench/{ref}/pdfs/{doc_name}.pdf   as served
    raw/financebench/manifest.jsonl              one line per stored file
    golden/financebench.jsonl                    our normalized golden set (derived)

The raw path includes the commit ref, so a future re-pin never mixes versions.
Golden output is derived data: it is rebuilt on every run from raw files.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from ..http import HttpClient, HttpError
from ..storage import Manifest, atomic_write, sha256, utc_now
from .dataset import (
    DOCINFO_FILE,
    QUESTIONS_FILE,
    data_url,
    mark_usable,
    parse_jsonl,
    pdf_url,
    referenced_docs,
    to_golden,
)

log = logging.getLogger(__name__)


@dataclass
class FinanceBenchResult:
    downloaded: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)
    questions: int = 0
    usable: int = 0
    golden_path: Path | None = None


def _fetch(client, manifest, root: Path, ref: str, rel: str, url: str, res, extra=None, check=None, run_id=None):
    key = f"{ref}/{rel}"
    if key in manifest:
        res.skipped.append(key)
        return (root / key).read_bytes()
    try:
        body = client.get(url)
        if check:
            check(body)
    except (HttpError, ValueError) as exc:
        log.error("failed %s: %s", key, exc)
        res.failed.append((key, str(exc)))
        return None
    atomic_write(root / key, body)
    manifest.append(
        {"key": key, "url": url, "bytes": len(body), "sha256": sha256(body), "fetched_at": utc_now(), "run_id": run_id}
        | (extra or {})
    )
    res.downloaded.append(key)
    return body


def _check_pdf(body: bytes) -> None:
    # Guards against git-LFS pointer files or HTML error pages saved as .pdf
    if not body.startswith(b"%PDF-"):
        raise ValueError(f"not a PDF (starts with {body[:20]!r})")


def ingest_financebench(
    client: HttpClient, data_dir: Path, ref: str, run_id: str | None = None
) -> FinanceBenchResult:
    root = data_dir / "raw" / "financebench"
    manifest = Manifest(root / "manifest.jsonl", key="key")
    res = FinanceBenchResult()

    q_bytes = _fetch(client, manifest, root, ref, f"data/{QUESTIONS_FILE}", data_url(ref, QUESTIONS_FILE), res, run_id=run_id)
    d_bytes = _fetch(client, manifest, root, ref, f"data/{DOCINFO_FILE}", data_url(ref, DOCINFO_FILE), res, run_id=run_id)
    if q_bytes is None or d_bytes is None:
        return res  # cannot continue without the question/doc metadata

    items = [to_golden(r) for r in parse_jsonl(q_bytes)]
    docinfo = {d["doc_name"]: d for d in parse_jsonl(d_bytes)}

    available = set()
    for name in referenced_docs(items):
        info = docinfo.get(name, {})
        extra = {
            "doc_name": name,
            "company": info.get("company", ""),
            "doc_type": info.get("doc_type", ""),
            "doc_period": info.get("doc_period"),
            "original_link": info.get("doc_link", ""),
        }
        body = _fetch(
            client, manifest, root, ref, f"pdfs/{name}.pdf", pdf_url(ref, name), res,
            extra=extra, check=_check_pdf, run_id=run_id,
        )
        if body is not None:
            available.add(name)

    mark_usable(items, available)
    out = data_dir / "golden" / "financebench.jsonl"
    text = "".join(json.dumps(it.to_dict(), sort_keys=True) + "\n" for it in items)
    atomic_write(out, text.encode("utf-8"))
    res.questions = len(items)
    res.usable = sum(it.usable for it in items)
    res.golden_path = out
    return res
