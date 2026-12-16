"""Parse FinanceBench PDFs into per-page JSONL, incrementally and in parallel.

Output (derived data, safe to delete and rebuild):
    processed/pages/financebench/{doc_name}.jsonl       one line per page
    processed/pages/financebench/{doc_name}.meta.json   written last

A document is skipped when its meta file records the same source sha256 and
extractor version, so re-runs only redo what changed (new PDF, new pypdf).
Lineage: every page line carries the raw file's sha256.
"""
from __future__ import annotations

import json
import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..storage import Manifest, atomic_write, utc_now
from .pdf import extract_pdf_pages, extractor_version

log = logging.getLogger(__name__)


@dataclass
class ParseResult:
    parsed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)
    pages: int = 0
    empty_pages: int = 0


def _job(args):
    """Top-level so it can run in a worker process."""
    extract, path = args
    try:
        return extract(path), None
    except Exception as exc:  # one bad PDF must not kill the batch
        return None, f"{type(exc).__name__}: {exc}"


def parse_financebench(
    data_dir: Path,
    ref: str,
    workers: int = 1,
    extract: Callable[[Path], list[str]] = extract_pdf_pages,
    version: str | None = None,
    run_id: str | None = None,
) -> ParseResult:
    version = version or extractor_version()
    raw_root = data_dir / "raw" / "financebench"
    out_root = data_dir / "processed" / "pages" / "financebench"
    manifest = Manifest(raw_root / "manifest.jsonl", key="key")
    res = ParseResult()

    todo = []
    for key, rec in sorted(manifest.records.items()):
        if not (key.startswith(f"{ref}/pdfs/") and key.endswith(".pdf")):
            continue
        doc = rec["doc_name"]
        meta_path = out_root / f"{doc}.meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if meta.get("source_sha256") == rec["sha256"] and meta.get("extractor") == version:
                res.skipped.append(doc)
                continue
        todo.append((doc, rec, raw_root / key))

    jobs = [(extract, path) for _, _, path in todo]
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            outputs = list(pool.map(_job, jobs))
    else:
        outputs = [_job(j) for j in jobs]

    for (doc, rec, _), (pages, err) in zip(todo, outputs):
        if err:
            log.error("parse failed %s: %s", doc, err)
            res.failed.append((doc, err))
            continue
        lines = []
        for i, text in enumerate(pages):
            n_words = len(text.split())
            res.empty_pages += n_words < 5
            lines.append(json.dumps({
                "doc_id": doc,
                "source": "financebench",
                "page_index": i,
                "text": text,
                "n_words": n_words,
                "source_sha256": rec["sha256"],
            }, ensure_ascii=False))
        atomic_write(out_root / f"{doc}.jsonl", ("\n".join(lines) + "\n").encode("utf-8"))
        meta = {
            "doc_id": doc,
            "source_key": rec["key"],
            "source_sha256": rec["sha256"],
            "extractor": version,
            "pages": len(pages),
            "company": rec.get("company", ""),
            "doc_type": rec.get("doc_type", ""),
            "doc_period": rec.get("doc_period"),
            "parsed_at": utc_now(),
            "run_id": run_id,
        }
        atomic_write(out_root / f"{doc}.meta.json", json.dumps(meta, indent=1).encode())
        res.parsed.append(doc)
        res.pages += len(pages)
    return res
