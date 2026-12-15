"""Check that every golden evidence page actually exists where the golden set says.

For each evidence entry we compare FinanceBench's stored full-page text with
the text extracted from PDF pages n-1, n, n+1. The page at index n should be
the clear best match. This guards the eval against off-by-one page errors,
truncated PDFs, or a re-pinned dataset whose PDFs changed.

Text comparison ignores whitespace (PDF extractors differ mainly in spacing).
"""
from __future__ import annotations

import difflib
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .dataset import QUESTIONS_FILE, parse_jsonl

_WS = re.compile(r"\s+")


def _norm(s: str | None) -> str:
    return _WS.sub("", s or "")


def similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, _norm(a), _norm(b), autojunk=False).quick_ratio()


@dataclass
class ValidationReport:
    checked: int = 0
    exact: int = 0                      # best match at index n
    shifted: list[tuple] = field(default_factory=list)   # best match at n-1 or n+1
    weak: list[tuple] = field(default_factory=list)      # best score below threshold
    out_of_range: list[tuple] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.shifted or self.weak or self.out_of_range)


def validate_rows(
    rows: list[dict],
    page_count: Callable[[str], int],
    page_text: Callable[[str, int], str],
    threshold: float = 0.8,
) -> ValidationReport:
    rep = ValidationReport()
    for row in rows:
        for e in row["evidence"]:
            doc, n = e["doc_name"], e["evidence_page_num"]
            tag = (row["financebench_id"], doc, n)
            rep.checked += 1
            pages = page_count(doc)
            if not 0 <= n < pages:
                rep.out_of_range.append(tag)
                continue
            target = e.get("evidence_text_full_page", "")
            scores = {
                off: similarity(page_text(doc, n + off), target)
                for off in (-1, 0, 1)
                if 0 <= n + off < pages
            }
            best = max(scores, key=scores.get)
            if scores[best] < threshold:
                rep.weak.append(tag + (round(scores[best], 3),))
            elif best != 0:
                rep.shifted.append(tag + (best,))
            else:
                rep.exact += 1
    return rep


def validate_local(data_dir: Path, ref: str) -> ValidationReport:
    import pypdf

    logging.getLogger("pypdf").setLevel(logging.ERROR)  # malformed-but-readable PDFs are common
    base = data_dir / "raw" / "financebench" / ref
    rows = parse_jsonl((base / "data" / QUESTIONS_FILE).read_bytes())
    readers: dict[str, pypdf.PdfReader] = {}
    cache: dict[tuple[str, int], str] = {}

    def reader(doc):
        if doc not in readers:
            readers[doc] = pypdf.PdfReader(base / "pdfs" / f"{doc}.pdf")
        return readers[doc]

    def page_text(doc, i):
        if (doc, i) not in cache:
            cache[(doc, i)] = reader(doc).pages[i].extract_text() or ""
        return cache[(doc, i)]

    return validate_rows(rows, lambda d: len(reader(d).pages), page_text)
