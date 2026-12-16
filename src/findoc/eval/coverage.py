"""Chunk coverage: does any single chunk contain the golden evidence passage?

This is an upper bound on what retrieval can achieve with a chunking strategy:
if the evidence is split across chunks, no retriever can return it whole.

Why token recall instead of substring match: FinanceBench extracted its
evidence text with a different tool than ours, so table cells come out in a
different order and exact substrings fail even when every number is present.
(With one-chunk-per-page, exact substring matched only 71/189 passages, while
token recall >= 0.95 matched 170/189.) Token recall = fraction of the
evidence's word/number tokens, counted with multiplicity, present in the chunk.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
THRESHOLDS = (0.95, 0.8, 0.5)


def tokens(s: str) -> Counter:
    return Counter(_TOKEN.findall((s or "").lower()))


def token_recall(evidence: Counter, chunk: Counter) -> float:
    total = sum(evidence.values())
    if not total:
        return 1.0
    return sum(min(n, chunk[w]) for w, n in evidence.items()) / total


@dataclass
class CoverageReport:
    tag: str
    passages: int
    best: list[float]

    def at_least(self, t: float) -> int:
        return sum(b >= t for b in self.best)

    def line(self) -> str:
        cols = "  ".join(f">={t:.2f}: {self.at_least(t):4d}" for t in THRESHOLDS)
        return f"{self.tag:18} {cols}  of {self.passages} evidence passages"


def coverage(golden: list[dict], chunks: list[dict], tag: str) -> CoverageReport:
    by_page: dict[tuple[str, int], list[Counter]] = defaultdict(list)
    for c in chunks:
        by_page[(c["doc_id"], c["page_index"])].append(tokens(c["text"]))
    best = []
    for g in golden:
        if not g.get("usable", True):
            continue
        for e in g["evidence"]:
            ev = tokens(e["text"])
            cands = by_page.get((e["doc_name"], e["page_index"]), [])
            best.append(max((token_recall(ev, c) for c in cands), default=0.0))
    return CoverageReport(tag, len(best), best)


def coverage_files(golden_path: Path, chunk_paths: list[Path]) -> list[CoverageReport]:
    golden = [json.loads(l) for l in golden_path.read_text().splitlines() if l.strip()]
    reports = []
    for p in chunk_paths:
        chunks = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        reports.append(coverage(golden, chunks, p.stem))
    return reports
