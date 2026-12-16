"""Retrieval evaluation against the golden set.

Relevance is judged at the page level: a retrieved chunk is relevant if its
(doc_id, page_index) is one of the question's evidence pages. Page level is
what a citation points to, and it lets chunking strategies be compared fairly.

Metrics per question, at each k:
    hit@k     1 if any evidence page appears in the top k chunks
    recall@k  fraction of the question's distinct evidence pages found in the top k
and over the run:
    MRR       mean of 1 / rank of the first relevant chunk (0 if none in top max_k)

Scopes:
    corpus        search all documents (no filter): the hard, realistic setting
    doc           restrict to the question's own document: FinanceBench's
                  single-doc setting; an oracle upper bound for filtering
    auto-company  filters from query understanding: company only
    auto          filters from query understanding: company + fiscal year

For auto scopes we also score the query understanding itself, and count how
often the filter wrongly excluded the answer's document ("answer_filtered_out"),
the failure that matters most: it is silent and no ranking can recover it.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from ..query import QueryUnderstanding
from ..retrieve import Filter, Retriever

KS = (1, 3, 5, 10, 20)


@dataclass
class QuestionResult:
    id: str
    question_type: str
    relevant: list[tuple[str, int]]
    first_rank: int | None
    found_pages_at: dict[int, int]  # k -> distinct evidence pages found within top k
    top: list[str]  # top chunk ids (for error analysis)
    understanding: dict | None = None
    filter: dict | None = None
    answer_in_scope: bool = True

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["relevant"] = [list(r) for r in self.relevant]
        return d


def build_filter(item: dict, scope: str, qu: QueryUnderstanding | None):
    if scope == "corpus":
        return Filter(), None
    if scope == "doc":
        return Filter(doc_ids=[item["doc_name"]]), None
    if scope in ("auto", "auto-company"):
        u = qu.parse(item["question"])
        return u.to_filter(use_company=True, use_period=(scope == "auto")), u
    raise ValueError(f"unknown scope {scope!r}")


def evaluate_question(
    retriever: Retriever, item: dict, scope: str, ks=KS, qu: QueryUnderstanding | None = None
) -> QuestionResult:
    relevant = sorted({(e["doc_name"], e["page_index"]) for e in item["evidence"]})
    f, u = build_filter(item, scope, qu)
    hits = retriever.search(item["question"], max(ks), f)
    first, seen, found_at = None, set(), {}
    for h in hits:
        key = (h.doc_id, h.page_index)
        if key in relevant:
            first = first or h.rank
            seen.add(key)
        for k in ks:
            if h.rank == k:
                found_at[k] = len(seen)
    for k in ks:  # fewer hits than k: carry the final count
        found_at.setdefault(k, len(seen))
    in_scope = all(retriever.doc_in_scope(d, f) for d, _ in relevant)
    return QuestionResult(item["id"], item.get("question_type", ""), relevant, first, found_at,
                          [h.chunk_id for h in hits[:5]], u.to_dict() if u else None,
                          f.to_dict(), in_scope)


def summarize(results: list[QuestionResult], ks=KS) -> dict:
    n = len(results)
    out = {"questions": n}
    for k in ks:
        out[f"hit@{k}"] = round(sum(r.found_pages_at[k] > 0 for r in results) / n, 4)
        out[f"recall@{k}"] = round(sum(r.found_pages_at[k] / len(r.relevant) for r in results) / n, 4)
    out["mrr"] = round(sum(1 / r.first_rank for r in results if r.first_rank) / n, 4)
    by_type = defaultdict(list)
    for r in results:
        by_type[r.question_type].append(r)
    out["hit@5_by_type"] = {
        t: round(sum(r.found_pages_at[5] > 0 for r in rs) / len(rs), 4) for t, rs in sorted(by_type.items())
    }
    return out


def understanding_metrics(retriever: Retriever, golden: list[dict], results: list[QuestionResult]) -> dict:
    by_id = {g["id"]: g for g in golden}
    n = len(results)
    c_detect = c_ok = c_exact = p_detect = p_ok = 0
    for r in results:
        u, g = r.understanding, by_id[r.id]
        truth = retriever.docs.get(g["doc_name"], {})
        if u["companies"]:
            c_detect += 1
            c_ok += truth.get("company") in u["companies"]
            c_exact += u["companies"] == [truth.get("company")]
        if u["period"] is not None:
            p_detect += 1
            p_ok += u["period"] == truth.get("doc_period")
    return {
        "company_detected": c_detect, "company_correct": c_ok, "company_exact": c_exact,
        "period_detected": p_detect, "period_correct": p_ok,
        "answer_filtered_out": sum(not r.answer_in_scope for r in results), "questions": n,
    }


def evaluate(
    retriever: Retriever, golden: list[dict], scope: str, qu: QueryUnderstanding | None = None
) -> tuple[list[QuestionResult], dict]:
    items = [g for g in golden if g.get("usable", True)]
    results = [evaluate_question(retriever, g, scope, qu=qu) for g in items]
    summary = summarize(results)
    if scope.startswith("auto"):
        summary["understanding"] = understanding_metrics(retriever, items, results)
    return results, summary


def load_golden(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
