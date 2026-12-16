import json
import math

import numpy as np
import pytest

from findoc.audit import AuditLog, verify_chain
from findoc.eval.retrieval import evaluate, evaluate_question, summarize
from findoc.index.bm25 import BM25Index, BM25Params, tokenize
from findoc.retrieve import Filter, Retriever, StaleIndexError, audited_search, build_index

TEXTS = [
    "capital expenditure purchases of property plant and equipment 1,577",
    "revenue grew in the industrial segment",
    "revenue revenue revenue dividend",
    "dividend declared per share",
]


# ---------------- BM25 math ----------------

def test_tokenize_keeps_numbers_drops_stopwords():
    assert tokenize("The capex was $1,577.00 in FY2018") == ["capex", "1,577.00", "fy2018"]


def test_bm25_weight_matches_formula():
    p = BM25Params(k1=1.2, b=0.75)
    idx = BM25Index.build(TEXTS, p)
    docs = [tokenize(t) for t in TEXTS]
    n, avgdl = len(docs), sum(map(len, docs)) / len(docs)
    df = sum("revenue" in d for d in docs)
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    tf, dl = docs[2].count("revenue"), len(docs[2])
    expected = idf * tf * (p.k1 + 1) / (tf + p.k1 * (1 - p.b + p.b * dl / avgdl))
    assert idx.scores("revenue")[2] == pytest.approx(expected, rel=1e-5)


def test_bm25_ranking_and_saturation():
    idx = BM25Index.build(TEXTS)
    top = idx.top_k("revenue", 10)
    assert [i for i, _ in top] == [2, 1]  # repeated term ranks higher, but only matching docs returned
    assert top[0][1] < 3 * top[1][1]      # tf saturates: 3x the term is not 3x the score


def test_unknown_terms_and_mask():
    idx = BM25Index.build(TEXTS)
    assert idx.top_k("zebra", 5) == []
    mask = np.array([False, False, False, True])
    assert [i for i, _ in idx.top_k("dividend revenue", 5, mask)] == [3]


def test_ties_are_deterministic():
    idx = BM25Index.build(["alpha beta", "alpha beta", "gamma"])
    assert [i for i, _ in idx.top_k("alpha", 2)] == [0, 1]


def test_save_load_roundtrip(tmp_path):
    idx = BM25Index.build(TEXTS)
    idx.save(tmp_path)
    again = BM25Index.load(tmp_path, idx.params)
    assert np.allclose(again.scores("dividend revenue"), idx.scores("dividend revenue"))


# ---------------- index build + retriever ----------------

def _chunks(tmp_path):
    rows = []
    for i, t in enumerate(TEXTS):
        doc = "A_2018_10K" if i < 2 else "B_2022_10K"
        rows.append({"chunk_id": f"{doc}:p{i:04d}:c00", "doc_id": doc, "source": "fb", "page_index": i,
                     "chunk_index": 0, "text": t, "n_words": len(t.split()), "strategy": "page",
                     "company": doc[0], "doc_type": "10k", "doc_period": int(doc[2:6])})
    p = tmp_path / "processed/chunks/fb/page.jsonl"
    p.parent.mkdir(parents=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


def test_build_index_identity_is_deterministic(tmp_path):
    _chunks(tmp_path)
    a = build_index(tmp_path, "fb", "page")
    b = build_index(tmp_path, "fb", "page")
    assert a["index_id"] == b["index_id"] and a["n_chunks"] == 4
    c = build_index(tmp_path, "fb", "page", BM25Params(k1=0.9))
    assert c["index_id"] != a["index_id"]  # params change -> new identity


def test_retriever_filters_and_citation(tmp_path):
    _chunks(tmp_path)
    build_index(tmp_path, "fb", "page")
    r = Retriever(tmp_path, "fb", "page")
    assert {h.doc_id for h in r.search("revenue", 5)} == {"A_2018_10K", "B_2022_10K"}
    assert {h.doc_id for h in r.search("revenue", 5, Filter(companies=["A"]))} == {"A_2018_10K"}
    assert {h.doc_id for h in r.search("revenue", 5, Filter(max_period=2020))} == {"A_2018_10K"}
    (h,) = r.search("capital expenditure", 1)
    assert h.citation() == "A_2018_10K, page 1"  # zero-based index 0 -> human page 1


def test_retriever_refuses_stale_index(tmp_path):
    p = _chunks(tmp_path)
    build_index(tmp_path, "fb", "page")
    p.write_text(p.read_text().replace("dividend declared", "dividend paid"))
    with pytest.raises(StaleIndexError):
        Retriever(tmp_path, "fb", "page")


def test_audited_search_logs_chained_record_without_text(tmp_path):
    _chunks(tmp_path)
    build_index(tmp_path, "fb", "page")
    r = Retriever(tmp_path, "fb", "page")
    hits, rec = audited_search(r, "dividend", 3, Filter(doc_ids=["B_2022_10K"]), tmp_path, "ron", "req-1")
    assert rec["index_id"] == r.index_id and rec["filters"]["doc_ids"] == ["B_2022_10K"]
    assert [h["chunk_id"] for h in rec["hits"]] == [h.chunk_id for h in hits]
    assert "declared" not in json.dumps(rec)  # chunk text is referenced, not copied
    audited_search(r, "revenue", 3, Filter(), tmp_path, "ron", "req-2")
    assert verify_chain(tmp_path / "audit/queries.jsonl").records == 2


# ---------------- eval metrics ----------------

def _golden(qid, doc, pages, question):
    return {"id": qid, "question_type": "t", "doc_name": doc, "question": question, "usable": True,
            "evidence": [{"doc_name": doc, "page_index": p, "text": ""} for p in pages]}


def test_eval_question_ranks_and_recall(tmp_path):
    _chunks(tmp_path)
    build_index(tmp_path, "fb", "page")
    r = Retriever(tmp_path, "fb", "page")
    res = evaluate_question(r, _golden("q", "B_2022_10K", [3, 2], "dividend revenue"), "doc")
    assert res.first_rank == 1 and res.found_pages_at[1] == 1 and res.found_pages_at[5] == 2


def test_eval_doc_scope_beats_or_equals_corpus(tmp_path):
    _chunks(tmp_path)
    build_index(tmp_path, "fb", "page")
    r = Retriever(tmp_path, "fb", "page")
    g = [_golden("q", "A_2018_10K", [1], "revenue")]  # page 2 in B mentions revenue more
    _, corpus = evaluate(r, g, "corpus")
    _, doc = evaluate(r, g, "doc")
    assert corpus["hit@1"] == 0.0 and doc["hit@1"] == 1.0


def test_summarize_mrr_and_misses():
    from findoc.eval.retrieval import QuestionResult
    ks = (1, 3, 5, 10, 20)
    a = QuestionResult("a", "t", [("D", 1)], 2, {k: (k >= 2) * 1 for k in ks}, [])
    b = QuestionResult("b", "t", [("D", 1)], None, {k: 0 for k in ks}, [])
    s = summarize([a, b])
    assert s["mrr"] == 0.25 and s["hit@1"] == 0.0 and s["hit@3"] == 0.5


def test_auto_scope_filters_and_reports_filtered_out_answers(tmp_path):
    from findoc.query import QueryUnderstanding

    _chunks(tmp_path)
    build_index(tmp_path, "fb", "page")
    r = Retriever(tmp_path, "fb", "page")
    qu = QueryUnderstanding(r.companies(), {"A": ["Alpha"], "B": ["Beta"]})
    good = _golden("q1", "A_2018_10K", [1], "Alpha 2018 revenue")      # right company + year
    wrong = _golden("q2", "A_2018_10K", [1], "Alpha 2022 revenue")     # wrong year filters answer out
    results, s = evaluate(r, [good, wrong], "auto", qu)
    assert results[0].first_rank == 1 and results[0].answer_in_scope
    assert not results[1].answer_in_scope and results[1].first_rank is None
    u = s["understanding"]
    assert (u["company_correct"], u["period_correct"], u["answer_filtered_out"]) == (2, 1, 1)
