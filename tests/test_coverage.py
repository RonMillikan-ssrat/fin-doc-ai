from findoc.eval.coverage import coverage, token_recall, tokens


def test_tokens_keep_financial_numbers():
    assert tokens("Capex $1,577.00 (2018)") == tokens("capex 1,577.00 2018")
    assert "1,577.00" in tokens("$1,577.00")


def test_token_recall_counts_multiplicity_and_ignores_order():
    ev = tokens("100 200 100")
    assert token_recall(ev, tokens("200 100 100 extra")) == 1.0
    assert token_recall(ev, tokens("100 200")) == 2 / 3


def _gold(text, usable=True):
    return {"usable": usable, "evidence": [{"doc_name": "D", "page_index": 3, "text": text}]}


def test_coverage_uses_best_chunk_on_evidence_page_only():
    chunks = [
        {"doc_id": "D", "page_index": 3, "text": "revenue 100"},
        {"doc_id": "D", "page_index": 3, "text": "cost 50"},
        {"doc_id": "D", "page_index": 4, "text": "revenue 100 cost 50"},  # wrong page
    ]
    rep = coverage([_gold("revenue 100 cost 50")], chunks, "t")
    assert rep.best == [0.5]  # evidence is split on page 3; page 4 doesn't count


def test_coverage_skips_unusable_and_missing_page_scores_zero():
    rep = coverage([_gold("x y", usable=False), _gold("a b")], [], "t")
    assert rep.passages == 1 and rep.best == [0.0]
