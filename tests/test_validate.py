from findoc.financebench.validate import similarity, validate_rows

PAGES = {"D": ["cover page", "income statement revenue 100", "cash flow capex 1577", "notes"]}


def ev_row(qid, page, full):
    return {"financebench_id": qid, "evidence": [{"doc_name": "D", "evidence_page_num": page, "evidence_text_full_page": full}]}


def run(rows):
    return validate_rows(rows, lambda d: len(PAGES[d]), lambda d, i: PAGES[d][i])


def test_similarity_ignores_whitespace():
    assert similarity("cash  flow\n capex", "cashflowcapex") == 1.0


def test_exact_match():
    rep = run([ev_row("q1", 2, "cash flow capex 1577")])
    assert rep.ok and rep.exact == 1


def test_off_by_one_detected():
    rep = run([ev_row("q1", 1, "cash flow capex 1577")])  # true page is 2
    assert not rep.ok and rep.shifted == [("q1", "D", 1, 1)]


def test_out_of_range_detected():
    rep = run([ev_row("q1", 9, "x")])
    assert rep.out_of_range == [("q1", "D", 9)]


def test_weak_match_detected():
    rep = run([ev_row("q1", 2, "completely different text about something else entirely")])
    assert len(rep.weak) == 1
