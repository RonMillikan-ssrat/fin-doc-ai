import json

import pytest

from findoc.financebench.dataset import (
    DOCINFO_FILE,
    QUESTIONS_FILE,
    data_url,
    mark_usable,
    parse_jsonl,
    pdf_url,
    referenced_docs,
    to_golden,
)
from findoc.financebench.ingest import ingest_financebench
from findoc.http import HttpClient
from tests.conftest import FakeSession

REF = "abc123"
PDF = b"%PDF-1.4 fake"


def qrow(qid, doc, evidence):
    return {
        "financebench_id": qid,
        "company": "3M",
        "doc_name": doc,
        "question_type": "metrics-generated",
        "question_reasoning": None,
        "question": f"q {qid}?",
        "answer": "$1",
        "justification": "",
        "evidence": [
            {"doc_name": d, "evidence_page_num": p, "evidence_text": "t", "evidence_text_full_page": "full"}
            for d, p in evidence
        ],
    }


def jsonl(rows) -> bytes:
    return "".join(json.dumps(r) + "\n" for r in rows).encode()


# ---------- dataset parsing ----------

def test_to_golden_keeps_zero_based_page_and_nulls_become_empty():
    it = to_golden(qrow("q1", "A_2018_10K", [("A_2018_10K", 0)]))
    assert it.evidence[0].page_index == 0
    assert it.reasoning == ""
    assert "evidence_text_full_page" not in json.dumps(it.to_dict())


def test_to_golden_rejects_bad_page_and_missing_evidence():
    with pytest.raises(ValueError, match="evidence_page_num"):
        to_golden(qrow("q1", "A", [("A", -1)]))
    with pytest.raises(ValueError, match="no evidence"):
        to_golden(qrow("q2", "A", []))


def test_referenced_docs_includes_cross_document_evidence():
    items = [to_golden(qrow("q1", "A", [("A", 1), ("B", 2)])), to_golden(qrow("q2", "C", [("C", 3)]))]
    assert referenced_docs(items) == ["A", "B", "C"]


def test_mark_usable_flags_missing_evidence_docs():
    items = [to_golden(qrow("q1", "A", [("A", 1), ("B", 2)])), to_golden(qrow("q2", "A", [("A", 3)]))]
    mark_usable(items, {"A"})
    assert [it.usable for it in items] == [False, True]
    assert items[0].missing_docs == ["B"]


# ---------- ingestion ----------

@pytest.fixture
def fb_routes():
    questions = [qrow("q1", "A", [("A", 5)]), qrow("q2", "B", [("B", 7), ("C", 1)])]
    docinfo = [{"doc_name": n, "company": "3M", "doc_type": "10k", "doc_period": 2018, "doc_link": "x"} for n in "ABC"]
    return {
        data_url(REF, QUESTIONS_FILE): (200, jsonl(questions)),
        data_url(REF, DOCINFO_FILE): (200, jsonl(docinfo)),
        pdf_url(REF, "A"): (200, PDF),
        pdf_url(REF, "B"): (200, PDF),
        pdf_url(REF, "C"): (200, PDF),
    }


def _client(routes, clock):
    session = FakeSession(routes)
    return HttpClient("test", session=session, clock=clock.now, sleep=clock.sleep), session


def test_ingest_downloads_and_writes_golden(fb_routes, clock, tmp_path):
    client, _ = _client(fb_routes, clock)
    res = ingest_financebench(client, tmp_path, REF)
    assert len(res.downloaded) == 5 and not res.failed
    assert (tmp_path / f"raw/financebench/{REF}/pdfs/C.pdf").read_bytes() == PDF
    golden = parse_jsonl(res.golden_path.read_bytes())
    assert [g["id"] for g in golden] == ["q1", "q2"]
    assert all(g["usable"] for g in golden)
    manifest = parse_jsonl((tmp_path / "raw/financebench/manifest.jsonl").read_bytes())
    pdf_rec = next(m for m in manifest if m["key"].endswith("A.pdf"))
    assert pdf_rec["doc_type"] == "10k" and pdf_rec["company"] == "3M"


def test_ingest_is_incremental(fb_routes, clock, tmp_path):
    client, session = _client(fb_routes, clock)
    ingest_financebench(client, tmp_path, REF)
    n = len(session.calls)
    res = ingest_financebench(client, tmp_path, REF)
    assert len(res.skipped) == 5 and not res.downloaded
    assert len(session.calls) == n
    assert res.usable == 2  # golden still rebuilt from local raw files


def test_non_pdf_body_is_rejected_and_question_marked_unusable(fb_routes, clock, tmp_path):
    fb_routes[pdf_url(REF, "C")] = (200, b"version https://git-lfs.github.com/spec/v1\n")
    client, _ = _client(fb_routes, clock)
    res = ingest_financebench(client, tmp_path, REF)
    assert [k for k, _ in res.failed] == [f"{REF}/pdfs/C.pdf"]
    assert not (tmp_path / f"raw/financebench/{REF}/pdfs/C.pdf").exists()
    golden = {g["id"]: g for g in parse_jsonl(res.golden_path.read_bytes())}
    assert golden["q1"]["usable"] is True
    assert golden["q2"]["usable"] is False and golden["q2"]["missing_docs"] == ["C"]
    assert res.usable == 1


def test_missing_pdf_404_is_recorded_not_fatal(fb_routes, clock, tmp_path):
    del fb_routes[pdf_url(REF, "A")]
    client, _ = _client(fb_routes, clock)
    res = ingest_financebench(client, tmp_path, REF)
    assert any("404" in err for _, err in res.failed)
    assert res.questions == 2 and res.usable == 1
