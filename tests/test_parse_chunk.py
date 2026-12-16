import json
from pathlib import Path

import pytest

from findoc.chunk import chunk_corpus, chunk_page, strategy_tag, window_texts
from findoc.parse.pdf import clean_text
from findoc.parse.run import parse_financebench
from findoc.storage import Manifest

REF = "r1"
TABLE_PAGE = "Cash flow statement for the year\n" + "\n".join(
    f"Line item {i} 1,{i:03d} 2,{i:03d} 3,{i:03d}" for i in range(40)
)


# ---------- cleaning ----------

def test_clean_text_collapses_spaces_keeps_lines():
    assert clean_text("a   b\t c\r\n\r\n\r\n\r\nd\x00") == "a b c\n\nd"


# ---------- window chunking ----------

def test_window_respects_size_and_keeps_lines_whole():
    chunks = window_texts(TABLE_PAGE, size=60, overlap=0)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c.split()) <= 60
    rebuilt = [ln for c in chunks for ln in c.split("\n")]
    assert rebuilt == [ln for ln in TABLE_PAGE.split("\n")]  # no line split or lost


def test_window_overlap_repeats_trailing_lines():
    chunks = window_texts(TABLE_PAGE, size=60, overlap=12)
    for a, b in zip(chunks, chunks[1:]):
        assert b.split("\n")[0] in a.split("\n")  # next chunk starts inside previous


def test_window_splits_overlong_line():
    chunks = window_texts(" ".join(["w"] * 25), size=10, overlap=0)
    assert [len(c.split()) for c in chunks] == [10, 10, 5]


def test_window_rejects_bad_params():
    with pytest.raises(ValueError):
        window_texts("x", size=10, overlap=10)


# ---------- chunk records ----------

PAGE = {"doc_id": "3M_2018_10K", "source": "financebench", "page_index": 59, "text": TABLE_PAGE}
META = {"company": "3M", "doc_type": "10k", "doc_period": 2018}


def test_page_strategy_one_chunk_with_metadata():
    (c,) = chunk_page(PAGE, META, "page")
    assert c.chunk_id == "3M_2018_10K:p0059:c00"
    assert (c.page_index, c.company, c.doc_period, c.strategy) == (59, "3M", 2018, "page")


def test_window_chunks_all_cite_same_page_and_ids_deterministic():
    a = chunk_page(PAGE, META, "window", 60, 10)
    b = chunk_page(PAGE, META, "window", 60, 10)
    assert a == b
    assert {c.page_index for c in a} == {59}
    assert a[0].strategy == "window-60-10"


def test_blank_page_produces_no_chunks():
    assert chunk_page(PAGE | {"text": "  3M \n"}, META, "page") == []


def test_strategy_tag_unknown():
    with pytest.raises(ValueError):
        strategy_tag("semantic")


# ---------- parse runner (fake extractor; real PDFs are covered by the CLI run) ----------

def fake_extract(path: Path) -> list[str]:
    if "BAD" in path.name:
        raise RuntimeError("corrupt")
    return ["cover", TABLE_PAGE, ""]


def _setup(tmp_path, docs):
    m = Manifest(tmp_path / "raw/financebench/manifest.jsonl", key="key")
    for d in docs:
        key = f"{REF}/pdfs/{d}.pdf"
        (tmp_path / "raw/financebench" / key).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "raw/financebench" / key).write_bytes(b"%PDF-")
        m.append({"key": key, "sha256": f"sha-{d}", "doc_name": d, "company": "Co", "doc_type": "10k", "doc_period": 2020})
    m.append({"key": f"{REF}/data/q.jsonl", "sha256": "x"})  # non-PDF entries ignored


def test_parse_writes_pages_and_meta(tmp_path):
    _setup(tmp_path, ["A"])
    res = parse_financebench(tmp_path, REF, extract=fake_extract, version="fake-1")
    assert res.parsed == ["A"] and res.pages == 3 and res.empty_pages == 2
    out = tmp_path / "processed/pages/financebench"
    pages = [json.loads(l) for l in (out / "A.jsonl").read_text().splitlines()]
    assert [p["page_index"] for p in pages] == [0, 1, 2]
    assert pages[1]["source_sha256"] == "sha-A"
    meta = json.loads((out / "A.meta.json").read_text())
    assert meta["extractor"] == "fake-1" and meta["pages"] == 3


def test_parse_incremental_and_reparses_on_version_change(tmp_path):
    _setup(tmp_path, ["A"])
    parse_financebench(tmp_path, REF, extract=fake_extract, version="fake-1")
    assert parse_financebench(tmp_path, REF, extract=fake_extract, version="fake-1").skipped == ["A"]
    assert parse_financebench(tmp_path, REF, extract=fake_extract, version="fake-2").parsed == ["A"]


def test_parse_failure_isolated(tmp_path):
    _setup(tmp_path, ["A", "BAD"])
    res = parse_financebench(tmp_path, REF, extract=fake_extract, version="fake-1")
    assert res.parsed == ["A"] and res.failed[0][0] == "BAD"
    assert not (tmp_path / "processed/pages/financebench/BAD.meta.json").exists()


def test_parse_parallel_matches_serial(tmp_path):
    _setup(tmp_path, ["A", "B"])
    res = parse_financebench(tmp_path, REF, workers=2, extract=fake_extract, version="fake-1")
    assert sorted(res.parsed) == ["A", "B"]


def test_chunk_corpus_end_to_end(tmp_path):
    _setup(tmp_path, ["A", "B"])
    parse_financebench(tmp_path, REF, extract=fake_extract, version="fake-1")
    out, n = chunk_corpus(tmp_path, "financebench", "page")
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert n == len(rows) == 2  # one non-blank page per doc
    assert {r["chunk_id"] for r in rows} == {"A:p0001:c00", "B:p0001:c00"}
    assert rows[0]["company"] == "Co"
