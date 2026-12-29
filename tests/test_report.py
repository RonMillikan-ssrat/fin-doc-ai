import json

import pytest

pytest.importorskip("matplotlib")

from findoc.report import EvalStore, build_report


def _run(base, run_id, entries):
    d = base / "eval" / "retrieval" / run_id
    d.mkdir(parents=True)
    summary = {}
    for (retr, tag, scope), (hits, firsts) in entries.items():
        summary[f"{retr}/{tag}/{scope}"] = {"questions": len(firsts)} | {f"hit@{k}": h for k, h in hits.items()}
        (d / f"{retr}-{tag}-{scope}.jsonl").write_text(
            "".join(json.dumps({"id": f"q{i}", "first_rank": f}) + "\n" for i, f in enumerate(firsts)))
    (d / "summary.json").write_text(json.dumps(summary))


HITS = {1: 0.1, 3: 0.2, 5: 0.3, 10: 0.4, 20: 0.5}


def test_store_prefers_latest_run_and_reads_legacy_keys(tmp_path):
    _run(tmp_path, "20261201T000000Z-a", {("bm25", "page", "corpus"): (HITS, [1, None])})
    _run(tmp_path, "20261202T000000Z-b", {("bm25", "page", "corpus"): ({**HITS, 5: 0.9}, [1, 2])})
    legacy = tmp_path / "eval/retrieval/20261130T000000Z-c"
    legacy.mkdir()
    (legacy / "summary.json").write_text(json.dumps({"page/auto": {**HITS, "questions": 2}}))
    st = EvalStore.load(tmp_path)
    s, run = st.get(("bm25", "page", "corpus"))
    assert s["hit@5"] == 0.9 and run == "20261202T000000Z-b"
    assert st.get(("bm25", "page", "auto"))[1] == "20261130T000000Z-c"


def test_build_report_writes_charts_with_provenance(tmp_path):
    entries = {(r, "page", sc): (HITS, [1, None, 3]) for r in ("bm25", "dense", "hybrid")
               for sc in ("corpus", "auto-company", "auto", "auto-soft", "auto-strip-soft", "doc")}
    _run(tmp_path, "20261216T000000Z-x", entries)
    out = tmp_path / "report"
    rep = build_report(tmp_path, out, "fin-doc-ai · test stamp")
    for name in ("progression.svg", "win_loss.svg", "hit_at_k.svg", "chunk_tradeoff.svg", "pipeline.svg"):
        assert (out / name).exists(), name
        assert "test stamp" in (out / name).read_text()
    assert rep["charts"]["progression.svg"]["source_runs"] == ["20261216T000000Z-x"]
    assert json.loads((out / "report.json").read_text())["charts"]["win_loss.svg"]["sha256"]


def test_report_is_byte_reproducible(tmp_path):
    _run(tmp_path, "20261216T000000Z-x", {("bm25", "page", "corpus"): (HITS, [1]),
                                          ("bm25", "page", "auto-soft"): (HITS, [1])})
    a = build_report(tmp_path, tmp_path / "a", "s")
    b = build_report(tmp_path, tmp_path / "b", "s")
    assert a["charts"]["progression.svg"]["sha256"] == b["charts"]["progression.svg"]["sha256"]


def test_answers_chart_uses_latest_judged_run(tmp_path):
    from findoc.report import chart_answers

    for run, judged in (("20261201T000000Z-a", True), ("20261202T000000Z-b", False)):
        d = tmp_path / "eval/answers" / run
        d.mkdir(parents=True)
        rows = [{"id": "q1", "insufficient": False, "retrieved_evidence": True,
                 "judge": "correct" if judged else None},
                {"id": "q2", "insufficient": True, "retrieved_evidence": False, "judge": "incorrect" if judged else None}]
        (d / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (d / "summary.json").write_text(json.dumps({"llm": {"model": "m"}, "judge_model": {"model": "j"}}))
    out = tmp_path / "answers.svg"
    assert chart_answers(tmp_path, out, "stamp") == ["20261201T000000Z-a"]   # unjudged newer run skipped
    text = out.read_text()
    assert "Declined (sources insufficient)" in text and "20261201T000000Z-a" in text


def test_hit_at_k_end_labels_do_not_overlap(tmp_path):
    """Real data put dense (0.78) and hybrid (0.75) end labels on top of each other."""
    import re

    close = {("dense", "page", "auto-soft"): ({**HITS, 20: 0.78}, [1]),
             ("hybrid", "page", "auto-soft"): ({**HITS, 20: 0.75}, [1])}
    _run(tmp_path, "20261216T000000Z-x", close)
    from findoc.report import EvalStore, chart_hit_at_k

    out = tmp_path / "h.svg"
    chart_hit_at_k(EvalStore.load(tmp_path), out, "s")
    ys = {m.group(2): float(m.group(1)) for m in
          re.finditer(r'y="([\d.]+)"[^>]*>(Dense \(bge-m3\) 0.78|Hybrid \(RRF\) 0.75)<', out.read_text())}
    assert len(ys) == 2 and abs(ys["Dense (bge-m3) 0.78"] - ys["Hybrid (RRF) 0.75"]) >= 9  # >= one 8.5px line
