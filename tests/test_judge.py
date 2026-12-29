import csv
import json

import pytest

from findoc.eval.answers import AnswerResult, cohen_kappa, judge_sample, summarize_answers
from tests.test_retrieval import _chunks, _golden


def res(i, insufficient=False, evidence=True, judge="correct"):
    return AnswerResult(id=f"q{i}", question_type="t", gold="g", answer="a", insufficient=insufficient,
                        retrieved_evidence=evidence, cited_evidence=evidence and not insufficient,
                        citations_all_valid=True, n_citations=1, numeric=None, judge=judge,
                        judge_input_tokens=10, judge_output_tokens=2)


def test_selective_answering_separates_refusals_from_errors():
    rows = ([res(i) for i in range(8)] + [res(8, judge="incorrect")]                 # answered with evidence
            + [res(9, evidence=False, judge="partially_correct")]                     # answered, no evidence
            + [res(10 + i, insufficient=True, evidence=False, judge="incorrect") for i in range(5)])
    s = summarize_answers(rows)["selective"]
    assert s["coverage"] == round(10 / 15, 4)
    assert s["answered_correct_rate"] == 0.8 and s["answered_incorrect_rate"] == 0.1
    assert s["answered_with_evidence_correct_rate"] == round(8 / 9, 4)
    assert summarize_answers(rows)["judge_input_tokens"] == 150


def test_cohen_kappa_known_values():
    assert cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    # po = 0.5, pe = 0.5 -> kappa 0
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == 0.0
    # textbook 2x2: 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no -> po .7, pe .5 -> .4
    a = ["y"] * 25 + ["n"] * 25
    b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert cohen_kappa(a, b) == pytest.approx(0.4)


def test_judge_sample_is_stratified_and_deterministic():
    rows = ([{"id": f"c{i}", "judge": "correct"} for i in range(80)]
            + [{"id": f"i{i}", "judge": "incorrect"} for i in range(18)]
            + [{"id": "p0", "judge": "partially_correct"}, {"id": "x", "judge": None}])
    s1, s2 = judge_sample(rows, 10, seed=1), judge_sample(rows, 10, seed=1)
    assert s1 == s2
    verdicts = [r["judge"] for r in s1]
    assert verdicts.count("partially_correct") == 1          # rare class still represented
    assert verdicts.count("correct") > verdicts.count("incorrect") >= 1
    assert judge_sample(rows, 10, seed=2) != s1


class FakeLLM:
    def __init__(self, model, text):
        self.provider, self.model, self.text = "fake", model, text

    def complete(self, system, user):
        from findoc.llm import LLMResponse
        return LLMResponse(self.text, self.model, self.provider, 50, 5, 1.0, "end_turn", "r")

    def describe(self):
        return {"provider": "fake", "model": self.model}


def _project(tmp_path):
    data = tmp_path / "data"
    _chunks(data)
    (data / "processed/chunks/financebench").mkdir(parents=True)
    (data / "processed/chunks/fb/page.jsonl").rename(data / "processed/chunks/financebench/page.jsonl")
    from findoc.retrieve import build_index
    build_index(data, "financebench", "page")
    (data / "golden").mkdir()
    items = [_golden(f"q{i}", "B_2022_10K", [3], "dividend declared per share") for i in range(4)]
    for it in items:
        it["answer"] = "Dividend declared per share"
    (data / "golden/financebench.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    cfg = tmp_path / "ingest.toml"
    cfg.write_text(f'[ingest]\ndata_dir = "{data}"\n[llm]\nmodel = "answerer"\n[judge]\nmodel = "grader"\n')
    return data, cfg


def test_eval_answers_cli_with_judge_then_spot_check(tmp_path, monkeypatch, capsys):
    import findoc.cli as cli

    data, cfg = _project(tmp_path)

    def fake_make_llm(spec, session=None):
        if spec.model == "grader":
            return FakeLLM("grader", '{"verdict": "correct", "reason": "same"}')
        return FakeLLM("answerer", '{"answer": "Dividend declared [S1].", "citations": ["S1"], "insufficient": false}')

    monkeypatch.setattr(cli, "make_llm", fake_make_llm)
    common = ["--config", str(cfg), "--retriever", "bm25", "--entities", str(tmp_path / "none.toml")]
    assert cli.main(["eval-answers", "--judge", *common]) == 0
    run_dir = sorted((data / "eval/answers").iterdir())[-1]
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["judge_model"]["model"] == "grader" and summary["llm"]["model"] == "answerer"
    assert summary["judge"]["correct"] == 4 and summary["judge_input_tokens"] == 200
    row = json.loads((run_dir / "answers.jsonl").read_text().splitlines()[0])
    assert row["judge_raw"].startswith('{"verdict"')

    assert cli.main(["judge-sample", "--config", str(cfg), "--n", "3"]) == 0
    sample = run_dir / "judge_sample_seed0.csv"
    rows = list(csv.DictReader(sample.open()))
    assert all(r["question"] == "dividend declared per share" for r in rows)   # filled from golden set
    assert cli.main(["judge-sample", "--config", str(cfg), "--n", "3"]) == 1       # won't overwrite labels
    rows[0]["human_verdict"] = "correct"
    rows[1]["human_verdict"] = "incorrect"
    with sample.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    capsys.readouterr()
    assert cli.main(["judge-agreement", "--config", str(cfg), str(sample)]) == 0
    out = capsys.readouterr().out
    assert "labeled 2: judge agrees with you on 1 (50%)" in out

    assert cli.main(["eval-answers", *common]) == 0          # second run, no judge
    runs = sorted(p.name for p in (data / "eval/answers").iterdir())
    capsys.readouterr()
    assert cli.main(["eval-compare-answers", "--config", str(cfg), runs[0], runs[1]]) == 0
    assert "answered  wins   0  losses   0  ties   4" in capsys.readouterr().out
    assert cli.main(["audit-verify", "--config", str(cfg)]) == 0


def test_judge_agreement_reads_excel_utf8_bom_csv(tmp_path, capsys):
    import findoc.cli as cli

    data, cfg = _project(tmp_path)
    f = tmp_path / "labels.csv"
    f.write_text("id,judge,human_verdict,human_notes\r\nq1,correct,correct,\r\nq2,incorrect,correct,ok\r\n",
                 encoding="utf-8-sig")
    assert cli.main(["judge-agreement", "--config", str(cfg), str(f)]) == 0
    assert "labeled 2: judge agrees with you on 1 (50%)" in capsys.readouterr().out


def test_rejudge_regrades_stored_answers_without_reanswering(tmp_path, monkeypatch, capsys):
    import findoc.cli as cli

    data, cfg = _project(tmp_path)
    calls = {"answerer": 0, "old": 0, "new": 0}

    def first_llm(spec, session=None):
        if spec.model == "grader":  # first run's judge says "correct" for everything
            return Counting("old", '{"verdict": "correct", "reason": "x"}')
        return Counting("answerer", '{"answer": "Dividend declared [S1].", "citations": ["S1"], "insufficient": false}')

    class Counting(FakeLLM):
        def complete(self, system, user):
            calls[self.model] += 1
            return super().complete(system, user)

    monkeypatch.setattr(cli, "make_llm", first_llm)
    common = ["--config", str(cfg), "--retriever", "bm25", "--entities", str(tmp_path / "none.toml")]
    assert cli.main(["eval-answers", "--judge", *common]) == 0
    (src_run,) = [p.name for p in (data / "eval/answers").iterdir()]

    verdicts = iter(['{"verdict": "incorrect", "reason": "y"}', '{"verdict": "correct", "reason": "z"}'] * 2)

    class Strict(FakeLLM):
        def complete(self, system, user):
            calls["new"] += 1
            assert "Candidate answer: Dividend declared [S1]." in user and "Question: dividend" in user
            self.text = next(verdicts)
            return super().complete(system, user)

    monkeypatch.setattr(cli, "make_llm", lambda spec, session=None: Strict("strict-grader", ""))
    before = calls["answerer"]
    capsys.readouterr()
    assert cli.main(["rejudge", "--config", str(cfg), src_run]) == 0
    assert calls["answerer"] == before and calls["new"] == 4       # graded only, nothing re-answered
    out = capsys.readouterr().out
    assert "same verdict 2/4" in out and "before but not now: 2" in out
    (new_run,) = [p for p in (data / "eval/answers").iterdir() if p.name != src_run]  # same-second ids
    s = json.loads((new_run / "summary.json").read_text())
    assert s["rejudge_of"] == src_run and s["judge_model"]["model"] == "strict-grader"
    assert s["llm"]["model"] == "answerer" and s["judge"] == {"incorrect": 2, "correct": 2, "correct_rate": 0.5}
    row = json.loads((new_run / "answers.jsonl").read_text().splitlines()[0])
    assert row["previous_judge"] == "correct" and row["judge"] == "incorrect"
    # the two runs can be compared directly
    assert cli.main(["eval-compare-answers", "--config", str(cfg), src_run, new_run.name]) == 0


def test_parse_judge_recovers_verdict_from_truncated_json():
    from findoc.eval.answers import parse_judge

    v, reason = parse_judge('{"verdict": "partially_correct", "reason": "The candidate correctly concludes that cash fell')
    assert v == "partially_correct" and reason.startswith("(reason truncated)")
    assert parse_judge("")[0] == "unparsed"                      # empty text (budget used before any text)


def test_anthropic_records_content_types(monkeypatch):
    from findoc.llm import AnthropicLLM, LLMSpec
    from tests.test_answer import FakeResp, FakeSession

    monkeypatch.setenv("K", "x")
    sess = FakeSession([FakeResp(200, {"model": "m", "stop_reason": "max_tokens",
                                      "content": [{"type": "thinking", "thinking": "..."}],
                                      "usage": {"input_tokens": 5, "output_tokens": 300}})])
    r = AnthropicLLM(LLMSpec(api_key_env="K"), session=sess).complete("s", "u")
    assert r.text == "" and r.content_types == ["thinking"] and r.stop_reason == "max_tokens"


def test_summary_counts_judge_failures():
    rows = [res(1), res(2, judge="unparsed")]
    rows[1].judge_stop_reason = "max_tokens"
    s = summarize_answers(rows)
    assert s["judge_unparsed"] == 1 and s["judge_hit_max_tokens"] == 1
