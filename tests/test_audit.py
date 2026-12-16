import json

import pytest

from findoc.audit import GENESIS, AuditLog, audited_run, fileset_digest, redact, verify_chain
from findoc.chunk import chunk_corpus
from findoc.parse.run import parse_financebench
from tests.test_parse_chunk import REF, _setup, fake_extract


@pytest.fixture
def log(tmp_path):
    lg = AuditLog(tmp_path / "audit/runs.jsonl")
    for i in range(3):
        lg.append({"type": "run", "n": i})
    return lg


def _lines(lg):
    return lg.path.read_text().splitlines()


def _write(lg, lines):
    lg.path.write_text("\n".join(lines) + "\n")


# ---------------- hash chain ----------------

def test_chain_links_and_verifies(log):
    recs = log.records()
    assert [r["seq"] for r in recs] == [1, 2, 3]
    assert recs[0]["prev_hash"] == GENESIS
    assert recs[1]["prev_hash"] == recs[0]["record_hash"]
    assert verify_chain(log.path).ok and verify_chain(log.path).records == 3


def test_modified_record_detected(log):
    lines = _lines(log)
    rec = json.loads(lines[1]); rec["n"] = 99
    lines[1] = json.dumps(rec, sort_keys=True)
    _write(log, lines)
    res = verify_chain(log.path)
    assert not res.ok and res.bad_line == 2 and "modified" in res.reason


def test_deleted_record_detected(log):
    lines = _lines(log)
    _write(log, [lines[0], lines[2]])
    res = verify_chain(log.path)
    assert not res.ok and res.bad_line == 2


def test_reordered_records_detected(log):
    lines = _lines(log)
    _write(log, [lines[1], lines[0], lines[2]])
    assert not verify_chain(log.path).ok


def test_rehashing_a_record_still_breaks_the_next_link(log):
    """An attacker who edits a record AND recomputes its hash breaks the following record."""
    import hashlib
    from findoc.audit import canonical

    lines = _lines(log)
    rec = json.loads(lines[1]); rec.pop("record_hash"); rec["n"] = 99
    rec["record_hash"] = hashlib.sha256(canonical(rec)).hexdigest()
    lines[1] = json.dumps(rec, sort_keys=True)
    _write(log, lines)
    res = verify_chain(log.path)
    assert not res.ok and res.bad_line == 3 and "prev_hash" in res.reason


def test_missing_log_is_ok_and_empty(tmp_path):
    assert verify_chain(tmp_path / "none.jsonl").records == 0


# ---------------- redaction & fingerprints ----------------

def test_redact_hides_user_agent_but_keeps_shape():
    out = redact({"edgar": {"user_agent": "Ron r@x.com", "max_requests_per_sec": 8}})
    assert "r@x.com" not in json.dumps(out)
    assert out["edgar"]["user_agent"].startswith("redacted-sha256:")
    assert out["edgar"]["max_requests_per_sec"] == 8


def test_fileset_digest_changes_when_any_file_changes(tmp_path):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("1"); b.write_text("2")
    d1 = fileset_digest([a, b], tmp_path)
    assert fileset_digest([b, a], tmp_path) == d1  # order-independent
    b.write_text("3")
    assert fileset_digest([a, b], tmp_path)["digest"] != d1["digest"]


# ---------------- audited runs ----------------

def test_audited_run_records_success(tmp_path):
    cfg = {"edgar": {"user_agent": "Me me@x.com"}}
    with audited_run(tmp_path, "demo", {"x": 1}, cfg, repo_dir=tmp_path) as ctx:
        (tmp_path / "out.txt").write_text("hi")
        ctx.output("out", tmp_path / "out.txt")
        ctx.counts["n"] = 1
    (rec,) = AuditLog(tmp_path / "audit/runs.jsonl").records()
    assert rec["status"] == "ok" and rec["run_id"] == ctx.run_id
    assert rec["outputs"]["out"]["bytes"] == 2 and rec["counts"] == {"n": 1}
    assert "me@x.com" not in json.dumps(rec)
    assert rec["code"]["commit"] is None  # tmp_path is not a git repo
    assert "python" in rec["versions"]


def test_audited_run_records_failure_and_reraises(tmp_path):
    with pytest.raises(RuntimeError):
        with audited_run(tmp_path, "demo", {}, {}, repo_dir=tmp_path):
            raise RuntimeError("boom")
    (rec,) = AuditLog(tmp_path / "audit/runs.jsonl").records()
    assert rec["status"] == "error" and "boom" in rec["error"]
    assert verify_chain(tmp_path / "audit/runs.jsonl").ok


# ---------------- lineage through the pipeline ----------------

def test_run_ids_and_lineage_flow_to_chunks(tmp_path):
    _setup(tmp_path, ["A"])
    parse_financebench(tmp_path, REF, extract=fake_extract, version="fake-1", run_id="RUN-P")
    meta = json.loads((tmp_path / "processed/pages/financebench/A.meta.json").read_text())
    assert meta["run_id"] == "RUN-P"

    out, n = chunk_corpus(tmp_path, "financebench", "page", run_id="RUN-C")
    lin = json.loads((out.parent / "page.lineage.json").read_text())
    assert lin["run_id"] == "RUN-C" and lin["chunks"] == n
    (inp,) = lin["inputs"]
    assert inp["doc_id"] == "A" and inp["source_sha256"] == "sha-A" and inp["parse_run_id"] == "RUN-P"
    import hashlib
    assert lin["output_sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()


# ---------------- CLI wiring ----------------

def test_cli_failed_command_is_audited_and_chain_verifies(tmp_path, capsys):
    from findoc.cli import main

    cfg = tmp_path / "ingest.toml"
    cfg.write_text(f'[ingest]\ndata_dir = "{tmp_path}/data"\n')
    assert main(["chunk-coverage", "--config", str(cfg)]) == 1  # no chunk files yet
    assert main(["audit-verify", "--config", str(cfg)]) == 0
    (rec,) = AuditLog(tmp_path / "data/audit/runs.jsonl").records()
    assert rec["command"] == "chunk-coverage" and rec["status"] == "failed"
    assert "runs.jsonl: OK, 1 records" in capsys.readouterr().out
