"""Command line entry point.

    findoc ingest-edgar [--dry-run]
    findoc ingest-financebench
    findoc validate-golden
    findoc parse-financebench [--workers N]
    findoc chunk [--strategy page|window --size N --overlap N]
    findoc chunk-coverage
    findoc audit-verify
    findoc audit-log [--last N]

All commands take --config (default config/ingest.toml). Every command except
the two audit commands runs inside an audited run: one tamper-evident record
in data/audit/runs.jsonl per invocation, success or failure.
"""
from __future__ import annotations

import argparse
import logging
import sys
import tomllib
from datetime import date
from pathlib import Path

from .audit import AuditLog, audited_run, verify_chain
from .chunk import chunk_corpus, strategy_tag
from .edgar.client import EdgarClient
from .edgar.ingest import download_filings, list_filings
from .eval.coverage import THRESHOLDS, coverage_files
from .financebench.ingest import ingest_financebench
from .financebench.validate import validate_local
from .http import HttpClient
from .parse.run import parse_financebench

REPO_DIR = Path(__file__).resolve().parents[2]  # src/findoc/cli.py -> repo root


def load_config(path: Path) -> dict:
    with path.open("rb") as fh:
        cfg = tomllib.load(fh)
    local = path.with_name("local.toml")
    if local.exists():
        with local.open("rb") as fh:
            for section, values in tomllib.load(fh).items():
                cfg.setdefault(section, {}).update(values)
    return cfg


def _data_dir(cfg: dict) -> Path:
    return Path(cfg["ingest"]["data_dir"])


# ------------------------------------------------------------------ commands

def cmd_ingest_edgar(args, cfg, ctx) -> int:
    e, i = cfg["edgar"], cfg["ingest"]
    client = EdgarClient(e["user_agent"], max_requests_per_sec=e.get("max_requests_per_sec", 8))
    filings = list_filings(
        client, i["tickers"], set(i["forms"]),
        date.fromisoformat(i["start_date"]), date.fromisoformat(i["end_date"]),
    )
    by_form: dict[str, int] = {}
    for f in filings:
        by_form[f.form] = by_form.get(f.form, 0) + 1
    ctx.counts.update(selected=len(filings), by_form=by_form, dry_run=bool(args.dry_run))
    print(f"selected {len(filings)} filings: {by_form}")
    if args.dry_run:
        for f in filings[:10]:
            print(f"  {f.filing_date} {f.ticker} {f.form:6} {f.url}")
        if len(filings) > 10:
            print(f"  ... {len(filings) - 10} more")
        return 0
    manifest = _data_dir(cfg) / "raw" / "edgar" / "manifest.jsonl"
    ctx.input("manifest_before", manifest)
    res = download_filings(client, filings, _data_dir(cfg), run_id=ctx.run_id)
    ctx.output("manifest_after", manifest)
    ctx.counts.update(downloaded=len(res.downloaded), skipped=len(res.skipped), failed=res.failed)
    print(f"downloaded={len(res.downloaded)} skipped={len(res.skipped)} failed={len(res.failed)}")
    for acc, err in res.failed:
        print(f"  FAILED {acc}: {err}")
    return 1 if res.failed else 0


def cmd_ingest_financebench(args, cfg, ctx) -> int:
    fb = cfg["financebench"]
    ua = cfg.get("edgar", {}).get("user_agent") or "findoc"
    client = HttpClient(ua, max_requests_per_sec=fb.get("max_requests_per_sec", 4))
    manifest = _data_dir(cfg) / "raw" / "financebench" / "manifest.jsonl"
    ctx.input("manifest_before", manifest)
    res = ingest_financebench(client, _data_dir(cfg), fb["ref"], run_id=ctx.run_id)
    ctx.output("manifest_after", manifest)
    if res.golden_path:
        ctx.output("golden", res.golden_path)
    ctx.counts.update(downloaded=len(res.downloaded), skipped=len(res.skipped), failed=res.failed,
                      questions=res.questions, usable=res.usable)
    print(f"downloaded={len(res.downloaded)} skipped={len(res.skipped)} failed={len(res.failed)}")
    for key, err in res.failed:
        print(f"  FAILED {key}: {err}")
    if res.golden_path:
        print(f"golden set: {res.questions} questions, {res.usable} usable -> {res.golden_path}")
    return 1 if res.failed else 0


def cmd_validate_golden(args, cfg, ctx) -> int:
    d = _data_dir(cfg)
    ctx.input("golden", d / "golden" / "financebench.jsonl")
    ctx.input("financebench_manifest", d / "raw" / "financebench" / "manifest.jsonl")
    rep = validate_local(d, cfg["financebench"]["ref"])
    ctx.counts.update(checked=rep.checked, exact=rep.exact, shifted=rep.shifted,
                      weak=rep.weak, out_of_range=rep.out_of_range)
    print(f"evidence pages checked={rep.checked} exact={rep.exact} "
          f"shifted={len(rep.shifted)} weak={len(rep.weak)} out_of_range={len(rep.out_of_range)}")
    for label, items in (("SHIFTED", rep.shifted), ("WEAK", rep.weak), ("OUT_OF_RANGE", rep.out_of_range)):
        for it in items:
            print(f"  {label} {it}")
    return 0 if rep.ok else 1


def cmd_parse_financebench(args, cfg, ctx) -> int:
    import time

    d = _data_dir(cfg)
    workers = args.workers or cfg.get("parse", {}).get("workers", 1)
    ctx.input("financebench_manifest", d / "raw" / "financebench" / "manifest.jsonl")
    t0 = time.monotonic()
    res = parse_financebench(d, cfg["financebench"]["ref"], workers=workers, run_id=ctx.run_id)
    pages_dir = d / "processed" / "pages" / "financebench"
    ctx.add_fileset("output", "pages", sorted(pages_dir.glob("*.jsonl")))
    ctx.counts.update(parsed=len(res.parsed), skipped=len(res.skipped), failed=res.failed,
                      pages=res.pages, empty_pages=res.empty_pages, workers=workers)
    print(f"parsed={len(res.parsed)} skipped={len(res.skipped)} failed={len(res.failed)} "
          f"pages={res.pages} empty_pages={res.empty_pages} workers={workers} "
          f"elapsed={time.monotonic() - t0:.0f}s")
    for doc, err in res.failed:
        print(f"  FAILED {doc}: {err}")
    return 1 if res.failed else 0


def cmd_chunk(args, cfg, ctx) -> int:
    d = _data_dir(cfg)
    specs = cfg.get("chunk", {}).get("strategies", [{"strategy": "page"}])
    if args.strategy:
        specs = [{"strategy": args.strategy, "size": args.size, "overlap": args.overlap}]
    ctx.add_fileset("input", "pages", sorted((d / "processed" / "pages" / args.source).glob("*.jsonl")))
    for spec in specs:
        size, overlap = spec.get("size", 0), spec.get("overlap", 0)
        out, n = chunk_corpus(d, args.source, spec["strategy"], size, overlap, run_id=ctx.run_id)
        tag = strategy_tag(spec["strategy"], size, overlap)
        ctx.output(tag, out)
        ctx.output(f"{tag}.lineage", out.with_name(f"{tag}.lineage.json"))
        ctx.counts[tag] = n
        print(f"{out}: {n} chunks")
    return 0


def cmd_chunk_coverage(args, cfg, ctx) -> int:
    d = _data_dir(cfg)
    paths = sorted((d / "processed" / "chunks" / args.source).glob("*.jsonl"))
    if not paths:
        print("no chunk files; run `findoc chunk` first")
        return 1
    golden = d / "golden" / "financebench.jsonl"
    ctx.input("golden", golden)
    for p in paths:
        ctx.input(p.stem, p)
    for rep in coverage_files(golden, paths):
        ctx.counts[rep.tag] = {f">={t}": rep.at_least(t) for t in THRESHOLDS} | {"passages": rep.passages}
        print(rep.line())
    return 0


def cmd_audit_verify(args, cfg) -> int:
    path = _data_dir(cfg) / "audit" / "runs.jsonl"
    res = verify_chain(path)
    if res.ok:
        print(f"audit log OK: {res.records} records, hash chain intact ({path})")
        return 0
    print(f"audit log BROKEN at line {res.bad_line}: {res.reason} "
          f"({res.records} records verified before it)")
    return 1


def cmd_audit_log(args, cfg) -> int:
    recs = AuditLog(_data_dir(cfg) / "audit" / "runs.jsonl").records()
    for r in recs[-args.last:]:
        code = r.get("code", {})
        commit = (code.get("commit") or "no-git")[:8] + ("+dirty" if code.get("dirty") else "")
        print(f"{r['seq']:4d} {r['started_at']} {r['status']:5} {r['command']:20} "
              f"{r['elapsed_s']:8.1f}s  {commit:15} {r['run_id']}")
    return 0


# ------------------------------------------------------------------ main

AUDITED = {
    "ingest-edgar": cmd_ingest_edgar,
    "ingest-financebench": cmd_ingest_financebench,
    "validate-golden": cmd_validate_golden,
    "parse-financebench": cmd_parse_financebench,
    "chunk": cmd_chunk,
    "chunk-coverage": cmd_chunk_coverage,
}
UNAUDITED = {"audit-verify": cmd_audit_verify, "audit-log": cmd_audit_log}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="findoc")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, help):
        sp = sub.add_parser(name, help=help)
        sp.add_argument("--config", default="config/ingest.toml")
        return sp

    add("ingest-edgar", "download EDGAR filings").add_argument(
        "--dry-run", action="store_true", help="list filings without downloading")
    add("ingest-financebench", "download FinanceBench + build golden set")
    add("validate-golden", "check evidence page indexes against local PDFs")
    add("parse-financebench", "extract per-page text from FinanceBench PDFs").add_argument(
        "--workers", type=int, default=0, help="processes (default: parse.workers in config)")
    ch = add("chunk", "chunk parsed pages (strategies from config unless --strategy)")
    ch.add_argument("--source", default="financebench")
    ch.add_argument("--strategy", choices=["page", "window"])
    ch.add_argument("--size", type=int, default=300)
    ch.add_argument("--overlap", type=int, default=50)
    add("chunk-coverage", "how often golden evidence fits inside one chunk").add_argument(
        "--source", default="financebench")
    add("audit-verify", "verify the audit log hash chain")
    add("audit-log", "show recent audited runs").add_argument("--last", type=int, default=20)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = load_config(Path(args.config))
    if args.cmd in UNAUDITED:
        return UNAUDITED[args.cmd](args, cfg)
    arg_record = {k: v for k, v in vars(args).items() if k != "cmd"}
    with audited_run(_data_dir(cfg), args.cmd, arg_record, cfg, repo_dir=REPO_DIR) as ctx:
        rc = AUDITED[args.cmd](args, cfg, ctx)
        if rc != 0:
            ctx.status = "failed"
        print(f"run_id={ctx.run_id}")
        return rc


if __name__ == "__main__":
    sys.exit(main())
