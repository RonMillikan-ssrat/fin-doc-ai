"""Command line entry point.

    findoc ingest-edgar [--dry-run]
    findoc ingest-financebench
    findoc validate-golden
    findoc parse-financebench [--workers N]
    findoc chunk [--strategy page|window --size N --overlap N]
    findoc chunk-coverage
    findoc index
    findoc search "query" [--index page] [--k 5] [--doc D] [--company C] [--max-period YYYY]
    findoc eval-retrieval [--scope all|both|corpus|auto|auto-company|doc]
    findoc eval-compare auto auto-soft [--index page] [--run RUN_ID]
    findoc audit-verify
    findoc audit-log [--last N]

All commands take --config (default config/ingest.toml). Every command except
the two audit commands runs inside an audited run: one tamper-evident record
in data/audit/runs.jsonl per invocation, success or failure.
"""
from __future__ import annotations

import argparse
import json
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
from .index.bm25 import BM25Params
from .query import QueryUnderstanding
from .retrieve import Filter, Retriever, audited_search, build_index
from .eval.compare import compare, load_results
from .eval.retrieval import ALL_SCOPES, KS, evaluate, load_golden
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


def cmd_index(args, cfg, ctx) -> int:
    d = _data_dir(cfg)
    params = BM25Params(**cfg.get("bm25", {}))
    tags = [args.tag] if args.tag else cfg.get("index", {}).get("tags", ["page"])
    for tag in tags:
        chunk_file = d / "processed" / "chunks" / args.source / f"{tag}.jsonl"
        ctx.input(tag, chunk_file)
        info = build_index(d, args.source, tag, params, run_id=ctx.run_id)
        ctx.output(f"{tag}/index.json", d / "index" / "bm25" / args.source / tag / "index.json")
        ctx.counts[tag] = {k: info[k] for k in ("index_id", "n_chunks", "vocab_size", "build_seconds")}
        print(f"{tag:15} {info['index_id']}  chunks={info['n_chunks']} vocab={info['vocab_size']} "
              f"built in {info['build_seconds']}s")
    return 0


def load_aliases(path: str) -> tuple[dict, Path]:
    p = Path(path)
    if not p.exists():
        return {}, p
    with p.open("rb") as fh:
        return tomllib.load(fh).get("aliases", {}), p


def cmd_search(args, cfg, ctx) -> int:
    import getpass

    d = _data_dir(cfg)
    r = Retriever(d, args.source, args.index)
    f = Filter(doc_ids=args.doc or [], companies=args.company or [], doc_types=args.doc_type or [],
               max_period=args.max_period)
    text = args.query
    if args.auto:
        u = QueryUnderstanding(r.companies(), load_aliases(args.entities)[0]).parse(
            args.query, soft_period=True)
        auto = u.to_filter()
        f.companies = f.companies or auto.companies
        if f.max_period is None and auto.max_period is not None:
            f.min_period, f.max_period = auto.min_period, auto.max_period
        text = u.residual_query(strip_company=True, strip_period=False) if args.strip else args.query
        ctx.counts["understanding"] = u.to_dict()
        print(f"understood: companies={u.companies} period={f.min_period}..{f.max_period} "
              f"rule={u.period_rule or '-'} (matched {u.matched})")
        print(f"scored query: {text!r}")
    hits, rec = audited_search(r, text, args.k, f, d, getpass.getuser(), ctx.run_id,
                               original_query=args.query)
    ctx.counts.update(index_id=r.index_id, hits=len(hits), query_audit_seq=rec["seq"])
    print(f"index {r.index_id} ({args.index}), {len(hits)} hits, {rec['latency_ms']} ms")
    for h in hits:
        snippet = " ".join(h.text.split())[: args.snippet]
        print(f"{h.rank:3d}  {h.score:8.3f}  {h.citation():32}  {snippet}")
    return 0


def cmd_eval_retrieval(args, cfg, ctx) -> int:
    d = _data_dir(cfg)
    golden_path = d / "golden" / "financebench.jsonl"
    ctx.input("golden", golden_path)
    golden = load_golden(golden_path)
    tags = [args.index] if args.index else cfg.get("index", {}).get("tags", ["page"])
    scopes = {"both": ["corpus", "doc"], "all": ALL_SCOPES}.get(args.scope, [args.scope])
    aliases, ent_path = load_aliases(args.entities)
    if any(s.startswith("auto") for s in scopes):
        ctx.input("entities", ent_path)
    out_dir = d / "eval" / "retrieval" / ctx.run_id
    summary = {}
    understanding_lines = []
    header = f"{'index':15} {'scope':12} " + " ".join(f"hit@{k:<3}" for k in KS) + "  rec@5   MRR"
    print(header)
    for tag in tags:
        r = Retriever(d, args.source, tag)
        qu = QueryUnderstanding(r.companies(), aliases)
        for scope in scopes:
            results, s = evaluate(r, golden, scope, qu)
            s["index_id"] = r.index_id
            summary[f"{tag}/{scope}"] = s
            path = out_dir / f"{tag}-{scope}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(x.to_dict()) + "\n" for x in results))
            ctx.output(f"{tag}-{scope}", path)
            print(f"{tag:15} {scope:12} " + " ".join(f"{s[f'hit@{k}']:<7.3f}" for k in KS)
                  + f"  {s['recall@5']:.3f}  {s['mrr']:.3f}")
            if "understanding" in s:
                understanding_lines.append((tag, scope, s["understanding"]))
    printed = set()
    for tag, scope, u in understanding_lines:  # parser results don't depend on the index
        rule = "soft" if "soft" in scope else "latest"
        if rule in printed or scope == "auto-company":
            continue
        printed.add(rule)
        n = u["questions"]
        print(f"query understanding ({rule} period rule): company detected {u['company_detected']}/{n}, "
              f"correct {u['company_correct']}; period detected {u['period_detected']}/{n}, "
              f"correct {u['period_correct']}")
    for tag, scope, u in understanding_lines:
        print(f"  {tag:15} {scope:12} answer filtered out: {u['answer_filtered_out']}/{u['questions']}")
    spath = out_dir / "summary.json"
    spath.write_text(json.dumps(summary, indent=1))
    ctx.output("summary", spath)
    ctx.counts["summary"] = summary
    print(f"per-question results: {out_dir}")
    return 0


def cmd_eval_compare(args, cfg, ctx) -> int:
    base = _data_dir(cfg) / "eval" / "retrieval"
    run = args.run or sorted(p.name for p in base.iterdir() if p.is_dir())[-1]
    pa = base / run / f"{args.index}-{args.a}.jsonl"
    pb = base / run / f"{args.index}-{args.b}.jsonl"
    ctx.input("a", pa)
    ctx.input("b", pb)
    a, b = load_results(pa), load_results(pb)
    print(f"eval run {run}, index {args.index}: {args.b} (B) vs {args.a} (A), {len(a)} questions")
    for k in (1, 3, 5, 10, 20):
        c = compare(a, b, k)
        ctx.counts[f"hit@{k}"] = {"wins": c.wins, "losses": c.losses, "ties": c.ties, "p": c.p_value}
        print(c.line(args.a, args.b))
    return 0


def cmd_audit_verify(args, cfg) -> int:
    rc = 0
    for name in ("runs.jsonl", "queries.jsonl"):
        path = _data_dir(cfg) / "audit" / name
        res = verify_chain(path)
        if res.ok:
            print(f"{name}: OK, {res.records} records, hash chain intact")
        else:
            print(f"{name}: BROKEN at line {res.bad_line}: {res.reason} "
                  f"({res.records} records verified before it)")
            rc = 1
    return rc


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
    "index": cmd_index,
    "search": cmd_search,
    "eval-retrieval": cmd_eval_retrieval,
    "eval-compare": cmd_eval_compare,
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
    ix = add("index", "build BM25 indexes for chunk sets")
    ix.add_argument("--source", default="financebench")
    ix.add_argument("--tag", help="one chunk tag (default: index.tags in config)")
    se = add("search", "search an index (logged to the query audit log)")
    se.add_argument("query")
    se.add_argument("--source", default="financebench")
    se.add_argument("--index", default="page", help="chunk tag of the index")
    se.add_argument("--k", type=int, default=5)
    se.add_argument("--doc", action="append", help="restrict to doc_id (repeatable)")
    se.add_argument("--company", action="append")
    se.add_argument("--doc-type", action="append")
    se.add_argument("--max-period", type=int, help="only documents for fiscal year <= this")
    se.add_argument("--snippet", type=int, default=110)
    se.add_argument("--auto", action="store_true", help="add company/year filters from the query text")
    se.add_argument("--strip", action="store_true", help="with --auto: drop the company name from the scored query")
    se.add_argument("--entities", default="config/entities.toml")
    ev = add("eval-retrieval", "score retrieval against the golden set")
    ev.add_argument("--source", default="financebench")
    ev.add_argument("--index", help="one chunk tag (default: index.tags in config)")
    ev.add_argument("--scope", choices=[*ALL_SCOPES, "both", "all"], default="all")
    ev.add_argument("--entities", default="config/entities.toml")
    cp = add("eval-compare", "paired win/loss + sign test between two scopes of an eval run")
    cp.add_argument("a", help="baseline scope, e.g. auto")
    cp.add_argument("b", help="candidate scope, e.g. auto-soft")
    cp.add_argument("--index", default="page")
    cp.add_argument("--run", help="eval run id (default: latest)")
    add("audit-verify", "verify the audit log hash chains")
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
