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
    findoc eval-compare bm25:auto-soft hybrid:auto-soft [--index page] [--run RUN_ID]
    findoc embed [--tag page] [--device cuda] [--batch 16]      (GPU machine)
    findoc ask "question" [--retriever dense] [--k 5]
    findoc eval-answers [--limit N] [--judge]
    findoc report [--out DIR]
    findoc eval-compare-answers RUN_A RUN_B
    findoc judge-sample [--run RUN] [--n 15]   then   findoc judge-agreement FILE.csv
    findoc rejudge RUN_ID [--limit N]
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
from .answer import answer_question, audit_answer
from .dense import DenseRetriever, HybridRetriever, ModelSpec, build_dense_index
from .eval.answers import (
    JUDGE_PROMPT_VERSION, JUDGE_SYSTEM, AnswerResult, judge_prompt, parse_judge, score_answer, summarize_answers,
)
from .llm import LLMError, LLMSpec, make_llm
from .query import QueryUnderstanding
from .retrieve import Filter, Retriever, StaleIndexError, audited_search, build_index
from .eval.compare import compare, load_results
from .eval.retrieval import ALL_SCOPES, KS, evaluate, load_golden, needs_new_query_vectors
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
    encoder = None
    if args.retriever in ("dense", "hybrid"):
        from .dense import SentenceTransformerEncoder
        encoder = SentenceTransformerEncoder(model_spec(cfg), device="cpu")
    loaded = load_retrievers(d, args.source, args.index, cfg, [args.retriever], encoder=encoder)
    if args.retriever not in loaded:
        return 1
    r = loaded[args.retriever]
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
    print(f"{args.retriever} index {r.index_id} ({args.index}), {len(hits)} hits, {rec['latency_ms']} ms")
    for h in hits:
        snippet = " ".join(h.text.split())[: args.snippet]
        print(f"{h.rank:3d}  {h.score:8.3f}  {h.citation():32}  {snippet}")
    return 0


def model_spec(cfg: dict) -> ModelSpec:
    return ModelSpec(**cfg.get("dense", {}))


def load_retrievers(d: Path, source: str, tag: str, cfg: dict, wanted: list[str], encoder=None) -> dict:
    """Load the requested retrievers for one chunk set; skip dense/hybrid if not embedded yet."""
    out = {}
    bm25 = Retriever(d, source, tag) if {"bm25", "hybrid"} & set(wanted) else None
    if "bm25" in wanted:
        out["bm25"] = bm25
    if {"dense", "hybrid"} & set(wanted):
        spec = model_spec(cfg)
        dpath = d / "index" / "dense" / source / tag / spec.slug / "index.json"
        if not dpath.exists():
            print(f"  (no dense index for {tag} with {spec.name}; run `findoc embed` on the GPU machine)")
            return out
        try:
            dense = DenseRetriever(d, source, tag, spec, encoder=encoder)
        except StaleIndexError as exc:
            print(f"  (skipping dense/hybrid for {tag}: {exc})")
            return out
        if "dense" in wanted:
            out["dense"] = dense
        if "hybrid" in wanted:
            out["hybrid"] = HybridRetriever(bm25, dense, k_rrf=cfg.get("hybrid", {}).get("k_rrf", 60))
    return out


def cmd_embed(args, cfg, ctx) -> int:
    from .dense import SentenceTransformerEncoder

    d = _data_dir(cfg)
    spec = model_spec(cfg)
    tags = [args.tag] if args.tag else cfg.get("index", {}).get("tags", ["page"])
    golden_path = d / "golden" / "financebench.jsonl"
    golden = [g for g in load_golden(golden_path) if g.get("usable", True)] if golden_path.exists() else None
    encoder = SentenceTransformerEncoder(spec, device=args.device)
    print(f"model {spec.name} on {encoder.device} {encoder.describe().get('gpu', '')}, "
          f"max_seq_length={spec.max_seq_length}, fp16={spec.fp16 and encoder.device == 'cuda'}")
    for tag in tags:
        chunk_file = d / "processed" / "chunks" / args.source / f"{tag}.jsonl"
        ctx.input(tag, chunk_file)
        info = build_dense_index(d, args.source, tag, encoder, spec, golden=golden,
                                 batch_size=args.batch, run_id=ctx.run_id)
        out = d / "index" / "dense" / args.source / tag / spec.slug
        ctx.output(f"{tag}/index.json", out / "index.json")
        ctx.counts[tag] = {k: info[k] for k in ("index_id", "n_chunks", "tokens", "encode_seconds",
                                                 "chunks_per_second", "probe_fingerprint")}
        t = info["tokens"]
        print(f"{tag:15} {info['index_id']}  chunks={info['n_chunks']} dim={info['dim']} "
              f"tokens median={t['median']} p95={t['p95']} max={t['max']} truncated={t['truncated']}  "
              f"{info['encode_seconds']}s ({info['chunks_per_second']}/s)  probe={info['probe_fingerprint']}")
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
    wanted = ["bm25", "dense", "hybrid"] if args.retriever == "all" else [args.retriever]
    out_dir = d / "eval" / "retrieval" / ctx.run_id
    summary = {}
    understanding_lines = []
    header = (f"{'retriever':9} {'index':15} {'scope':17} " + " ".join(f"hit@{k:<3}" for k in KS)
              + "  rec@5   MRR")
    print(header)
    for tag in tags:
        for name, r in load_retrievers(d, args.source, tag, cfg, wanted).items():
            qu = QueryUnderstanding(r.companies(), aliases)
            for scope in scopes:
                if needs_new_query_vectors(r, scope):
                    print(f"{name:9} {tag:15} {scope:17} skipped: rewritten queries need the model "
                          f"(precomputed vectors cover the original questions only)")
                    continue
                results, s = evaluate(r, golden, scope, qu)
                s["index_id"] = r.index_id
                summary[f"{name}/{tag}/{scope}"] = s
                path = out_dir / f"{name}-{tag}-{scope}.jsonl"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("".join(json.dumps(x.to_dict()) + "\n" for x in results))
                ctx.output(f"{name}-{tag}-{scope}", path)
                print(f"{name:9} {tag:15} {scope:17} " + " ".join(f"{s[f'hit@{k}']:<7.3f}" for k in KS)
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
    seen_filtered = set()
    for tag, scope, u in understanding_lines:  # same filter for every retriever on a chunk set
        if (tag, scope) in seen_filtered:
            continue
        seen_filtered.add((tag, scope))
        print(f"  {tag:15} {scope:17} answer filtered out: {u['answer_filtered_out']}/{u['questions']}")
    spath = out_dir / "summary.json"
    spath.write_text(json.dumps(summary, indent=1))
    ctx.output("summary", spath)
    ctx.counts["summary"] = summary
    print(f"per-question results: {out_dir}")
    return 0


def cmd_eval_compare(args, cfg, ctx) -> int:
    base = _data_dir(cfg) / "eval" / "retrieval"
    run = args.run or sorted(p.name for p in base.iterdir() if p.is_dir())[-1]
    def path(spec: str) -> Path:
        retr, _, scope = spec.rpartition(":")
        p = base / run / f"{retr or 'bm25'}-{args.index}-{scope}.jsonl"
        legacy = base / run / f"{args.index}-{scope}.jsonl"  # runs before experiment 2
        return p if p.exists() or not legacy.exists() else legacy

    pa, pb = path(args.a), path(args.b)
    ctx.input("a", pa)
    ctx.input("b", pb)
    a, b = load_results(pa), load_results(pb)
    print(f"eval run {run}, index {args.index}: {args.b} (B) vs {args.a} (A), {len(a)} questions")
    for k in (1, 3, 5, 10, 20):
        c = compare(a, b, k)
        ctx.counts[f"hit@{k}"] = {"wins": c.wins, "losses": c.losses, "ties": c.ties, "p": c.p_value}
        print(c.line(args.a, args.b))
    return 0


def _answer_setup(args, cfg, need_encoder: bool):
    d = _data_dir(cfg)
    encoder = None
    if need_encoder and args.retriever in ("dense", "hybrid"):
        from .dense import SentenceTransformerEncoder
        encoder = SentenceTransformerEncoder(model_spec(cfg), device="cpu")
    loaded = load_retrievers(d, args.source, args.index, cfg, [args.retriever], encoder=encoder)
    if args.retriever not in loaded:
        raise SystemExit(f"{args.retriever} retriever for {args.index} is not available (see message above)")
    r = loaded[args.retriever]
    qu = QueryUnderstanding(r.companies(), load_aliases(args.entities)[0])
    llm = make_llm(LLMSpec(**cfg.get("llm", {})))
    return d, r, qu, llm


def cmd_ask(args, cfg, ctx) -> int:
    import getpass

    d, r, qu, llm = _answer_setup(args, cfg, need_encoder=True)
    ans, resp = answer_question(args.question, r, llm, k=args.k, qu=qu)
    rec = audit_answer(d, ans, resp, getpass.getuser(), ctx.run_id)
    ctx.counts.update(answer_audit_seq=rec["seq"], insufficient=ans.insufficient,
                      citations=len(ans.citations), tokens=[resp.input_tokens, resp.output_tokens])
    print(f"{llm.provider}:{resp.model}  retriever={r.index_id}  filters={ans.filters}")
    print(f"\n{ans.answer}\n")
    if ans.insufficient:
        print("(model reports the sources are insufficient)")
    for c in ans.citations:
        where = f"{c.doc_id}, page {c.page_index + 1}" if c.valid else "INVALID: not a provided source"
        print(f"  [{c.label}] {where}")
    print(f"\nsources shown: " + ", ".join(f"S{s['rank']}={s['doc_id']} p{s['page_index'] + 1}" for s in ans.sources))
    print(f"tokens in/out {resp.input_tokens}/{resp.output_tokens}, {ans.latency_ms:.0f} ms, "
          f"answer audit seq {rec['seq']}")
    return 0


def cmd_eval_answers(args, cfg, ctx) -> int:
    import getpass

    d, r, qu, llm = _answer_setup(args, cfg, need_encoder=False)
    judge = make_llm(LLMSpec(**(cfg.get("llm", {}) | cfg.get("judge", {})))) if args.judge else None
    golden_path = d / "golden" / "financebench.jsonl"
    ctx.input("golden", golden_path)
    items = [g for g in load_golden(golden_path) if g.get("usable", True)]
    if args.limit:
        items = items[: args.limit]
    out_dir = d / "eval" / "answers" / ctx.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    results, failures, user = [], [], getpass.getuser()
    print(f"answering {len(items)} questions with {llm.provider}:{llm.model} over {r.index_id}"
          + (f", judge {judge.model}" if judge else ""))
    for i, item in enumerate(items, 1):
        try:
            ans, resp = answer_question(item["question"], r, llm, k=args.k, qu=qu)
            audit_answer(d, ans, resp, user, f"{ctx.run_id}:{item['id']}")
            res = score_answer(item, ans, (resp.input_tokens, resp.output_tokens))
            if judge:
                jr = judge.complete(JUDGE_SYSTEM, judge_prompt(item["question"], item["answer"], ans.answer))
                res.judge, res.judge_reason = parse_judge(jr.text)
                res.judge_raw = jr.text
                res.judge_input_tokens, res.judge_output_tokens = jr.input_tokens, jr.output_tokens
                res.judge_stop_reason, res.judge_content_types = jr.stop_reason, jr.content_types
            results.append(res)
        except LLMError as exc:
            failures.append((item["id"], str(exc)))
            print(f"  {item['id']}: FAILED {exc}")
            if len(failures) >= 5 and not results:
                print("  stopping: the first 5 calls all failed")
                break
        if i % 10 == 0:
            print(f"  {i}/{len(items)}")
    path = out_dir / "answers.jsonl"
    path.write_text("".join(json.dumps(x.to_dict()) + "\n" for x in results))
    s = summarize_answers(results) | {
        "retriever": args.retriever, "index": args.index, "index_id": r.index_id, "k": args.k,
        "llm": llm.describe(),
        "judge_model": (judge.describe() | {"prompt_version": JUDGE_PROMPT_VERSION}) if judge else None,
        "failures": failures,
    }
    (out_dir / "summary.json").write_text(json.dumps(s, indent=1))
    ctx.output("answers", path)
    ctx.output("summary", out_dir / "summary.json")
    ctx.counts["summary"] = s
    n = s.get("questions", 0)
    if n:
        print(f"\nanswered {s['answered']}/{n}, insufficient {s['insufficient']} "
              f"(when evidence retrieved: {s['insufficient_when_evidence_retrieved']}/{s['retrieved_evidence']}, "
              f"when missing: {s['insufficient_when_evidence_missing']}/{n - s['retrieved_evidence']})")
        print(f"cited an evidence page: {s['cited_evidence']}/{n} "
              f"(rate when evidence retrieved: {s['cited_evidence_rate_when_retrieved']})")
        print(f"numeric match: {s['numeric_match']}/{s['numeric_scorable']} scorable "
              f"({s['numeric_match_rate']})")
        print(f"invalid citations: {s['invalid_citation_answers']}, uncited answers: {s['uncited_answers']}, "
              f"JSON parse fallbacks: {s['parse_fallbacks']}, truncated at max_tokens: {s['truncated']}")
        if "judge" in s:
            sel = s["selective"]
            print(f"judge ({s['judge_model']['model']}): {s['judge']}")
            print(f"selective answering: coverage {sel['coverage']}, correct when answered "
                  f"{sel['answered_correct_rate']}, incorrect when answered {sel['answered_incorrect_rate']}, "
                  f"correct when answered with evidence {sel['answered_with_evidence_correct_rate']}")
            print(f"judge tokens in/out: {s['judge_input_tokens']}/{s['judge_output_tokens']}")
        print(f"tokens in/out: {s['input_tokens']}/{s['output_tokens']}, median latency {s['median_latency_ms']} ms")
    print(f"per-question results: {out_dir}")
    return 1 if failures else 0


def cmd_report(args, cfg, ctx) -> int:
    from .audit import _git_info
    from .report import build_report

    d = _data_dir(cfg)
    code = _git_info(REPO_DIR)
    commit = (code.get("commit") or "no-git")[:8] + ("+dirty" if code.get("dirty") else "")
    stamp = f"fin-doc-ai · report {ctx.run_id} · commit {commit}"
    out = Path(args.out) if args.out else d / "report" / ctx.run_id
    rep = build_report(d, out, stamp)
    for name, info in rep["charts"].items():
        ctx.output(name, out / name)
        print(f"  {name:20} from {', '.join(info['source_runs']) or '(diagram)'}")
    ctx.counts["charts"] = {k: v["source_runs"] for k, v in rep["charts"].items()}
    print(f"charts written to {out}")
    return 0


def _answer_run(d: Path, run: str | None) -> Path:
    base = d / "eval" / "answers"
    run = run or sorted(p.name for p in base.iterdir() if p.is_dir())[-1]
    return base / run


ANSWER_METRICS = {
    "judge": lambda r: r.get("judge") == "correct",
    "numeric": lambda r: r.get("numeric") == "match",
    "cited": lambda r: bool(r.get("cited_evidence")),
    "answered": lambda r: not r.get("insufficient"),
}


def cmd_eval_compare_answers(args, cfg, ctx) -> int:
    from .eval.compare import compare_flag

    d = _data_dir(cfg)
    pa, pb = _answer_run(d, args.a) / "answers.jsonl", _answer_run(d, args.b) / "answers.jsonl"
    ctx.input("a", pa)
    ctx.input("b", pb)
    a, b = load_results(pa), load_results(pb)
    ids = {r["id"] for r in a} & {r["id"] for r in b}
    a, b = [r for r in a if r["id"] in ids], [r for r in b if r["id"] in ids]
    print(f"{pb.parent.name} (B) vs {pa.parent.name} (A), {len(ids)} shared questions")
    for name, good in ANSWER_METRICS.items():
        c = compare_flag(a, b, good)
        ctx.counts[name] = {"wins": c.wins, "losses": c.losses, "ties": c.ties, "p": c.p_value}
        verdict = "significant" if c.p_value < 0.05 else "not significant"
        print(f"{name:9} wins {c.wins:3d}  losses {c.losses:3d}  ties {c.ties:3d}  "
              f"sign-test p={c.p_value:.3f} ({verdict})")
    return 0


def cmd_judge_sample(args, cfg, ctx) -> int:
    import csv

    from .eval.answers import SAMPLE_FIELDS, judge_sample

    d = _data_dir(cfg)
    run_dir = _answer_run(d, args.run)
    src = run_dir / "answers.jsonl"
    out = run_dir / f"judge_sample_seed{args.seed}.csv"
    if out.exists() and not args.force:
        print(f"{out} already exists (it may hold your labels); move it aside or pass --force to overwrite")
        return 1
    ctx.input("answers", src)
    golden_path = d / "golden" / "financebench.jsonl"
    ctx.input("golden", golden_path)
    questions = {g["id"]: g["question"] for g in load_golden(golden_path)}
    rows = judge_sample(load_results(src), args.n, args.seed)
    for r in rows:  # answer results don't store the question text; take it from the golden set
        r["question"] = r.get("question") or questions.get(r["id"], "")
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SAMPLE_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in SAMPLE_FIELDS} | {"human_verdict": "", "human_notes": ""})
    ctx.output("sample", out)
    print(f"{len(rows)} items -> {out}")
    print("Fill in human_verdict (correct / partially_correct / incorrect) without looking at the judge "
          "columns first, then run: findoc judge-agreement " + str(out))
    return 0


def cmd_judge_agreement(args, cfg, ctx) -> int:
    import csv

    from .eval.answers import VERDICTS, cohen_kappa

    p = Path(args.csv)
    ctx.input("labels", p)
    # utf-8-sig: Excel's "CSV UTF-8" adds a byte-order mark that would otherwise corrupt the first header
    with p.open(encoding="utf-8-sig", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if (r.get("human_verdict") or "").strip()]
    bad = [r["id"] for r in rows if r["human_verdict"].strip() not in VERDICTS]
    if bad:
        print(f"unrecognized human_verdict for {bad}; use one of {VERDICTS}")
        return 1
    h = [r["human_verdict"].strip() for r in rows]
    j = [r["judge"].strip() for r in rows]
    agree = sum(x == y for x, y in zip(h, j))
    k = cohen_kappa(h, j)
    ctx.counts.update(labeled=len(rows), agree=agree, kappa=k)
    print(f"labeled {len(rows)}: judge agrees with you on {agree} ({agree / len(rows):.0%}), Cohen's kappa {k}")
    for r in rows:
        if r["human_verdict"].strip() != r["judge"].strip():
            print(f"  {r['id']}: you={r['human_verdict'].strip()} judge={r['judge']}  {(r.get('human_notes') or '')[:80]}")
    return 0


def cmd_rejudge(args, cfg, ctx) -> int:
    """Grade the stored answers of an earlier run with the current [judge] model.

    Answers are not regenerated, so the only thing that changes is the grader;
    comparing old and new verdicts measures how much the verdicts depend on the judge.
    """
    from dataclasses import fields

    from .eval.answers import cohen_kappa
    from .eval.compare import compare_flag

    d = _data_dir(cfg)
    src_dir = d / "eval" / "answers" / args.run
    src = src_dir / "answers.jsonl"
    ctx.input("answers", src)
    golden = {g["id"]: g for g in load_golden(d / "golden" / "financebench.jsonl")}
    rows = load_results(src)
    if args.limit:
        rows = rows[: args.limit]
    judge = make_llm(LLMSpec(**(cfg.get("llm", {}) | cfg.get("judge", {}))))
    src_summary = json.loads((src_dir / "summary.json").read_text()) if (src_dir / "summary.json").exists() else {}
    print(f"re-grading {len(rows)} stored answers from {args.run} with {judge.provider}:{judge.model}")
    known = {f.name for f in fields(AnswerResult)}
    results, failures, prev = [], [], {}
    for i, row in enumerate(rows, 1):
        res = AnswerResult(**{k: v for k, v in row.items() if k in known})
        prev[res.id] = row.get("judge")
        try:
            jr = judge.complete(JUDGE_SYSTEM, judge_prompt(golden[res.id]["question"], res.gold, res.answer))
            res.judge, res.judge_reason = parse_judge(jr.text)
            res.judge_raw, res.judge_input_tokens, res.judge_output_tokens = jr.text, jr.input_tokens, jr.output_tokens
            res.judge_stop_reason, res.judge_content_types = jr.stop_reason, jr.content_types
            results.append(res)
        except LLMError as exc:
            failures.append((res.id, str(exc)))
            print(f"  {res.id}: FAILED {exc}")
            if len(failures) >= 5 and not results:
                print("  stopping: the first 5 calls all failed")
                break
        if i % 25 == 0:
            print(f"  {i}/{len(rows)}")
    out_dir = d / "eval" / "answers" / ctx.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_rows = [r.to_dict() | {"previous_judge": prev[r.id]} for r in results]
    (out_dir / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out_rows))
    s = summarize_answers(results) | {
        "rejudge_of": args.run,
        "retriever": src_summary.get("retriever"), "index": src_summary.get("index"),
        "index_id": src_summary.get("index_id"), "k": src_summary.get("k"), "llm": src_summary.get("llm"),
        "judge_model": judge.describe() | {"prompt_version": JUDGE_PROMPT_VERSION},
        # runs before the summary-key fix stored the judge model under "judge"
        "previous_judge_model": src_summary.get("judge_model") or (
            src_summary.get("judge") if isinstance(src_summary.get("judge"), dict)
            and "model" in src_summary.get("judge", {}) else None),
        "failures": failures,
    }
    paired = [r for r in out_rows if r["previous_judge"]]
    if paired:
        old, new = [r["previous_judge"] for r in paired], [r["judge"] for r in paired]
        c = compare_flag([{"id": r["id"], "ok": r["previous_judge"] == "correct"} for r in paired],
                         [{"id": r["id"], "ok": r["judge"] == "correct"} for r in paired], lambda x: x["ok"])
        s["judge_vs_previous"] = {
            "compared": len(paired), "same_verdict": sum(a == b for a, b in zip(old, new)),
            "kappa": cohen_kappa(old, new),
            "now_correct_was_not": c.wins, "was_correct_now_not": c.losses, "sign_test_p": c.p_value,
        }
    (out_dir / "summary.json").write_text(json.dumps(s, indent=1))
    ctx.output("answers", out_dir / "answers.jsonl")
    ctx.output("summary", out_dir / "summary.json")
    ctx.counts["summary"] = s
    if results:
        sel = s["selective"]
        print(f"\njudge ({judge.model}): {s['judge']}")
        print(f"selective answering: coverage {sel['coverage']}, correct when answered "
              f"{sel['answered_correct_rate']}, incorrect when answered {sel['answered_incorrect_rate']}, "
              f"correct when answered with evidence {sel['answered_with_evidence_correct_rate']}")
    if "judge_vs_previous" in s:
        v = s["judge_vs_previous"]
        print(f"vs previous judge ({(s['previous_judge_model'] or {}).get('model', '?')}): same verdict "
              f"{v['same_verdict']}/{v['compared']}, kappa {v['kappa']}; now 'correct' but not before: "
              f"{v['now_correct_was_not']}, before but not now: {v['was_correct_now_not']} "
              f"(sign-test p={v['sign_test_p']:.3f})")
    print(f"judge tokens in/out: {s.get('judge_input_tokens')}/{s.get('judge_output_tokens')}; "
          f"unparsed {s.get('judge_unparsed', 0)}, hit max_tokens {s.get('judge_hit_max_tokens', 0)}")
    print(f"results: {out_dir}")
    return 1 if failures else 0


def cmd_audit_verify(args, cfg) -> int:
    rc = 0
    for name in ("runs.jsonl", "queries.jsonl", "answers.jsonl"):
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
    "embed": cmd_embed,
    "ask": cmd_ask,
    "eval-answers": cmd_eval_answers,
    "report": cmd_report,
    "eval-compare-answers": cmd_eval_compare_answers,
    "judge-sample": cmd_judge_sample,
    "judge-agreement": cmd_judge_agreement,
    "rejudge": cmd_rejudge,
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
    se.add_argument("--retriever", choices=["bm25", "dense", "hybrid"], default="bm25")
    se.add_argument("--k", type=int, default=5)
    se.add_argument("--doc", action="append", help="restrict to doc_id (repeatable)")
    se.add_argument("--company", action="append")
    se.add_argument("--doc-type", action="append")
    se.add_argument("--max-period", type=int, help="only documents for fiscal year <= this")
    se.add_argument("--snippet", type=int, default=110)
    se.add_argument("--auto", action="store_true", help="add company/year filters from the query text")
    se.add_argument("--strip", action="store_true", help="with --auto: drop the company name from the scored query")
    se.add_argument("--entities", default="config/entities.toml")
    em = add("embed", "encode chunks + golden questions with the dense model (run on the GPU machine)")
    em.add_argument("--source", default="financebench")
    em.add_argument("--tag", help="one chunk tag (default: index.tags in config)")
    em.add_argument("--device", help="cuda or cpu (default: cuda if available)")
    em.add_argument("--batch", type=int, default=8, help="lower to 4 if the GPU runs out of memory")
    ev = add("eval-retrieval", "score retrieval against the golden set")
    ev.add_argument("--source", default="financebench")
    ev.add_argument("--index", help="one chunk tag (default: index.tags in config)")
    ev.add_argument("--scope", choices=[*ALL_SCOPES, "both", "all"], default="all")
    ev.add_argument("--entities", default="config/entities.toml")
    ev.add_argument("--retriever", choices=["bm25", "dense", "hybrid", "all"], default="all")
    cp = add("eval-compare", "paired win/loss + sign test between two scopes of an eval run")
    cp.add_argument("a", help="baseline [retriever:]scope, e.g. auto-soft or bm25:auto-soft")
    cp.add_argument("b", help="candidate [retriever:]scope, e.g. hybrid:auto-soft")
    cp.add_argument("--index", default="page")
    cp.add_argument("--run", help="eval run id (default: latest)")
    for name, help_ in (("ask", "answer one question with citations (logged to answers audit)"),
                        ("eval-answers", "answer the golden questions and score them")):
        sp = add(name, help_)
        if name == "ask":
            sp.add_argument("question")
        sp.add_argument("--source", default="financebench")
        sp.add_argument("--index", default="page")
        sp.add_argument("--retriever", choices=["bm25", "dense", "hybrid"], default="dense")
        sp.add_argument("--k", type=int, default=5, help="sources shown to the model")
        sp.add_argument("--entities", default="config/entities.toml")
        if name == "eval-answers":
            sp.add_argument("--limit", type=int, default=0, help="only the first N questions (trial runs)")
            sp.add_argument("--judge", action="store_true", help="also grade with an LLM judge ([judge] config)")
    add("report", "website charts (SVG) from the latest eval runs").add_argument(
        "--out", help="output folder (default data/report/<run_id>)")
    ca = add("eval-compare-answers", "paired wins/losses + sign test between two answer eval runs")
    ca.add_argument("a", help="baseline answer run id")
    ca.add_argument("b", help="candidate answer run id")
    js = add("judge-sample", "export a stratified sample of judged answers for human review (CSV)")
    js.add_argument("--run", help="answer eval run id (default: latest)")
    js.add_argument("--n", type=int, default=15)
    js.add_argument("--seed", type=int, default=0)
    js.add_argument("--force", action="store_true", help="overwrite an existing sample CSV")
    jg = add("judge-agreement", "agreement between your labels and the judge (accuracy + Cohen's kappa)")
    jg.add_argument("csv")
    rj = add("rejudge", "re-grade a run's stored answers with the current [judge] model (no re-answering)")
    rj.add_argument("run", help="answer eval run id to re-grade")
    rj.add_argument("--limit", type=int, default=0, help="only the first N answers (trial runs)")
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
