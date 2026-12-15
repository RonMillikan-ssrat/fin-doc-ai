"""Command line entry point.

    findoc ingest-edgar [--config config/ingest.toml] [--dry-run]
    findoc ingest-financebench [--config config/ingest.toml]
    findoc validate-golden [--config config/ingest.toml]
"""
from __future__ import annotations

import argparse
import logging
import sys
import tomllib
from datetime import date
from pathlib import Path

from .edgar.client import EdgarClient
from .edgar.ingest import download_filings, list_filings
from .financebench.ingest import ingest_financebench
from .financebench.validate import validate_local
from .http import HttpClient


def load_config(path: Path) -> dict:
    with path.open("rb") as fh:
        cfg = tomllib.load(fh)
    local = path.with_name("local.toml")
    if local.exists():
        with local.open("rb") as fh:
            for section, values in tomllib.load(fh).items():
                cfg.setdefault(section, {}).update(values)
    return cfg


def cmd_ingest_edgar(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config))
    e, i = cfg["edgar"], cfg["ingest"]
    client = EdgarClient(e["user_agent"], max_requests_per_sec=e.get("max_requests_per_sec", 8))
    filings = list_filings(
        client,
        i["tickers"],
        set(i["forms"]),
        date.fromisoformat(i["start_date"]),
        date.fromisoformat(i["end_date"]),
    )
    by_form: dict[str, int] = {}
    for f in filings:
        by_form[f.form] = by_form.get(f.form, 0) + 1
    print(f"selected {len(filings)} filings: {by_form}")
    if args.dry_run:
        for f in filings[:10]:
            print(f"  {f.filing_date} {f.ticker} {f.form:6} {f.url}")
        if len(filings) > 10:
            print(f"  ... {len(filings) - 10} more")
        return 0
    res = download_filings(client, filings, Path(i["data_dir"]))
    print(f"downloaded={len(res.downloaded)} skipped={len(res.skipped)} failed={len(res.failed)}")
    for acc, err in res.failed:
        print(f"  FAILED {acc}: {err}")
    return 1 if res.failed else 0


def cmd_ingest_financebench(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config))
    fb = cfg["financebench"]
    ua = cfg.get("edgar", {}).get("user_agent") or "findoc"
    client = HttpClient(ua, max_requests_per_sec=fb.get("max_requests_per_sec", 4))
    res = ingest_financebench(client, Path(cfg["ingest"]["data_dir"]), fb["ref"])
    print(f"downloaded={len(res.downloaded)} skipped={len(res.skipped)} failed={len(res.failed)}")
    for key, err in res.failed:
        print(f"  FAILED {key}: {err}")
    if res.golden_path:
        print(f"golden set: {res.questions} questions, {res.usable} usable -> {res.golden_path}")
    return 1 if res.failed else 0


def cmd_validate_golden(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config))
    rep = validate_local(Path(cfg["ingest"]["data_dir"]), cfg["financebench"]["ref"])
    print(f"evidence pages checked={rep.checked} exact={rep.exact} "
          f"shifted={len(rep.shifted)} weak={len(rep.weak)} out_of_range={len(rep.out_of_range)}")
    for label, items in (("SHIFTED", rep.shifted), ("WEAK", rep.weak), ("OUT_OF_RANGE", rep.out_of_range)):
        for it in items:
            print(f"  {label} {it}")
    return 0 if rep.ok else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="findoc")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    ing = sub.add_parser("ingest-edgar", help="download EDGAR filings into data/raw/edgar")
    ing.add_argument("--config", default="config/ingest.toml")
    ing.add_argument("--dry-run", action="store_true", help="list filings without downloading")
    ing.set_defaults(func=cmd_ingest_edgar)
    fb = sub.add_parser("ingest-financebench", help="download FinanceBench + build golden set")
    fb.add_argument("--config", default="config/ingest.toml")
    fb.set_defaults(func=cmd_ingest_financebench)
    vg = sub.add_parser("validate-golden", help="check evidence page indexes against local PDFs")
    vg.add_argument("--config", default="config/ingest.toml")
    vg.set_defaults(func=cmd_validate_golden)
    args = p.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
