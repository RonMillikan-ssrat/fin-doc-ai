"""Website charts generated from audited eval runs.

Every number on a chart is read from data/eval/retrieval/<run_id>/ files; none
are typed in. For each (retriever, chunk set, scope) the latest eval run that
contains it is used, and each chart's footer names the run(s) and the git
commit. report.json lists every chart with its source runs and sha256, and the
report command itself is an audited run.

Charts (static SVG for a static site; axis and direct labels carry the values):
  progression.svg    hit@5 as each change was added (the headline)
  win_loss.svg       per-question wins/losses for each change, with sign-test p
  hit_at_k.svg       hit@k curves for BM25 / dense / hybrid
  chunk_tradeoff.svg chunk coverage upper bound vs dense hit@5, per chunk set
  answers.svg        selective answering: judged outcomes split by whether the
                     evidence page was retrieved (latest answer run with a judge)
  pipeline.svg       platform diagram with the audit chain (drawn, no data)

Colors: reference palette (dataviz skill) categorical slots 1-3 for the three
retrievers (validated as a set), diverging blue/red for wins/losses, text in
text inks, recessive grid.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from .eval.compare import compare, load_results

SURFACE, TEXT, TEXT2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
SERIES = {"bm25": "#257de0", "dense": "#f47230", "hybrid": "#00b894"}  # slots 1-3
WIN, LOSS, NEUTRAL = "#257de0", "#ec4647", "#bdbdbd"                   # diverging poles
LABEL = {"bm25": "BM25", "dense": "Dense (bge-m3)", "hybrid": "Hybrid (RRF)"}

# Headline sequence: (label, retriever, chunk set, scope)
PROGRESSION = [
    ("BM25,\nno filters", "bm25", "page", "corpus"),
    ("+ company\nfilter", "bm25", "page", "auto-company"),
    ("+ fiscal-year\nfilter", "bm25", "page", "auto"),
    ("+ softer\nyear rule", "bm25", "page", "auto-soft"),
    ("Dense,\nno filters", "dense", "page", "corpus"),
    ("Dense +\nfilters", "dense", "page", "auto-soft"),
]
REFERENCE = ("BM25 searching only the correct document", "bm25", "page", "doc")

# (label, A, B): B is the candidate, A the baseline
COMPARISONS = [
    ("Filters vs none (BM25)", ("bm25", "page", "corpus"), ("bm25", "page", "auto-soft")),
    ("Softer year rule (BM25)", ("bm25", "page", "auto"), ("bm25", "page", "auto-soft")),
    ("Strip filter words (BM25), rejected", ("bm25", "page", "auto-soft"), ("bm25", "page", "auto-strip-soft")),
    ("Dense vs BM25", ("bm25", "page", "auto-soft"), ("dense", "page", "auto-soft")),
    ("Hybrid vs dense", ("dense", "page", "auto-soft"), ("hybrid", "page", "auto-soft")),
]
TAGS = ["page", "window-300-50", "window-150-30"]
KS = (1, 3, 5, 10, 20)


@dataclass
class EvalStore:
    """Latest summary and per-question file for each (retriever, tag, scope)."""
    summaries: dict = field(default_factory=dict)  # key -> (summary dict, run_id)
    files: dict = field(default_factory=dict)      # key -> Path

    @classmethod
    def load(cls, data_dir: Path) -> "EvalStore":
        st = cls()
        base = data_dir / "eval" / "retrieval"
        for run in sorted(p for p in base.glob("*") if p.is_dir()):  # run ids sort by time
            sp = run / "summary.json"
            if not sp.exists():
                continue
            for k, s in json.loads(sp.read_text()).items():
                parts = k.split("/")
                key = tuple(parts) if len(parts) == 3 else ("bm25", *parts)  # pre-experiment-2 runs
                st.summaries[key] = (s, run.name)
                f = run / f"{key[0]}-{key[1]}-{key[2]}.jsonl"
                legacy = run / f"{key[1]}-{key[2]}.jsonl"
                st.files[key] = f if f.exists() else legacy
        return st

    def get(self, key):
        return self.summaries.get(tuple(key))


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "svg.fonttype": "none", "svg.hashsalt": "findoc",
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 10,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE, "text.color": TEXT,
    })
    return plt


def _title(fig, text: str) -> None:
    fig.suptitle(text, x=0.01, ha="left", fontsize=11, color=TEXT)


def _p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else (f"p = {p:.3f}" if p < 0.01 else f"p = {p:.2f}")


def _save(fig, path: Path, footer: str) -> None:
    fig.text(0.01, 0.01, footer, fontsize=7, color=TEXT2, ha="left", va="bottom")
    fig.savefig(path, format="svg", metadata={"Date": None, "Creator": "findoc report"})
    import matplotlib.pyplot as plt

    plt.close(fig)


def chart_progression(st: EvalStore, path: Path, stamp: str) -> list[str] | None:
    rows = [(lab, st.get(k)) for lab, *k in PROGRESSION]
    rows = [(lab, v) for lab, v in rows if v]
    if len(rows) < 2:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xs = range(len(rows))
    vals = [v[0]["hit@5"] for _, v in rows]
    colors = [SERIES["dense"] if "Dense" in lab else SERIES["bm25"] for lab, _ in rows]
    ax.bar(xs, vals, width=0.6, color=colors, edgecolor=SURFACE, linewidth=2)
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=9, color=TEXT)
    ref = st.get(REFERENCE[1:])
    if ref:
        y = ref[0]["hit@5"]
        ax.axhline(y, color=TEXT2, linestyle=(0, (4, 3)), linewidth=1.2)
        ax.text(-0.42, y + 0.012, f"{REFERENCE[0]}: {y:.3f}", ha="left", fontsize=8, color=TEXT2)
    ax.set_xticks(list(xs), [lab for lab, _ in rows], fontsize=8.5)
    ax.set_ylim(0, max(vals + [ref[0]["hit@5"] if ref else 0]) * 1.2)
    ax.set_ylabel("Evidence page in top 5 (hit@5)")
    ax.grid(axis="x", visible=False)
    n = rows[0][1][0].get("questions", "")
    _title(fig, f"hit@5 as each change is added ({n} FinanceBench questions, page chunks)")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    runs = sorted({v[1] for _, v in rows} | ({ref[1]} if ref else set()))
    _save(fig, path, f"{stamp} · eval runs {', '.join(runs)}")
    return runs


def chart_win_loss(st: EvalStore, path: Path, stamp: str, k: int = 5) -> list[str] | None:
    rows, runs = [], set()
    for label, a, b in COMPARISONS:
        fa, fb = st.files.get(tuple(a)), st.files.get(tuple(b))
        if not (fa and fb and fa.exists() and fb.exists()):
            continue
        c = compare(load_results(fa), load_results(fb), k)
        rows.append((label, c))
        runs |= {fa.parent.name, fb.parent.name}
    if not rows:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 0.7 * len(rows) + 1.4))
    ys = list(range(len(rows)))[::-1]
    lim = max(max(c.wins, c.losses) for _, c in rows) * 1.9 + 1   # leaves a column for p-values
    for y, (label, c) in zip(ys, rows):
        ax.barh(y, c.wins, height=0.5, color=WIN, edgecolor=SURFACE, linewidth=2)
        ax.barh(y, -c.losses, height=0.5, color=LOSS, edgecolor=SURFACE, linewidth=2)
        w_lab = f"{c.wins} win" + ("" if c.wins == 1 else "s")
        l_lab = f"{c.losses} loss" + ("" if c.losses == 1 else "es")
        ax.text(c.wins + lim * 0.02, y, w_lab, va="center", fontsize=8.5, color=TEXT)
        ax.text(-c.losses - lim * 0.02, y, l_lab, va="center", ha="right", fontsize=8.5, color=TEXT)
        ax.text(lim, y, _p(c.p_value), va="center", ha="right", fontsize=8.5, color=TEXT2)
    ax.axvline(0, color=TEXT2, linewidth=1)
    ax.set_yticks(ys, [lab for lab, _ in rows], fontsize=9)
    ax.set_xlim(-lim, lim)
    ax.set_xticks([])
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    _title(fig, f"Per-question wins and losses at hit@{k} (candidate vs baseline; exact sign test)")
    fig.tight_layout(rect=(0, 0.06, 1, 0.92))
    _save(fig, path, f"{stamp} · eval runs {', '.join(sorted(runs))}")
    return sorted(runs)


def chart_hit_at_k(st: EvalStore, path: Path, stamp: str, tag="page", scope="auto-soft") -> list[str] | None:
    lines = [(r, st.get((r, tag, scope))) for r in ("bm25", "dense", "hybrid")]
    lines = [(r, v) for r, v in lines if v]
    if not lines:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ends = []
    for r, (s, _) in lines:
        ys = [s[f"hit@{k}"] for k in KS]
        ax.plot(KS, ys, color=SERIES[r], linewidth=2, marker="o", markersize=5,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=LABEL[r])
        ends.append([ys[-1], ys[-1], r])
    ends.sort(key=lambda e: e[0])
    min_gap = 0.05                       # in axis units (0-1): about one label height
    for i in range(1, len(ends)):        # push labels up until they no longer overlap
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + min_gap)
    for value, y, r in ends:
        ax.text(KS[-1] + 0.6, y, f"{LABEL[r]} {value:.2f}", va="center", fontsize=8.5, color=TEXT)
    ax.set_xticks(KS, [str(k) for k in KS])
    ax.set_xlim(0.5, KS[-1] + 6)
    ax.set_ylim(0, 1)
    ax.set_xlabel("k (chunks returned)")
    ax.set_ylabel("Evidence page in top k (hit@k)")
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    _title(fig, "hit@k by retriever (page chunks, company + fiscal-year filters)")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    runs = sorted({v[1] for _, v in lines})
    _save(fig, path, f"{stamp} · page chunks, company + fiscal-year filters · eval runs {', '.join(runs)}")
    return runs


def chart_chunk_tradeoff(st: EvalStore, coverage: dict | None, path: Path, stamp: str) -> list[str] | None:
    dense = [(t, st.get(("dense", t, "auto-soft"))) for t in TAGS]
    if not coverage and not any(v for _, v in dense):
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    w = 0.36
    xs = list(range(len(TAGS)))
    runs = set()
    if coverage:
        cov = [coverage.get(t, {}).get(">=0.95", 0) / max(coverage.get(t, {}).get("passages", 1), 1) for t in TAGS]
        ax.bar([x - w / 2 for x in xs], cov, width=w, color=SERIES["bm25"], edgecolor=SURFACE, linewidth=2,
               label="Evidence fits inside one chunk (upper bound)")
        for x, v in zip(xs, cov):
            ax.text(x - w / 2, v + 0.012, f"{v:.2f}", ha="center", fontsize=8.5, color=TEXT)
        runs.add(coverage.get("_run_id", ""))
    dv = [(v[0]["hit@5"] if v else None) for _, v in dense]
    ax.bar([x + w / 2 for x in xs], [v or 0 for v in dv], width=w, color=SERIES["dense"], edgecolor=SURFACE,
           linewidth=2, label="Dense retrieval hit@5")
    for x, v in zip(xs, dv):
        ax.text(x + w / 2, (v or 0) + 0.012, f"{v:.2f}" if v is not None else "not\nembedded", ha="center",
                fontsize=8.5 if v is not None else 7.5, color=TEXT if v is not None else TEXT2)
    runs |= {v[1] for _, v in dense if v}
    ax.set_xticks(xs, ["Whole page", "300-word windows", "150-word windows"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Share of evidence passages / questions")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    _title(fig, "Chunk size: evidence that fits in one chunk vs dense retrieval hit@5")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    runs.discard("")
    _save(fig, path, f"{stamp} · runs {', '.join(sorted(runs))}")
    return sorted(runs)


# Answer outcomes are states, so they use the status palette, always with text labels
OUTCOMES = [("correct", "Answered: correct", "#0aac23", SURFACE),
            ("partially_correct", "Answered: partial", "#fbb315", TEXT),
            ("incorrect", "Answered: incorrect", "#dc3c3d", SURFACE),
            ("refused", "Declined (sources insufficient)", "#bdbdbd", TEXT)]


def latest_judged_answer_run(data_dir: Path) -> Path | None:
    base = data_dir / "eval" / "answers"
    if not base.exists():
        return None
    for run in sorted((p for p in base.iterdir() if p.is_dir()), reverse=True):
        f = run / "answers.jsonl"
        if f.exists() and any(json.loads(l).get("judge") for l in f.read_text().splitlines() if l.strip()):
            return run
    return None


def chart_answers(data_dir: Path, path: Path, stamp: str) -> list[str] | None:
    run = latest_judged_answer_run(data_dir)
    if run is None:
        return None
    rows = [json.loads(l) for l in (run / "answers.jsonl").read_text().splitlines() if l.strip()]
    summary = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else {}

    def outcome(r):
        return "refused" if r["insufficient"] else (r.get("judge") or "incorrect")

    groups = [("Evidence page retrieved", [r for r in rows if r["retrieved_evidence"]]),
              ("Evidence page not retrieved", [r for r in rows if not r["retrieved_evidence"]]),
              ("All questions", rows)]
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 3.1))
    ys = [2, 1, 0]
    for y, (label, grp) in zip(ys, groups):
        left = 0
        for key, _, color, ink in OUTCOMES:
            cnt = sum(outcome(r) == key for r in grp)
            if not cnt:
                continue
            ax.barh(y, cnt, left=left, height=0.55, color=color, edgecolor=SURFACE, linewidth=2)
            if cnt / max(len(rows), 1) > 0.03:
                ax.text(left + cnt / 2, y, str(cnt), ha="center", va="center", fontsize=8.5, color=ink)
            left += cnt
        ax.text(left + len(rows) * 0.01, y, f"n={len(grp)}", va="center", fontsize=8.5, color=TEXT2)
    ax.set_yticks(ys, [g[0] for g in groups], fontsize=9)
    ax.set_xlim(0, len(rows) * 1.1)
    ax.set_xlabel("Questions")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=l) for _, l, c, _ in OUTCOMES], frameon=False, fontsize=7.5,
              ncol=4, loc="lower left", bbox_to_anchor=(0.0, 1.0), handlelength=1.2, columnspacing=1.0)
    model = (summary.get("llm") or {}).get("model", "?")
    judge = (summary.get("judge_model") or {}).get("model", "?")
    _title(fig, f"Answers with citations: outcomes by retrieval (answerer {model}, judge {judge})")
    fig.tight_layout(rect=(0, 0.05, 1, 0.90))
    _save(fig, path, f"{stamp} · answer run {run.name}")
    return [run.name]


PIPELINE_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 300" font-family="DejaVu Sans, Arial, sans-serif">
<rect width="900" height="300" fill="{surface}"/>
<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{text2}"/></marker></defs>
<text x="20" y="28" font-size="15" fill="{text}">fin-doc-ai platform: every stage leaves a checksum and an audit record</text>
{boxes}
{arrows}
<rect x="20" y="210" width="860" height="44" rx="6" fill="none" stroke="{text2}" stroke-dasharray="5 4"/>
<text x="450" y="230" font-size="12" text-anchor="middle" fill="{text}">Hash-chained audit logs: runs.jsonl · queries.jsonl · answers.jsonl</text>
<text x="450" y="246" font-size="10.5" text-anchor="middle" fill="{text2}">each record: run/request id, config hash, git commit, input and output sha256, prev_hash, record_hash</text>
<text x="20" y="285" font-size="9" fill="{text2}">{stamp}</text>
</svg>"""
STAGES = [("Ingest", "SEC filings, PDFs", "sha256 manifest"),
          ("Parse", "per-page text", "source sha256"),
          ("Chunk", "page / windows", "lineage sidecar"),
          ("Index", "BM25 + bge-m3", "index_id = f(inputs)"),
          ("Retrieve", "filters + dense", "query audit"),
          ("Answer", "LLM + citations", "answer audit"),
          ("Evaluate", "golden set", "sign tests")]


def pipeline_svg(stamp: str) -> str:
    bw, gap, x0, y = 112, 12, 20, 70
    boxes, arrows = [], []
    for i, (name, what, trace) in enumerate(STAGES):
        x = x0 + i * (bw + gap)
        color = SERIES["dense"] if name in ("Answer", "Evaluate") else SERIES["bm25"]
        boxes.append(
            f'<rect x="{x}" y="{y}" width="{bw}" height="96" rx="6" fill="{SURFACE}" stroke="{color}" stroke-width="2"/>'
            f'<text x="{x + bw / 2}" y="{y + 26}" font-size="13" text-anchor="middle" fill="{TEXT}">{name}</text>'
            f'<text x="{x + bw / 2}" y="{y + 48}" font-size="10" text-anchor="middle" fill="{TEXT2}">{what}</text>'
            f'<text x="{x + bw / 2}" y="{y + 76}" font-size="9.5" text-anchor="middle" fill="{TEXT}">{trace}</text>')
        if i:
            arrows.append(f'<line x1="{x - gap}" y1="{y + 48}" x2="{x - 2}" y2="{y + 48}" stroke="{TEXT2}" '
                          f'stroke-width="1.5" marker-end="url(#a)"/>')
        arrows.append(f'<line x1="{x + bw / 2}" y1="{y + 96}" x2="{x + bw / 2}" y2="208" stroke="{GRID}" stroke-width="1.5"/>')
    return PIPELINE_SVG.format(surface=SURFACE, text=TEXT, text2=TEXT2, boxes="\n".join(boxes),
                               arrows="\n".join(arrows), stamp=stamp)


def latest_coverage(data_dir: Path) -> dict | None:
    """Chunk coverage counts from the latest audited chunk-coverage run."""
    from .audit import AuditLog

    recs = [r for r in AuditLog(data_dir / "audit" / "runs.jsonl").records()
            if r.get("command") == "chunk-coverage" and r.get("status") == "ok"]
    if not recs:
        return None
    return recs[-1]["counts"] | {"_run_id": recs[-1]["run_id"]}


def build_report(data_dir: Path, out_dir: Path, stamp: str) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    st = EvalStore.load(data_dir)
    made = {}
    for name, fn in (("progression.svg", lambda p: chart_progression(st, p, stamp)),
                     ("win_loss.svg", lambda p: chart_win_loss(st, p, stamp)),
                     ("hit_at_k.svg", lambda p: chart_hit_at_k(st, p, stamp)),
                     ("chunk_tradeoff.svg", lambda p: chart_chunk_tradeoff(st, latest_coverage(data_dir), p, stamp)),
                     ("answers.svg", lambda p: chart_answers(data_dir, p, stamp))):
        runs = fn(out_dir / name)
        if runs is not None:
            made[name] = {"source_runs": runs}
    (out_dir / "pipeline.svg").write_text(pipeline_svg(stamp))
    made["pipeline.svg"] = {"source_runs": []}
    for name, info in made.items():
        info["sha256"] = hashlib.sha256((out_dir / name).read_bytes()).hexdigest()
    report = {"stamp": stamp, "charts": made}
    (out_dir / "report.json").write_text(json.dumps(report, indent=1))
    return report
