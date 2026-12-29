# fin-doc-ai

[![tests](https://github.com/RonMillikan-ssrat/fin-doc-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/RonMillikan-ssrat/fin-doc-ai/actions/workflows/tests.yml)

An enterprise-style document AI platform built on public financial data:
unstructured data processing, document indexing, retrieval, LLM inference and
evaluation, with record keeping and audit trails throughout.

**Headline result (retrieval, 150 FinanceBench questions):** the share of
questions with an evidence page in the top 5 went from 0.127 (BM25, no
filters) to 0.487 (bge-m3 dense retrieval + company/fiscal-year filters), each
change measured on its own and checked question by question with a sign test.

| Layer | Status |
|---|---|
| EDGAR ingestion (incremental, immutable raw storage, sha256 manifest) | done |
| FinanceBench golden set + source PDFs (pinned commit, page-index validation) | done |
| PDF parsing (per page, parallel, incremental) + chunking (page / line-packed windows) | done |
| Audit trail: hash-chained run records, lineage sidecars, run IDs in every manifest | done |
| BM25 index (own implementation), retrieval API with metadata filters, query audit log, retrieval eval | done |
| Experiment 1: query understanding (company / fiscal year -> filters) | done |
| Experiment 1b: softer period rule (kept), strip filter terms (rejected), paired comparison with sign test | done |
| Experiment 2: dense embeddings (bge-m3), dense + hybrid (RRF) retrieval, cross-machine workflow | done |
| Answer generation with citations (hosted API or local OpenAI-compatible server), answer audit log | done |
| Answer evaluation (numeric match, citation checks, optional LLM judge) | done |
| Report charts (SVG) generated from audited eval runs | done |
| CI (GitHub Actions, offline tests) | done |
| Extras: re-ranking, weighted hybrid, EDGAR HTML + XBRL checks, CFPB use case, 8-K exhibits | planned |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest                      # offline unit tests
```

Create `config/local.toml` (git-ignored) with your SEC User-Agent:

```toml
[edgar]
user_agent = "Your Name you@example.com"
```

## Run

```bash
findoc ingest-edgar --dry-run      # list what would be downloaded
findoc -v ingest-edgar             # download; safe to re-run (skips what's stored)
findoc ingest-financebench         # 150 questions + 84 PDFs -> data/golden/financebench.jsonl
findoc validate-golden             # every evidence page found at its stated (zero-based) index
findoc parse-financebench          # PDFs -> data/processed/pages (per-page JSONL)
findoc chunk                       # strategies in config -> data/processed/chunks
findoc chunk-coverage              # upper bound: how often evidence fits in one chunk
findoc index                       # BM25 index per chunk set -> data/index/bm25
findoc search "3M capital expenditure 2018" --doc 3M_2018_10K   # logged to data/audit/queries.jsonl
findoc eval-retrieval              # hit@k / recall@k / MRR: corpus, auto-company, auto, doc scopes
findoc search "3M FY2018 capital expenditure" --auto   # filters from the query text
findoc eval-compare auto auto-soft # per-question wins/losses + sign test between two scopes
findoc audit-log                   # recent runs: status, command, git commit, run_id
findoc audit-verify                # check the audit log hash chain
FINDOC_USER_AGENT="Your Name you@example.com" pytest -m network   # live smoke test
```

FinanceBench (CC-BY-NC-4.0) is pinned to a commit in `config/ingest.toml`.
Its `evidence_page_num` is a zero-based PDF page index; `validate-golden`
re-checks that for all 189 evidence pages.

Chunk coverage on the 189 golden evidence passages (token recall of the best
chunk on the evidence page; see `src/findoc/eval/coverage.py`):

| Strategy | Chunks | >=0.95 | >=0.80 | >=0.50 |
|---|---|---|---|---|
| page | 11,935 | 170 | 178 | 189 |
| window-300-50 | 28,319 | 136 | 161 | 187 |
| window-150-30 | 54,920 | 70 | 89 | 150 |

Smaller chunks split the evidence (median passage ~1,000 characters, often a
whole financial table). Whether their retrieval precision makes up for that is
what step 4 measures.

BM25 baseline (150 questions; relevance = an evidence page in the top k):

| Index | Scope | hit@1 | hit@5 | hit@10 | hit@20 | MRR |
|---|---|---|---|---|---|---|
| page | corpus | 0.087 | 0.127 | 0.160 | 0.233 | 0.109 |
| page | doc | 0.147 | 0.347 | 0.507 | 0.627 | 0.240 |
| window-300-50 | corpus | 0.080 | 0.107 | 0.140 | 0.220 | 0.102 |
| window-300-50 | doc | 0.167 | 0.333 | 0.467 | 0.553 | 0.247 |
| window-150-30 | corpus | 0.080 | 0.113 | 0.120 | 0.173 | 0.100 |
| window-150-30 | doc | 0.167 | 0.307 | 0.453 | 0.553 | 0.245 |

Top-1 diagnosis, page index, corpus scope: 66 wrong company, 34 right company
but wrong filing (year/type), 31 right filing but wrong page, 19 hits. The
question names the company and fiscal year ("FY2018 ... for 3M"), but BM25
treats them as ordinary words ("fy2018" never appears in a filing). Turning
those into metadata filters is the next measured change.

### Experiment 1: company and fiscal-year filters from the query

`src/findoc/query.py` resolves company names (official name, suffix-stripped
name, and aliases in `config/entities.toml` written for all 32 companies) and
the latest four-digit year in the question into metadata filters.

| Index: page | hit@1 | hit@5 | hit@10 | hit@20 | MRR |
|---|---|---|---|---|---|
| corpus (no filter) | 0.087 | 0.127 | 0.160 | 0.233 | 0.109 |
| + company filter | 0.093 | 0.187 | 0.280 | 0.407 | 0.146 |
| + company + fiscal year | 0.113 | 0.260 | 0.427 | 0.553 | 0.193 |
| oracle: question's own document | 0.147 | 0.347 | 0.507 | 0.627 | 0.240 |

Query understanding: company detected and correct for 147/150 (the other 3
name no company); fiscal year detected for 132, correct for 128.

The year filter wrongly excluded the answer's document for 4 questions, all
forward-looking or "as of" phrasing ("forecasting for FY2023" is answered in
the FY2022 10-K; "as of FY2021 ... expect to pay in 2024"). The latest-year
rule is wrong for those. Remaining gap to the oracle: 30 questions where the
company and year match more than one filing (10-K, 10-Q, 8-K, earnings).

### Experiment 1b: two follow-up changes, judged question by question

With 150 questions, one question moves hit@k by 0.0067, so summary tables
alone can mislead. `findoc eval-compare` counts per-question wins and losses
between two settings and runs an exact sign test.

| Comparison (page index) | hit@5 W-L | hit@10 W-L | p (hit@10) | Decision |
|---|---|---|---|---|
| filters (company + soft year) vs no filters | 22-0 | 42-0 | <0.001 | large, never hurts |
| B: soft year rule vs latest-year rule | 2-0 | 2-0 | 0.50 | keep: fixes 3 of 4 filtered-out answers, no losses |
| A: strip company + year words from scored query | 9-11 | 11-17 | 0.35 | reject: churns ~25 questions both ways |
| A': strip company only | 10-11 | 12-16 | 0.57 | reject |

Soft year rule: "as of FY X" sets the year to X; forward-looking wording
(forecast, expect, guidance, outlook) also admits the prior year's filing.
`search --auto` uses company filter + soft year rule, without stripping.

Raw files land in `data/raw/edgar/{cik}/{accession}/`, and
`data/raw/edgar/manifest.jsonl` records each one (URL, filing date, sha256).

## Record keeping and audit trail

| Record | Where | What it proves |
|---|---|---|
| Run record (one per command, success or failure) | `data/audit/runs.jsonl` | who, when, which command/config/git commit/package versions, input and output fingerprints, counts |
| Hash chain over run records | `seq`, `prev_hash`, `record_hash` fields | any edit, deletion, insertion or reordering is detected by `findoc audit-verify` |
| Raw file manifests | `data/raw/*/manifest.jsonl` | URL, download time, sha256 and run_id for every source file |
| Parse metadata | `data/processed/pages/*/*.meta.json` | source sha256, extractor version, run_id |
| Chunk lineage | `data/processed/chunks/*/*.lineage.json` | per document: pages sha256, source sha256, parse run_id; chunk file sha256 and run_id |

The SEC User-Agent (contains an email address) is stored only as a hash in
run records. The hash chain shows tampering; it does not prevent it. In
production the log would also go to write-once storage (e.g. S3 Object Lock).

## Experiment 2: dense and hybrid retrieval (desktop GPU -> laptop)

The desktop embeds; the laptop searches and evaluates without a GPU or model.

```bash
# desktop (once): clone, install with the embedding extra, rebuild chunks
git clone https://github.com/RonMillikan-ssrat/fin-doc-ai && cd fin-doc-ai
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,embed]"
findoc ingest-financebench && findoc parse-financebench && findoc chunk
sha256sum data/processed/chunks/financebench/*.jsonl   # must match the laptop
findoc embed                                           # bge-m3, all chunk sets
tar czf dense.tgz data/index/dense

# laptop: unpack and evaluate
tar xzf dense.tgz
findoc eval-retrieval --scope auto-soft
findoc eval-compare bm25:auto-soft hybrid:auto-soft
```

Results (page chunks, company filter + soft year rule; first run with the
model revision unpinned, probe fingerprint 4c69bc16b611b452):

| Retriever | hit@1 | hit@5 | hit@10 | hit@20 | MRR |
|---|---|---|---|---|---|
| BM25 | 0.120 | 0.273 | 0.440 | 0.573 | 0.204 |
| dense (bge-m3) | 0.227 | 0.487 | 0.667 | 0.780 | 0.355 |
| hybrid (RRF, equal weight) | 0.220 | 0.440 | 0.607 | 0.747 | 0.332 |

- dense vs BM25: 41 wins / 9 losses at hit@5 (sign test p < 0.001)
- hybrid vs dense: losses outnumber wins at every k (e.g. 8-17 at hit@10), not
  significant (p 0.06-1.0); equal-weight fusion with a much weaker BM25 does not help
- for dense, the company filter adds little (hit@5 0.387 -> 0.400); the fiscal-year
  filter adds most (-> 0.473): the model cannot tell near-identical pages from
  different years apart, metadata can
- page chunks: median 778 tokens, p95 1,320, 13 of 11,935 truncated at 2,048;
  a 512-token model would have truncated most pages. RTX 2080: 41.5 chunks/s.

Each dense index records the model, library versions, GPU, token-length
statistics (including how many chunks were truncated), and a probe
fingerprint of the model's output, which is part of the index_id.

## Machines

- **Laptop:** ingestion, parsing, indexing, retrieval, eval harness, tests.
- **Desktop GPU:** self-hosted inference (vLLM), embedding at scale, fine-tuning.

Code moves between machines through git; `data/` does not (re-run ingestion,
or copy it with rsync).

## Answering questions (steps 2 and 3)

```bash
export ANTHROPIC_API_KEY=...            # never put the key in config files
findoc ask "What is the FY2018 capital expenditure amount for 3M?"
findoc eval-answers --limit 10          # trial run first
findoc eval-answers --judge             # all 150, plus an LLM judge
```

Each answer cites its sources as [S1]..[Sk]; citations are resolved to
document and page, and citations to sources the model was not shown are
flagged. If the sources lack the answer the model is told to say so rather
than guess. Every answer (question, sources shown, prompt version and hash,
model, raw output, citations, tokens, latency) is appended to the
hash-chained `data/audit/answers.jsonl`. The hosted API (version 2026-10-21)
does not accept a temperature setting, so a re-run can word an answer
differently; the audit record is the system of record.

Scoring (`src/findoc/eval/answers.py`):

| Check | How |
|---|---|
| Numeric match | gold figures (1-2 per answer, years ignored) found in the answer within 1%, allowing millions/billions differences; read with `n_numbers`, since a pasted table can match by accident |
| Cited evidence | a valid citation points to a golden evidence page |
| Refusals | split by whether retrieval surfaced an evidence page (refusing when it did not is correct behaviour) |
| LLM judge | optional; correct / partially_correct / incorrect vs the gold answer, prompt versioned, per-question reasons kept for human spot checks |

First real trial (10 questions, BM25, prompt answer-v1, max_tokens 800):
4 of 10 answers were long formatted explanations cut off at max_tokens,
which also hid one "cannot be calculated" conclusion. Fixes: prompt
answer-v2 (under 150 words, plain text), max_tokens 1500, and a `truncated`
flag plus partial-answer recovery so truncation is counted, never silent.

Full run (150 questions, dense retrieval, prompt answer-v2, answerer and judge
both claude-sonnet-5-6, run 20261228T234847Z-eb0ad479):

| | Questions | Judged correct | Partial | Incorrect |
|---|---|---|---|---|
| Answered, evidence page retrieved | 66 | 63 | 1 | 2 |
| Answered, evidence not retrieved | 28 | 19 | 6 | 3 |
| All answered (coverage 63%) | 94 | 82 (87%) | 7 | 5 (5%) |
| Declined (49 of them with no evidence retrieved) | 56 | | | |

The model cited an evidence page in 72 of the 73 questions where retrieval
supplied one; numeric match 58/67.

Is the judge trustworthy? Three checks on the same answers:

| Check | Result |
|---|---|
| Human labels vs Sonnet judge (stratified sample of 15) | 15/15 agree, Cohen's kappa 1.0 |
| Human labels vs Opus judge (same 15) | 15/15 agree, kappa 1.0 |
| Opus vs Sonnet judge, all 150 (`rejudge`) | 144/150 same verdict, kappa 0.93; Opus moved 1 answer out of "correct" and 0 into it, so no sign the answerer graded itself generously |

Opus scores: 86% correct and 3% incorrect when answered; 95% correct when
answered with the evidence page retrieved. Of the 6 judge disagreements, 4
were Opus verdicts cut off by a 300-token limit (3 with no text at all); the
limit is now 1024, truncated verdicts are recovered, and the judge's stop
reason and response content types are recorded. The human sample is small
(15), so these checks support the judge rather than prove it.

Judge checks:

```bash
findoc judge-sample --n 15        # stratified CSV; label human_verdict yourself first
findoc judge-agreement data/eval/answers/<run>/judge_sample_seed0.csv   # accuracy + Cohen's kappa
findoc eval-compare-answers <run A> <run B>                              # per-question sign tests
findoc rejudge <run>              # re-grade stored answers with the current [judge] model; reports
                                  # agreement with the previous judge (kappa) and who flipped
```

Local models: set `[llm] provider = "openai_compatible"` and point `base_url`
at Ollama, llama.cpp server or vLLM on the GPU machine.

## Website charts

```bash
findoc report            # -> data/report/<run_id>/*.svg + report.json
```

Every value is read from eval run files (latest run per retriever / chunk
set / scope); each chart's footer names its source eval runs and the git
commit, and report.json lists each chart's sources and sha256. Output is
byte-reproducible for the same inputs.

## Data and licenses

| Item | License / terms | How it is used |
|---|---|---|
| This code | MIT (see LICENSE) | |
| FinanceBench open-source sample (Patronus AI) | CC-BY-NC-4.0 | Downloaded at run time from a pinned commit; not redistributed in this repo |
| SEC EDGAR filings | Public; SEC fair-access rules (User-Agent with contact, <=10 requests/s) | Downloaded at run time |
| BAAI/bge-m3 embedding model | MIT | Downloaded at run time, revision pinned in `config/ingest.toml` |

Results are retrieval metrics on a 150-question public sample; they are not a
claim about answer accuracy or about any production system.
