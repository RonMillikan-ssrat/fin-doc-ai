# fin-doc-ai

An enterprise-style document AI platform built on public financial data:
unstructured data processing, document indexing, retrieval, LLM inference and
evaluation.

| Layer | Status |
|---|---|
| EDGAR ingestion (incremental, immutable raw storage, sha256 manifest) | done |
| FinanceBench golden set + source PDFs (pinned commit, page-index validation) | done |
| 8-K exhibits (EX-99 press releases) | planned |
| PDF parsing (per page, parallel, incremental) + chunking (page / line-packed windows) | done |
| Audit trail: hash-chained run records, lineage sidecars, run IDs in every manifest | done |
| BM25 index (own implementation), retrieval API with metadata filters, query audit log, retrieval eval | done |
| Experiment 1: query understanding (company / fiscal year -> filters) | done |
| Experiment 1b: softer period rule (kept), strip filter terms (rejected), paired comparison with sign test | done |
| Experiment 2 code: dense embeddings (bge-m3), dense + hybrid (RRF) retrieval, cross-machine workflow | ready to run |
| Re-ranking | planned |
| Inference gateway (vLLM on desktop GPU + hosted API) | planned |
| Evaluation harness (retrieval recall@k, citations, numbers checked against XBRL) | planned |
| CFPB complaints use case | planned |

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

Each dense index records the model, library versions, GPU, token-length
statistics (including how many chunks were truncated), and a probe
fingerprint of the model's output, which is part of the index_id.

## Machines

- **Laptop:** ingestion, parsing, indexing, retrieval, eval harness, tests.
- **Desktop GPU:** self-hosted inference (vLLM), embedding at scale, fine-tuning.

Code moves between machines through git; `data/` does not (re-run ingestion,
or copy it with rsync).
