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
| Hybrid index + retrieval API (point-in-time filters) | next |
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

## Machines

- **Laptop:** ingestion, parsing, indexing, retrieval, eval harness, tests.
- **Desktop GPU:** self-hosted inference (vLLM), embedding at scale, fine-tuning.

Code moves between machines through git; `data/` does not (re-run ingestion,
or copy it with rsync).
