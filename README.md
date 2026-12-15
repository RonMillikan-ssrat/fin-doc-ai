# fin-doc-ai

An enterprise-style document AI platform built on public financial data:
unstructured data processing, document indexing, retrieval, LLM inference and
evaluation.

| Layer | Status |
|---|---|
| EDGAR ingestion (incremental, immutable raw storage, sha256 manifest) | done |
| FinanceBench golden set + source PDFs (pinned commit, page-index validation) | done |
| 8-K exhibits (EX-99 press releases) | planned |
| Parsing / chunking | next |
| Hybrid index + retrieval API (point-in-time filters) | planned |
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
FINDOC_USER_AGENT="Your Name you@example.com" pytest -m network   # live smoke test
```

FinanceBench (CC-BY-NC-4.0) is pinned to a commit in `config/ingest.toml`.
Its `evidence_page_num` is a zero-based PDF page index; `validate-golden`
re-checks that for all 189 evidence pages.

Raw files land in `data/raw/edgar/{cik}/{accession}/`, and
`data/raw/edgar/manifest.jsonl` records each one (URL, filing date, sha256).

## Machines

- **Laptop:** ingestion, parsing, indexing, retrieval, eval harness, tests.
- **Desktop GPU:** self-hosted inference (vLLM), embedding at scale, fine-tuning.

Code moves between machines through git; `data/` does not (re-run ingestion,
or copy it with rsync).
