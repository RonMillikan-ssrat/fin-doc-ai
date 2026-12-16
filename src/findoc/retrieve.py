"""Index building and the retrieval API.

Index layout: data/index/bm25/{tag}/
    weights.npz, vocab.json   the BM25 index
    index.json                identity + lineage: index_id, chunk file + sha256,
                              params, sizes, run_id, build time, file checksums

index_id is derived from the chunk file's sha256, the parameters and the
tokenizer version, so the same inputs always give the same id, and any change
gives a new one. Query audit records carry index_id, which pins down exactly
which data a past answer was retrieved from.

On load, the Retriever re-hashes the chunk file and refuses to serve if it no
longer matches what the index was built from (stale index = silent wrong
citations, which is worse than an error).
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .audit import AuditLog, canonical, file_sha256
from .index.bm25 import BM25Index, BM25Params
from .storage import atomic_write, utc_now

TOKENIZER_VERSION = "bm25-tok-1"


class StaleIndexError(RuntimeError):
    pass


def index_dir(data_dir: Path, source: str, tag: str) -> Path:
    return data_dir / "index" / "bm25" / source / tag


def _read_chunks(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def build_index(
    data_dir: Path, source: str, tag: str, params: BM25Params | None = None, run_id: str | None = None
) -> dict:
    params = params or BM25Params()
    chunk_path = data_dir / "processed" / "chunks" / source / f"{tag}.jsonl"
    chunk_sha = file_sha256(chunk_path)
    chunks = _read_chunks(chunk_path)
    t0 = time.monotonic()
    idx = BM25Index.build([c["text"] for c in chunks], params)
    out = index_dir(data_dir, source, tag)
    files = idx.save(out)
    ident = {"chunk_sha256": chunk_sha, "params": params.to_dict(), "tokenizer": TOKENIZER_VERSION}
    info = {
        "index_id": "bm25-" + hashlib.sha256(canonical(ident)).hexdigest()[:16],
        "kind": "bm25",
        "source": source,
        "tag": tag,
        "chunk_file": str(chunk_path.relative_to(data_dir)),
        "chunk_sha256": chunk_sha,
        "params": params.to_dict(),
        "tokenizer": TOKENIZER_VERSION,
        "n_chunks": idx.n_docs,
        "vocab_size": len(idx.vocab),
        "nnz": int(idx.W.nnz),
        "build_seconds": round(time.monotonic() - t0, 2),
        "files": {p.name: file_sha256(p) for p in files},
        "run_id": run_id,
        "built_at": utc_now(),
    }
    atomic_write(out / "index.json", json.dumps(info, indent=1).encode())
    return info


@dataclass
class Filter:
    """Metadata filters. Empty fields mean 'no restriction'."""
    doc_ids: list[str] = field(default_factory=list)
    companies: list[str] = field(default_factory=list)
    doc_types: list[str] = field(default_factory=list)
    min_period: int | None = None
    max_period: int | None = None  # fiscal-year "as of" bound

    def is_empty(self) -> bool:
        return not (self.doc_ids or self.companies or self.doc_types
                    or self.min_period is not None or self.max_period is not None)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Hit:
    rank: int
    score: float
    chunk_id: str
    doc_id: str
    page_index: int
    company: str
    doc_type: str
    doc_period: int | None
    text: str

    def citation(self) -> str:
        return f"{self.doc_id}, page {self.page_index + 1}"  # human page numbers are 1-based


class ChunkSet:
    """Chunk metadata shared by every retriever: filtering masks and hit construction."""

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self._doc = np.array([c["doc_id"] for c in chunks])
        self._company = np.array([c.get("company", "") for c in chunks])
        self._type = np.array([c.get("doc_type", "") for c in chunks])
        self._period = np.array([c.get("doc_period") or -1 for c in chunks])
        self.docs = {c["doc_id"]: {"company": c.get("company", ""), "doc_type": c.get("doc_type", ""),
                                   "doc_period": c.get("doc_period")} for c in chunks}

    def companies(self) -> list[str]:
        return sorted({d["company"] for d in self.docs.values() if d["company"]})

    def doc_in_scope(self, doc_id: str, f: "Filter") -> bool:
        m = self.mask(f)
        return True if m is None else bool(m[self._doc == doc_id].any())

    def mask(self, f: Filter) -> np.ndarray | None:
        if f.is_empty():
            return None
        m = np.ones(len(self.chunks), dtype=bool)
        if f.doc_ids:
            m &= np.isin(self._doc, f.doc_ids)
        if f.companies:
            m &= np.isin(self._company, f.companies)
        if f.doc_types:
            m &= np.isin(self._type, f.doc_types)
        if f.min_period is not None:
            m &= self._period >= f.min_period
        if f.max_period is not None:
            m &= (self._period >= 0) & (self._period <= f.max_period)
        return m

    def hit(self, i: int, rank: int, score: float) -> Hit:
        c = self.chunks[i]
        return Hit(rank, round(score, 4), c["chunk_id"], c["doc_id"], c["page_index"],
                   c.get("company", ""), c.get("doc_type", ""), c.get("doc_period"), c["text"])


def load_verified_chunks(data_dir: Path, info: dict) -> list[dict]:
    """Load the chunk file an index was built from, refusing if it has changed since."""
    chunk_path = data_dir / info["chunk_file"]
    if file_sha256(chunk_path) != info["chunk_sha256"]:
        raise StaleIndexError(
            f"{chunk_path} changed since index {info['index_id']} was built; rebuild the index"
        )
    return _read_chunks(chunk_path)


class Retriever(ChunkSet):
    """BM25 retriever."""

    kind = "bm25"

    def __init__(self, data_dir: Path, source: str, tag: str, verify: bool = True):
        self.dir = index_dir(data_dir, source, tag)
        self.info = json.loads((self.dir / "index.json").read_text())
        chunks = load_verified_chunks(data_dir, self.info) if verify else _read_chunks(
            data_dir / self.info["chunk_file"])
        self.index = BM25Index.load(self.dir, BM25Params(**self.info["params"]))
        if len(chunks) != self.index.n_docs:
            raise StaleIndexError("chunk count does not match index")
        super().__init__(chunks)

    @property
    def index_id(self) -> str:
        return self.info["index_id"]

    def ranked(self, query: str, k: int, f: Filter | None = None) -> list[tuple[int, float]]:
        return self.index.top_k(query, k, self.mask(f or Filter()))

    def search(self, query: str, k: int = 10, f: Filter | None = None) -> list[Hit]:
        return [self.hit(i, rank, s) for rank, (i, s) in enumerate(self.ranked(query, k, f), 1)]


def audited_search(
    retriever: Retriever, query: str, k: int, f: Filter, data_dir: Path, user: str, request_id: str,
    original_query: str | None = None,
) -> tuple[list[Hit], dict]:
    """Search and append a hash-chained query audit record.

    Logged: who, what was asked, which filters, which exact index, what came back.
    Chunk text is not copied into the log; chunk_id + index_id identify it exactly.
    """
    t0 = time.monotonic()
    hits = retriever.search(query, k, f)
    rec = AuditLog(data_dir / "audit" / "queries.jsonl").append({
        "type": "retrieval",
        "request_id": request_id,
        "user": user,
        "at": utc_now(),
        "query": original_query if original_query is not None else query,
        "scored_query": query,
        "filters": f.to_dict(),
        "k": k,
        "index_id": retriever.index_id,
        "hits": [{"rank": h.rank, "chunk_id": h.chunk_id, "score": h.score} for h in hits],
        "latency_ms": round((time.monotonic() - t0) * 1000, 1),
    })
    return hits, rec
