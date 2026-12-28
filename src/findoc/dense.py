"""Dense (embedding) index, dense retrieval, and hybrid fusion with BM25.

Workflow across machines
------------------------
- Desktop GPU: `findoc embed` encodes every chunk (and the golden questions)
  and writes data/index/dense/{source}/{tag}/{model_slug}/.
- Laptop: copy that directory over. Retrieval and eval need no GPU and no
  model: chunk vectors and golden-question vectors are both precomputed.
  Ad-hoc `search --retriever dense` needs the model on CPU (the [embed] extra).

Index identity
--------------
index.json records the model name, requested revision, library versions,
max_seq_length, and a *probe fingerprint*: the hash of the vector for a fixed
sentence, rounded to 3 decimals. If the model weights or library behaviour
change, the probe changes, and the index_id with it. Rounding absorbs harmless
GPU-vs-CPU float noise.

Vectors are L2-normalized and stored as float16 (half the size; cosine
similarity error from float16 is ~1e-3, far below ranking-relevant gaps).
Cosine similarity of normalized vectors is a plain dot product.

Hybrid search (reciprocal rank fusion)
--------------------------------------
    rrf(d) = sum over retrievers r of  1 / (k_rrf + rank_r(d))
Only ranks are fused, never raw scores, so BM25 scores (unbounded) and cosine
similarities (-1..1) don't need calibrating against each other. k_rrf = 60 is
the value from the original RRF paper (Cormack et al., 2009). Both retrievers
apply the same metadata filter before fusion.
"""
from __future__ import annotations

import hashlib
import json
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .audit import canonical, file_sha256
from .retrieve import ChunkSet, Filter, Hit, Retriever, StaleIndexError, _read_chunks, load_verified_chunks
from .storage import atomic_write, utc_now

PROBE_TEXT = "Total revenue for fiscal year 2022 was $1,234 million, up 5% from the prior year."


class Encoder(Protocol):
    name: str
    max_seq_length: int

    def encode(self, texts: list[str], is_query: bool, batch_size: int = 32) -> np.ndarray: ...
    def count_tokens(self, texts: list[str]) -> list[int]: ...
    def describe(self) -> dict: ...


@dataclass
class ModelSpec:
    name: str = "BAAI/bge-m3"
    revision: str | None = None       # pin a commit hash for full reproducibility
    max_seq_length: int = 2048        # longest page chunks are well under this; see truncation report
    query_prefix: str = ""            # bge-m3 needs none; bge-*-v1.5 use an instruction prefix
    fp16: bool = True

    @property
    def slug(self) -> str:
        return self.name.replace("/", "__")


class SentenceTransformerEncoder:
    """Thin wrapper over sentence-transformers. Imports torch only when used."""

    def __init__(self, spec: ModelSpec, device: str | None = None):
        import torch
        from sentence_transformers import SentenceTransformer

        self.spec = spec
        self.name = spec.name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer(spec.name, device=self.device, revision=spec.revision)
        self.model.max_seq_length = spec.max_seq_length
        self.max_seq_length = spec.max_seq_length
        if spec.fp16 and self.device == "cuda":
            self.model.half()  # Turing (RTX 20xx) has fp16 tensor cores but no bf16

    def encode(self, texts: list[str], is_query: bool, batch_size: int = 32) -> np.ndarray:
        if is_query and self.spec.query_prefix:
            texts = [self.spec.query_prefix + t for t in texts]
        vecs = self.model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=len(texts) > 200,
        )
        return vecs.astype(np.float32)

    def count_tokens(self, texts: list[str]) -> list[int]:
        tok = self.model.tokenizer
        return [len(ids) for ids in tok(texts, add_special_tokens=True, truncation=False)["input_ids"]]

    def describe(self) -> dict:
        import sentence_transformers
        import torch
        import transformers

        d = {"device": self.device, "torch": torch.__version__,
             "sentence_transformers": sentence_transformers.__version__,
             "transformers": transformers.__version__, "host_python": platform.python_version()}
        if self.device == "cuda":
            d["gpu"] = torch.cuda.get_device_name(0)
        return d


def probe_fingerprint(encoder: Encoder) -> str:
    v = encoder.encode([PROBE_TEXT], is_query=False)[0]
    return hashlib.sha256(np.round(v, 3).astype(np.float32).tobytes()).hexdigest()[:16]


def dense_dir(data_dir: Path, source: str, tag: str, spec: ModelSpec) -> Path:
    return data_dir / "index" / "dense" / source / tag / spec.slug


def build_dense_index(
    data_dir: Path, source: str, tag: str, encoder: Encoder, spec: ModelSpec,
    golden: list[dict] | None = None, batch_size: int = 16, run_id: str | None = None,
) -> dict:
    chunk_path = data_dir / "processed" / "chunks" / source / f"{tag}.jsonl"
    chunk_sha = file_sha256(chunk_path)
    chunks = _read_chunks(chunk_path)
    texts = [c["text"] for c in chunks]

    lengths = np.array(encoder.count_tokens(texts))
    truncated = int((lengths > encoder.max_seq_length).sum())
    probe = probe_fingerprint(encoder)

    t0 = time.monotonic()
    vecs = encoder.encode(texts, is_query=False, batch_size=batch_size)
    seconds = time.monotonic() - t0

    out = dense_dir(data_dir, source, tag, spec)
    out.mkdir(parents=True, exist_ok=True)
    emb_path = out / "embeddings.npy"
    np.save(emb_path, vecs.astype(np.float16))
    files = {"embeddings.npy": file_sha256(emb_path)}

    if golden:  # precompute question vectors so laptop eval needs no model
        qtexts = [g["question"] for g in golden]
        qv = encoder.encode(qtexts, is_query=True, batch_size=batch_size)
        np.save(out / "queries.npy", qv.astype(np.float16))
        qmeta = [{"id": g["id"], "text_sha256": hashlib.sha256(t.encode()).hexdigest()}
                 for g, t in zip(golden, qtexts)]
        atomic_write(out / "queries.json", json.dumps(qmeta).encode())
        files["queries.npy"] = file_sha256(out / "queries.npy")

    ident = {"chunk_sha256": chunk_sha, "model": spec.name, "revision": spec.revision,
             "max_seq_length": spec.max_seq_length, "query_prefix": spec.query_prefix, "probe": probe}
    info = {
        "index_id": "dense-" + hashlib.sha256(canonical(ident)).hexdigest()[:16],
        "kind": "dense",
        "source": source,
        "tag": tag,
        "chunk_file": str(chunk_path.relative_to(data_dir)),
        "chunk_sha256": chunk_sha,
        "model": spec.name,
        "revision": spec.revision,
        "max_seq_length": spec.max_seq_length,
        "query_prefix": spec.query_prefix,
        "probe_fingerprint": probe,
        "dim": int(vecs.shape[1]),
        "n_chunks": len(chunks),
        "tokens": {"median": int(np.median(lengths)), "p95": int(np.percentile(lengths, 95)),
                   "max": int(lengths.max()), "truncated": truncated},
        "encode_seconds": round(seconds, 1),
        "chunks_per_second": round(len(chunks) / seconds, 1) if seconds else None,
        "encoder": encoder.describe(),
        "files": files,
        "run_id": run_id,
        "built_at": utc_now(),
    }
    atomic_write(out / "index.json", json.dumps(info, indent=1).encode())
    return info


class DenseRetriever(ChunkSet):
    kind = "dense"

    def __init__(self, data_dir: Path, source: str, tag: str, spec: ModelSpec,
                 encoder: Encoder | None = None):
        self.dir = dense_dir(data_dir, source, tag, spec)
        self.info = json.loads((self.dir / "index.json").read_text())
        built = {k: self.info.get(k) for k in ("revision", "max_seq_length", "query_prefix")}
        wanted = {"revision": spec.revision, "max_seq_length": spec.max_seq_length,
                  "query_prefix": spec.query_prefix}
        if built != wanted:
            diff = {k: (built[k], wanted[k]) for k in built if built[k] != wanted[k]}
            raise StaleIndexError(
                f"dense index {self.info['index_id']} was built with settings that differ from "
                f"config [dense] (built, config): {diff}; re-run `findoc embed`")
        super().__init__(load_verified_chunks(data_dir, self.info))
        emb = self.dir / "embeddings.npy"
        if file_sha256(emb) != self.info["files"]["embeddings.npy"]:
            raise RuntimeError(f"{emb} does not match its index.json checksum")
        self.E = np.load(emb).astype(np.float32)
        if self.E.shape[0] != len(self.chunks):
            raise RuntimeError("embedding count does not match chunk count")
        self.encoder = encoder
        self._qcache: dict[str, np.ndarray] = {}
        qpath = self.dir / "queries.npy"
        if qpath.exists():
            qv = np.load(qpath).astype(np.float32)
            meta = json.loads((self.dir / "queries.json").read_text())
            self._qcache = {m["text_sha256"]: qv[i] for i, m in enumerate(meta)}

    @property
    def index_id(self) -> str:
        return self.info["index_id"]

    def can_encode(self, query: str) -> bool:
        """True if this query has a precomputed vector or an encoder is loaded."""
        return self.encoder is not None or hashlib.sha256(query.encode()).hexdigest() in self._qcache

    def query_vector(self, query: str) -> np.ndarray:
        key = hashlib.sha256(query.encode()).hexdigest()
        if key in self._qcache:
            return self._qcache[key]
        if self.encoder is None:
            raise RuntimeError(
                "query not precomputed and no encoder loaded; install the [embed] extra to "
                "encode new queries on CPU")
        return self.encoder.encode([query], is_query=True)[0]

    def ranked(self, query: str, k: int, f: Filter | None = None) -> list[tuple[int, float]]:
        s = self.E @ self.query_vector(query)
        m = self.mask(f or Filter())
        if m is not None:
            s = np.where(m, s, -np.inf)
        k = min(k, int(np.isfinite(s).sum()))
        if k <= 0:
            return []
        idx = np.argpartition(-s, k - 1)[:k]
        idx = idx[np.lexsort((idx, -s[idx]))]
        return [(int(i), float(s[i])) for i in idx]

    def search(self, query: str, k: int = 10, f: Filter | None = None) -> list[Hit]:
        return [self.hit(i, rank, s) for rank, (i, s) in enumerate(self.ranked(query, k, f), 1)]


def rrf_fuse(rankings: list[list[int]], k_rrf: int = 60) -> list[tuple[int, float]]:
    """Reciprocal rank fusion over lists of chunk indices (best first)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            scores[i] = scores.get(i, 0.0) + 1.0 / (k_rrf + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class HybridRetriever:
    kind = "hybrid"

    def __init__(self, bm25: Retriever, dense: DenseRetriever, k_rrf: int = 60, depth: int = 100):
        if bm25.info["chunk_sha256"] != dense.info["chunk_sha256"]:
            raise ValueError("BM25 and dense indexes were built from different chunk files")
        self.bm25, self.dense, self.k_rrf, self.depth = bm25, dense, k_rrf, depth

    def __getattr__(self, name):  # companies(), docs, doc_in_scope(), mask() come from the chunk set
        return getattr(self.dense, name)

    @property
    def index_id(self) -> str:
        return f"hybrid({self.bm25.index_id},{self.dense.index_id},k={self.k_rrf})"

    def search(self, query: str, k: int = 10, f: Filter | None = None) -> list[Hit]:
        depth = max(k, self.depth)
        lists = [[i for i, _ in self.bm25.ranked(query, depth, f)],
                 [i for i, _ in self.dense.ranked(query, depth, f)]]
        fused = rrf_fuse(lists, self.k_rrf)[:k]
        return [self.dense.hit(i, rank, s) for rank, (i, s) in enumerate(fused, 1)]
