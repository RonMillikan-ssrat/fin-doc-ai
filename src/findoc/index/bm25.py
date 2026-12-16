"""BM25 keyword index, implemented directly so the scoring is visible.

For a query q and chunk d:

    score(d, q) = sum over terms t in q of  qtf(t) * idf(t) * tf(t,d) * (k1 + 1)
                                                    ---------------------------------
                                                    tf(t,d) + k1 * (1 - b + b * |d| / avgdl)

    idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))      (Lucene's non-negative form)

- tf(t,d): count of t in chunk d; |d|: chunk length in tokens; avgdl: mean length
- k1 controls how fast repeated terms saturate; b controls length normalization
- qtf(t): count of t in the query

Everything except qtf depends only on the chunk, so we precompute the per-(chunk,
term) weight once into a sparse matrix W (chunks x vocab). Searching is then a
sparse matrix-vector product, W @ q, followed by a top-k selection.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp

# Keeps financial numbers whole: "1,577.00", "12.5", "2018"
_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
# Generic English stopwords only. Removing FinanceBench's prompt boilerplate
# ("give a response ... relying on the details shown") would tune the index to
# the eval set; query cleaning is a separate, measured change if we do it.
STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was were "
    "what which with how did does do".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


@dataclass
class BM25Params:
    k1: float = 1.5
    b: float = 0.75

    def to_dict(self) -> dict:
        return {"k1": self.k1, "b": self.b}


class BM25Index:
    def __init__(self, weights: sp.csr_matrix, vocab: dict[str, int], params: BM25Params):
        self.W = weights
        self.vocab = vocab
        self.params = params

    @property
    def n_docs(self) -> int:
        return self.W.shape[0]

    @classmethod
    def build(cls, texts: list[str], params: BM25Params | None = None) -> "BM25Index":
        params = params or BM25Params()
        docs = [Counter(tokenize(t)) for t in texts]
        vocab: dict[str, int] = {}
        df: Counter = Counter()
        for c in docs:
            for term in c:
                if term not in vocab:
                    vocab[term] = len(vocab)
            df.update(c.keys())
        n = len(docs)
        lengths = np.array([sum(c.values()) for c in docs], dtype=np.float64)
        avgdl = lengths.mean() if n else 0.0
        idf = np.zeros(len(vocab))
        for term, i in vocab.items():
            idf[i] = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))

        rows, cols, vals = [], [], []
        k1, b = params.k1, params.b
        for d, c in enumerate(docs):
            norm = k1 * (1 - b + b * lengths[d] / avgdl) if avgdl else k1
            for term, tf in c.items():
                j = vocab[term]
                rows.append(d)
                cols.append(j)
                vals.append(idf[j] * tf * (k1 + 1) / (tf + norm))
        W = sp.csr_matrix((vals, (rows, cols)), shape=(n, len(vocab)), dtype=np.float32)
        return cls(W, vocab, params)

    def query_vector(self, query: str) -> np.ndarray:
        q = np.zeros(len(self.vocab), dtype=np.float32)
        for term, cnt in Counter(tokenize(query)).items():
            j = self.vocab.get(term)
            if j is not None:  # unseen terms can't match anything
                q[j] = cnt
        return q

    def scores(self, query: str) -> np.ndarray:
        return self.W @ self.query_vector(query)

    def top_k(self, query: str, k: int, mask: np.ndarray | None = None) -> list[tuple[int, float]]:
        """Top-k chunks with score > 0 (a chunk sharing no query term is not a match)."""
        s = self.scores(query).astype(np.float64)
        if mask is not None:
            s[~mask] = 0.0
        k = min(k, int((s > 0).sum()))
        if k <= 0:
            return []
        idx = np.argpartition(-s, k - 1)[:k]
        idx = idx[np.lexsort((idx, -s[idx]))]  # score desc, then index asc: deterministic ties
        return [(int(i), float(s[i])) for i in idx]

    # ---------------- persistence ----------------

    def save(self, directory: Path) -> list[Path]:
        directory.mkdir(parents=True, exist_ok=True)
        wpath, vpath = directory / "weights.npz", directory / "vocab.json"
        sp.save_npz(wpath, self.W, compressed=True)
        vpath.write_text(json.dumps(self.vocab, sort_keys=True))
        return [wpath, vpath]

    @classmethod
    def load(cls, directory: Path, params: BM25Params) -> "BM25Index":
        W = sp.load_npz(directory / "weights.npz").tocsr()
        vocab = json.loads((directory / "vocab.json").read_text())
        return cls(W, vocab, params)
