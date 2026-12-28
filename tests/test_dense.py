import hashlib
import json
import os

import numpy as np
import pytest

from findoc.dense import (
    DenseRetriever, HybridRetriever, ModelSpec, build_dense_index, probe_fingerprint, rrf_fuse,
)
from findoc.eval.retrieval import evaluate
from findoc.retrieve import Filter, Retriever, StaleIndexError, build_index
from tests.test_retrieval import TEXTS, _chunks, _golden

DIM = 64


class FakeEncoder:
    """Deterministic bag-of-words hashing encoder: similar words -> similar vectors."""

    name = "fake/encoder"
    max_seq_length = 6

    def __init__(self):
        self.calls = 0

    def _vec(self, text):
        v = np.zeros(DIM, dtype=np.float32)
        for w in text.lower().split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode(self, texts, is_query, batch_size=32):
        self.calls += 1
        return np.stack([self._vec(t) for t in texts])

    def count_tokens(self, texts):
        return [len(t.split()) for t in texts]

    def describe(self):
        return {"device": "cpu", "fake": True}


SPEC = ModelSpec(name="fake/encoder", max_seq_length=6)


@pytest.fixture
def setup(tmp_path):
    _chunks(tmp_path)
    build_index(tmp_path, "fb", "page")
    golden = [_golden("q1", "B_2022_10K", [3], "dividend declared per share")]
    info = build_dense_index(tmp_path, "fb", "page", FakeEncoder(), SPEC, golden=golden)
    return tmp_path, info, golden


def test_dense_index_metadata(setup):
    d, info, _ = setup
    assert info["dim"] == DIM and info["n_chunks"] == 4 and info["model"] == "fake/encoder"
    assert info["tokens"]["truncated"] == 1  # only the 9-word chunk exceeds max_seq_length=6
    out = d / "index/dense/fb/page/fake__encoder"
    assert np.load(out / "embeddings.npy").dtype == np.float16
    assert info["index_id"].startswith("dense-")


def test_index_id_changes_with_model_behaviour(setup, tmp_path):
    d, info, _ = setup

    class Shifted(FakeEncoder):
        def _vec(self, text):
            return super()._vec(text + " drift")

    again = build_dense_index(d, "fb", "page", FakeEncoder(), SPEC)
    shifted = build_dense_index(d, "fb", "page", Shifted(), SPEC)
    assert again["index_id"] == info["index_id"]
    assert shifted["probe_fingerprint"] != info["probe_fingerprint"]
    assert shifted["index_id"] != info["index_id"]


def test_dense_search_uses_precomputed_queries_without_encoder(setup):
    d, _, golden = setup
    r = DenseRetriever(d, "fb", "page", SPEC, encoder=None)
    hits = r.search(golden[0]["question"], 2)
    assert hits[0].doc_id == "B_2022_10K" and hits[0].page_index == 3
    with pytest.raises(RuntimeError, match="not precomputed"):
        r.search("something never embedded", 2)


def test_dense_search_with_encoder_and_filter(setup):
    d, _, _ = setup
    r = DenseRetriever(d, "fb", "page", SPEC, encoder=FakeEncoder())
    hits = r.search("revenue", 4, Filter(companies=["A"]))
    assert {h.doc_id for h in hits} == {"A_2018_10K"}


def test_dense_refuses_stale_chunks_and_tampered_embeddings(setup):
    d, _, _ = setup
    emb = d / "index/dense/fb/page/fake__encoder/embeddings.npy"
    original = emb.read_bytes()
    np.save(emb, np.zeros((4, DIM), dtype=np.float16))
    with pytest.raises(RuntimeError, match="checksum"):
        DenseRetriever(d, "fb", "page", SPEC)
    emb.write_bytes(original)
    p = d / "processed/chunks/fb/page.jsonl"
    p.write_text(p.read_text().replace("dividend declared", "dividend paid"))
    with pytest.raises(StaleIndexError):
        DenseRetriever(d, "fb", "page", SPEC)


def test_rrf_fuse_math_and_ties():
    fused = rrf_fuse([[1, 2, 3], [3, 1]], k_rrf=60)
    scores = dict(fused)
    assert scores[1] == pytest.approx(1 / 61 + 1 / 62)
    assert scores[3] == pytest.approx(1 / 63 + 1 / 61)
    assert [i for i, _ in fused] == [1, 3, 2]  # in both lists beats one list
    assert [i for i, _ in rrf_fuse([[5], [4]])] == [4, 5]  # equal score: lower index first


def test_hybrid_fuses_and_requires_same_chunks(setup):
    d, _, golden = setup
    bm25 = Retriever(d, "fb", "page")
    dense = DenseRetriever(d, "fb", "page", SPEC)
    h = HybridRetriever(bm25, dense)
    hits = h.search(golden[0]["question"], 3)
    assert hits[0].chunk_id == "B_2022_10K:p0003:c00"
    assert h.companies() == ["A", "B"]  # chunk-set methods delegate
    dense.info = dict(dense.info, chunk_sha256="other")
    with pytest.raises(ValueError):
        HybridRetriever(bm25, dense)


def test_eval_runs_for_dense_and_hybrid(setup):
    d, _, golden = setup
    bm25 = Retriever(d, "fb", "page")
    dense = DenseRetriever(d, "fb", "page", SPEC)
    for r in (dense, HybridRetriever(bm25, dense)):
        _, s = evaluate(r, golden, "doc")
        assert s["hit@1"] == 1.0


def test_cli_eval_skips_missing_dense_index(tmp_path, capsys):
    from findoc.cli import main

    data = tmp_path / "data"
    _chunks(data)
    (data / "processed/chunks/financebench").mkdir(parents=True)
    (data / "processed/chunks/fb/page.jsonl").rename(data / "processed/chunks/financebench/page.jsonl")
    build_index(data, "financebench", "page")
    (data / "golden").mkdir()
    (data / "golden/financebench.jsonl").write_text(json.dumps(_golden("q1", "A_2018_10K", [0], "capital expenditure")) + "\n")
    cfg = tmp_path / "ingest.toml"
    cfg.write_text(f'[ingest]\ndata_dir = "{data}"\n[index]\ntags = ["page"]\n[dense]\nname = "fake/encoder"\n')
    assert main(["eval-retrieval", "--config", str(cfg), "--scope", "doc",
                 "--entities", str(tmp_path / "none.toml")]) == 0
    out = capsys.readouterr().out
    assert "bm25      page" in out and "no dense index" in out


@pytest.mark.network
@pytest.mark.skipif(not os.environ.get("FINDOC_HF"), reason="set FINDOC_HF=1 to download the real model")
def test_real_bge_m3_encoder_smoke():
    from findoc.dense import SentenceTransformerEncoder

    enc = SentenceTransformerEncoder(ModelSpec())
    v = enc.encode(["capital expenditure", "purchases of property, plant and equipment", "dividends"], False)
    assert v.shape == (3, 1024)
    assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-3)
    assert v[0] @ v[1] > v[0] @ v[2]  # capex is closer to PP&E purchases than to dividends
    assert len(probe_fingerprint(enc)) == 16


def test_dense_refuses_index_built_with_different_revision(setup):
    d, _, _ = setup
    with pytest.raises(StaleIndexError, match="revision"):
        DenseRetriever(d, "fb", "page", ModelSpec(name="fake/encoder", max_seq_length=6, revision="abc123"))


def test_strip_scopes_skipped_for_dense_without_model(setup):
    from findoc.eval.retrieval import needs_new_query_vectors

    d, _, _ = setup
    dense = DenseRetriever(d, "fb", "page", SPEC)
    hybrid = HybridRetriever(Retriever(d, "fb", "page"), dense)
    assert needs_new_query_vectors(dense, "auto-strip-soft")
    assert needs_new_query_vectors(hybrid, "auto-strip")
    assert not needs_new_query_vectors(dense, "auto-soft")
    assert not needs_new_query_vectors(Retriever(d, "fb", "page"), "auto-strip")
    dense.encoder = FakeEncoder()
    assert not needs_new_query_vectors(dense, "auto-strip-soft")


def test_cli_eval_skips_stale_dense_index(tmp_path, capsys):
    from findoc.cli import main

    data = tmp_path / "data"
    _chunks(data)
    (data / "processed/chunks/financebench").mkdir(parents=True)
    (data / "processed/chunks/fb/page.jsonl").rename(data / "processed/chunks/financebench/page.jsonl")
    build_index(data, "financebench", "page")
    build_dense_index(data, "financebench", "page", FakeEncoder(), SPEC)  # built with revision None
    (data / "golden").mkdir()
    (data / "golden/financebench.jsonl").write_text(
        json.dumps(_golden("q1", "A_2018_10K", [0], "capital expenditure")) + "\n")
    cfg = tmp_path / "ingest.toml"
    cfg.write_text(f'[ingest]\ndata_dir = "{data}"\n[index]\ntags = ["page"]\n'
                   f'[dense]\nname = "fake/encoder"\nmax_seq_length = 6\nrevision = "pinned"\n')
    assert main(["eval-retrieval", "--config", str(cfg), "--scope", "doc",
                 "--entities", str(tmp_path / "none.toml")]) == 0
    out = capsys.readouterr().out
    assert "skipping dense/hybrid for page" in out and "bm25      page" in out
