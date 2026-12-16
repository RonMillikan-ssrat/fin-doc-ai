"""Page-aware chunking.

Strategies (compared later by the eval harness, not chosen by taste):
- "page":   one chunk per page. Matches the golden evidence granularity exactly.
- "window": pack whole lines into chunks of at most `size` words, with roughly
            `overlap` words of trailing lines repeated at the start of the next
            chunk. Chunks never cross a page boundary, so every chunk cites
            exactly one page. A single line longer than `size` is split by words.

Chunk ids are deterministic ({doc}:p{page}:c{n}), so re-chunking the same input
gives the same ids and downstream indexes can be diffed.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .storage import atomic_write, utc_now


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    source: str
    page_index: int
    chunk_index: int
    text: str
    n_words: int
    strategy: str
    company: str = ""
    doc_type: str = ""
    doc_period: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def strategy_tag(strategy: str, size: int = 0, overlap: int = 0) -> str:
    if strategy == "page":
        return "page"
    if strategy == "window":
        return f"window-{size}-{overlap}"
    raise ValueError(f"unknown strategy {strategy!r}")


def _split_long_line(line: str, size: int) -> list[str]:
    words = line.split()
    return [" ".join(words[i : i + size]) for i in range(0, len(words), size)]


def window_texts(text: str, size: int, overlap: int) -> list[str]:
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    lines: list[str] = []
    for ln in text.split("\n"):
        if not ln.strip():
            continue
        lines += _split_long_line(ln, size) if len(ln.split()) > size else [ln]

    chunks, cur, cur_words = [], [], 0
    for ln in lines:
        w = len(ln.split())
        if cur and cur_words + w > size:
            chunks.append("\n".join(cur))
            # carry trailing lines totalling <= overlap words
            carry, carry_words = [], 0
            for prev in reversed(cur):
                pw = len(prev.split())
                if carry_words + pw > overlap:
                    break
                carry.insert(0, prev)
                carry_words += pw
            cur, cur_words = carry, carry_words
        cur.append(ln)
        cur_words += w
    if cur:  # always holds at least one new line after the last emit
        chunks.append("\n".join(cur))
    return chunks


def chunk_page(page: dict, meta: dict, strategy: str, size: int = 0, overlap: int = 0) -> list[Chunk]:
    tag = strategy_tag(strategy, size, overlap)
    text = page["text"]
    if len(text.split()) < 5:  # blank/cover pages carry nothing retrievable
        return []
    texts = [text] if strategy == "page" else window_texts(text, size, overlap)
    doc, p = page["doc_id"], page["page_index"]
    return [
        Chunk(
            chunk_id=f"{doc}:p{p:04d}:c{i:02d}",
            doc_id=doc,
            source=page["source"],
            page_index=p,
            chunk_index=i,
            text=t,
            n_words=len(t.split()),
            strategy=tag,
            company=meta.get("company", ""),
            doc_type=meta.get("doc_type", ""),
            doc_period=meta.get("doc_period"),
        )
        for i, t in enumerate(texts)
    ]


def chunk_corpus(
    data_dir: Path, source: str, strategy: str, size: int = 0, overlap: int = 0, run_id: str | None = None
) -> tuple[Path, int]:
    """Chunk every parsed document of a source into one JSONL file, plus a lineage sidecar.

    {tag}.lineage.json lists, for every input document, the parsed-pages file
    checksum and the raw source checksum, so any chunk traces back to the exact
    downloaded bytes and the run that produced each stage.
    """
    pages_dir = data_dir / "processed" / "pages" / source
    tag = strategy_tag(strategy, size, overlap)
    out = data_dir / "processed" / "chunks" / source / f"{tag}.jsonl"
    lines, n, inputs = [], 0, []
    for meta_path in sorted(pages_dir.glob("*.meta.json")):
        meta = json.loads(meta_path.read_text())
        pages_path = pages_dir / f"{meta['doc_id']}.jsonl"
        pages_bytes = pages_path.read_bytes()
        inputs.append({
            "doc_id": meta["doc_id"],
            "pages_sha256": hashlib.sha256(pages_bytes).hexdigest(),
            "source_sha256": meta["source_sha256"],
            "extractor": meta["extractor"],
            "parse_run_id": meta.get("run_id"),
        })
        with pages_path.open() as fh:
            for line in fh:
                for c in chunk_page(json.loads(line), meta, strategy, size, overlap):
                    lines.append(json.dumps(c.to_dict(), ensure_ascii=False))
                    n += 1
    body = ("\n".join(lines) + "\n").encode("utf-8")
    atomic_write(out, body)
    lineage = {
        "output": out.name,
        "output_sha256": hashlib.sha256(body).hexdigest(),
        "chunks": n,
        "strategy": strategy, "size": size, "overlap": overlap, "tag": tag,
        "run_id": run_id,
        "created_at": utc_now(),
        "inputs": inputs,
    }
    atomic_write(out.with_name(f"{tag}.lineage.json"), json.dumps(lineage, indent=1).encode())
    return out, n
