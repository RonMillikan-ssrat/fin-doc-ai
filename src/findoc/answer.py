"""Answer questions from retrieved chunks, with citations, and audit every answer.

Flow:  question -> query understanding (filters) -> retrieve top k chunks
       -> prompt with numbered sources [S1]..[Sk] -> LLM -> parse -> validate
       citations -> hash-chained record in data/audit/answers.jsonl

Grounding rules given to the model (PROMPT_VERSION identifies the exact text):
- answer only from the sources; cite every claim as [S#]
- if the sources do not contain the answer, say so (insufficient = true)
  rather than guessing: a confident wrong number is the worst outcome in finance

Output is requested as JSON; small local models often break JSON, so parsing
falls back to [S#] markers in free text and records which path was used.
Citations are resolved to chunk_id / doc / page. A citation to a source number
that was not provided is kept but flagged invalid.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .audit import AuditLog
from .llm import LLM, LLMResponse
from .query import QueryUnderstanding
from .retrieve import Filter, Hit
from .storage import utc_now

PROMPT_VERSION = "answer-v2"  # v2: length limit + plain text (v1 answers ran past max_tokens)

SYSTEM_PROMPT = """You answer questions about company financial filings using ONLY the numbered sources provided.

Rules:
1. Use only facts stated in the sources. Do not use outside knowledge.
2. Cite every factual claim with its source number in square brackets, e.g. [S2]. Cite the specific source that contains the figure.
3. Give numbers exactly as the sources state them, with units (e.g. "$1,577 million"). If you compute something (a ratio, a change), show the inputs with their citations and the result.
4. If the sources do not contain enough information to answer, set "insufficient" to true and say briefly what is missing. Do not guess.
5. Keep the answer under 150 words, in plain sentences. No markdown: no headings, bold text or bullet lists.

Respond with a single JSON object and nothing else:
{"answer": "<answer text with [S#] citations>", "citations": ["S1", ...], "insufficient": false}"""

_CITE = re.compile(r"\[S(\d+)\]")
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)
_PARTIAL = re.compile(r'\s*\{\s*"answer"\s*:\s*"((?:[^"\\]|\\.)*)', re.S)


def prompt_sha() -> str:
    return hashlib.sha256((PROMPT_VERSION + "\n" + SYSTEM_PROMPT).encode()).hexdigest()[:16]


def build_user_prompt(question: str, hits: list[Hit], max_chars: int = 6000) -> str:
    """Sources are labelled S1..Sk in rank order; each is truncated to max_chars."""
    parts = []
    for i, h in enumerate(hits, 1):
        text = h.text if len(h.text) <= max_chars else h.text[:max_chars] + " [...]"
        parts.append(f"[S{i}] {h.doc_id}, page {h.page_index + 1}\n{text}")
    return "Sources:\n\n" + "\n\n---\n\n".join(parts) + f"\n\nQuestion: {question}"


@dataclass
class Citation:
    label: str
    valid: bool
    chunk_id: str | None = None
    doc_id: str | None = None
    page_index: int | None = None


@dataclass
class Answer:
    question: str
    answer: str
    insufficient: bool
    citations: list[Citation]
    parse_mode: str                # "json" | "json-truncated" | "text-fallback"
    sources: list[dict]            # what the model was shown: rank, chunk_id, doc, page, score
    filters: dict
    retriever_index_id: str
    llm: dict
    prompt_version: str = PROMPT_VERSION
    prompt_sha: str = field(default_factory=prompt_sha)
    request_id: str = ""
    latency_ms: float = 0.0
    truncated: bool = False        # the model hit max_tokens; the answer is incomplete

    @property
    def valid_citations(self) -> list[Citation]:
        return [c for c in self.citations if c.valid]

    def to_dict(self) -> dict:
        return asdict(self)


def parse_response(text: str) -> tuple[str, list[str], bool, str]:
    """Return (answer_text, citation_labels, insufficient, parse_mode)."""
    cleaned = _FENCE.sub("", text.strip())
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(cleaned[start:end + 1])
            ans = str(obj.get("answer", ""))
            labels = [str(c).strip("[] ") for c in obj.get("citations") or []]
            labels += [f"S{n}" for n in _CITE.findall(ans)]  # citations written inline count too
            return ans, list(dict.fromkeys(labels)), bool(obj.get("insufficient", False)), "json"
        except (json.JSONDecodeError, AttributeError):
            pass
    m = _PARTIAL.match(cleaned)
    if m:  # JSON cut off by max_tokens: recover the answer text written so far
        try:
            ans = json.loads('"' + m.group(1).rstrip("\\") + '"')
        except json.JSONDecodeError:
            ans = m.group(1)
        labels = list(dict.fromkeys(f"S{n}" for n in _CITE.findall(ans)))
        return ans, labels, False, "json-truncated"
    labels = list(dict.fromkeys(f"S{n}" for n in _CITE.findall(text)))
    insufficient = bool(re.search(r"insufficient|not (?:enough|contain)|cannot (?:be )?(?:answer|determine)",
                                  text, re.I)) and not labels
    return text.strip(), labels, insufficient, "text-fallback"


def resolve_citations(labels: list[str], hits: list[Hit]) -> list[Citation]:
    out = []
    for lab in labels:
        m = re.fullmatch(r"S(\d+)", lab)
        n = int(m.group(1)) if m else 0
        if 1 <= n <= len(hits):
            h = hits[n - 1]
            out.append(Citation(lab, True, h.chunk_id, h.doc_id, h.page_index))
        else:
            out.append(Citation(lab, False))
    return out


def answer_question(
    question: str, retriever, llm: LLM, k: int = 5, qu: QueryUnderstanding | None = None,
    f: Filter | None = None,
) -> tuple[Answer, LLMResponse]:
    """Retrieve, prompt, parse. Filters come from `f`, else from query understanding."""
    t0 = time.monotonic()
    if f is None:
        f = qu.parse(question, soft_period=True).to_filter() if qu else Filter()
    hits = retriever.search(question, k, f)
    resp = llm.complete(SYSTEM_PROMPT, build_user_prompt(question, hits))
    text, labels, insufficient, mode = parse_response(resp.text)
    ans = Answer(
        question=question, answer=text, insufficient=insufficient,
        citations=resolve_citations(labels, hits), parse_mode=mode,
        sources=[{"rank": h.rank, "chunk_id": h.chunk_id, "doc_id": h.doc_id,
                  "page_index": h.page_index, "score": h.score} for h in hits],
        filters=f.to_dict(), retriever_index_id=retriever.index_id, llm=llm.describe(),
        latency_ms=round((time.monotonic() - t0) * 1000, 1),
        truncated=resp.stop_reason in ("max_tokens", "length"),
    )
    return ans, resp


def audit_answer(data_dir: Path, ans: Answer, resp: LLMResponse, user: str, request_id: str) -> dict:
    """Hash-chained record of exactly what was asked, shown, and returned.

    The raw model output is stored verbatim: the hosted API cannot pin sampling,
    so a re-run is not guaranteed to reproduce it, and the record must.
    """
    ans.request_id = request_id
    return AuditLog(data_dir / "audit" / "answers.jsonl").append({
        "type": "answer",
        "request_id": request_id,
        "user": user,
        "at": utc_now(),
        "question": ans.question,
        "filters": ans.filters,
        "retriever_index_id": ans.retriever_index_id,
        "sources": ans.sources,
        "prompt_version": ans.prompt_version,
        "prompt_sha": ans.prompt_sha,
        "llm": ans.llm,
        "llm_model_reported": resp.model,
        "llm_request_id": resp.request_id,
        "raw_output": resp.text,
        "answer": ans.answer,
        "citations": [asdict(c) for c in ans.citations],
        "insufficient": ans.insufficient,
        "parse_mode": ans.parse_mode,
        "truncated": ans.truncated,
        "usage": {"input_tokens": resp.input_tokens, "output_tokens": resp.output_tokens},
        "latency_ms": ans.latency_ms,
        "stop_reason": resp.stop_reason,
    })
