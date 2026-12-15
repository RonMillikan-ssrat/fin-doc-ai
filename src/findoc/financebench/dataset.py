"""FinanceBench open-source sample -> our golden-set schema.

Source: github.com/patronus-ai/financebench (CC-BY-NC-4.0), pinned to a commit.
- data/financebench_open_source.jsonl          150 questions
- data/financebench_document_information.jsonl 361 documents (metadata)
- pdfs/{doc_name}.pdf                          source PDFs

Facts checked against the data (Dec 2026):
- evidence_page_num is a ZERO-based page index into the PDF: for all 189
  evidence entries, the stored page text best matches pdf.pages[n]
  (see validate.py / `findoc validate-golden`).
- 39 of the 84 PDFs are AES-encrypted with an empty user password; pypdf
  reads them only with the `cryptography` package (pypdf[crypto]).
- A question can cite several evidence pages, possibly in different documents.
- The 150 questions reference 84 distinct documents from 32 companies.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

QUESTIONS_FILE = "financebench_open_source.jsonl"
DOCINFO_FILE = "financebench_document_information.jsonl"
RAW_URL = "https://raw.githubusercontent.com/patronus-ai/financebench/{ref}/{path}"


def data_url(ref: str, filename: str) -> str:
    return RAW_URL.format(ref=ref, path=f"data/{filename}")


def pdf_url(ref: str, doc_name: str) -> str:
    return RAW_URL.format(ref=ref, path=f"pdfs/{doc_name}.pdf")


@dataclass(frozen=True)
class Evidence:
    doc_name: str
    page_index: int  # zero-based
    text: str


@dataclass
class GoldenItem:
    id: str
    source: str
    company: str
    doc_name: str  # primary document named on the question
    question: str
    answer: str
    question_type: str
    reasoning: str  # "" when FinanceBench leaves it null
    justification: str
    evidence: list[Evidence]
    usable: bool = True  # all evidence documents present locally
    missing_docs: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def parse_jsonl(data: bytes) -> list[dict]:
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]


def to_golden(row: dict) -> GoldenItem:
    evidence = []
    for e in row.get("evidence") or []:
        page = e["evidence_page_num"]
        if not isinstance(page, int) or page < 0:
            raise ValueError(f"{row['financebench_id']}: bad evidence_page_num {page!r}")
        evidence.append(Evidence(e["doc_name"], page, e.get("evidence_text", "")))
    if not evidence:
        raise ValueError(f"{row['financebench_id']}: no evidence")
    return GoldenItem(
        id=row["financebench_id"],
        source="financebench",
        company=row["company"],
        doc_name=row["doc_name"],
        question=row["question"],
        answer=row["answer"],
        question_type=row.get("question_type") or "",
        reasoning=row.get("question_reasoning") or "",
        justification=row.get("justification") or "",
        evidence=evidence,
    )


def referenced_docs(items: list[GoldenItem]) -> list[str]:
    """Every document any question needs: its own doc plus all evidence docs."""
    names = set()
    for it in items:
        names.add(it.doc_name)
        names.update(e.doc_name for e in it.evidence)
    return sorted(names)


def mark_usable(items: list[GoldenItem], available: set[str]) -> None:
    for it in items:
        it.missing_docs = sorted({e.doc_name for e in it.evidence} - available)
        it.usable = not it.missing_docs
