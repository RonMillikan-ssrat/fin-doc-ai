"""Answer evaluation against the FinanceBench golden answers.

Three independent views, because no single automatic metric is trustworthy:

1. Numeric match (deterministic). Numbers are pulled from the gold answer and
   the model answer; years (1900-2100 integers) are ignored. Two numbers match
   if they agree within 1% after allowing a power-of-1000 scale difference
   ("$1,577 million" == "$1.577 billion" == "1577.00"). Scored only when the gold
   answer has 1-2 non-year numbers: longer gold explanations contain incidental
   figures, and matching "any" of them would overstate accuracy.
   Weakness: an answer that pastes a whole table can "match" by accident, so
   each result records how many numbers the answer contains (n_numbers), and
   numeric match should be read together with the judge, not alone.
2. Citation checks (deterministic). Did the model cite at least one source on
   a golden evidence page? Were all its citations to sources it was shown?
   Did retrieval surface an evidence page at all (so a refusal can be judged)?
3. LLM judge (optional, --judge). A model compares the answer with the gold
   answer and returns correct / partially_correct / incorrect. Judges are
   fallible: the verdict and its raw output are kept per question, and the
   judge prompt is versioned, so a human can audit a sample.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass

from ..answer import Answer

JUDGE_PROMPT_VERSION = "judge-v1"
JUDGE_SYSTEM = """You grade answers to financial questions against a reference answer.
Decide whether the candidate answer reaches the same conclusion and, where the reference gives figures, the same figures (allow rounding and unit changes such as millions vs billions).

Verdicts:
- correct: same conclusion and figures
- partially_correct: some key figures or reasoning right, but incomplete or partly wrong
- incorrect: wrong figures or conclusion, or the candidate declined to answer

Respond with a single JSON object and nothing else:
{"verdict": "correct" | "partially_correct" | "incorrect", "reason": "<one sentence>"}"""

_NUM = re.compile(
    r"(?<![\w.])[-\u2212(]?\$?\s?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\s?(%|percent|thousand|million|billion|trillion|bn|mn|[kmb](?![a-z]))?",
    re.I,
)
_SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "mn": 1e6, "m": 1e6,
          "billion": 1e9, "bn": 1e9, "b": 1e9, "trillion": 1e12}


def extract_numbers(text: str) -> list[float]:
    """Numbers in text, scale words applied, years dropped. Percent values stay as-is."""
    out = []
    for m in _NUM.finditer(text or ""):
        whole, frac, unit = m.group(1), m.group(2) or "", (m.group(3) or "").lower()
        v = float(whole.replace(",", "") + frac)
        if not frac and not unit and "," not in whole and 1900 <= v <= 2100:
            continue  # a year, not a figure
        v *= _SCALE.get(unit, 1.0)
        if m.group(0).lstrip().startswith(("-", "\u2212", "(")):
            v = -v
        out.append(v)
    return out


def numbers_match(a: float, b: float, rel_tol: float = 0.01) -> bool:
    if a == b == 0:
        return True
    for s in (-12, -9, -6, -3, 0, 3, 6, 9, 12):  # allow unit differences (millions vs billions)
        bb = b * 10.0**s
        if math.isclose(abs(a), abs(bb), rel_tol=rel_tol) and (a >= 0) == (bb >= 0):
            return True
    return False


def numeric_verdict(gold: str, pred: str) -> str | None:
    """'match' / 'mismatch', or None when the gold answer is not numerically scorable."""
    g = extract_numbers(gold)
    if not 1 <= len(g) <= 2:
        return None
    p = extract_numbers(pred)
    return "match" if all(any(numbers_match(x, y) for y in p) for x in g) else "mismatch"


def judge_prompt(question: str, gold: str, answer: str) -> str:
    return f"Question: {question}\n\nReference answer: {gold}\n\nCandidate answer: {answer}"


_VERDICT = re.compile(r'"verdict"\s*:\s*"(correct|partially_correct|incorrect)"', re.I)


def parse_judge(text: str) -> tuple[str, str]:
    """Verdict from the judge's JSON; if the JSON was cut off after the verdict, recover it."""
    s, e = text.find("{"), text.rfind("}")
    try:
        obj = json.loads(text[s:e + 1])
        v = str(obj.get("verdict", "")).strip().lower()
        if v in ("correct", "partially_correct", "incorrect"):
            return v, str(obj.get("reason", ""))
    except (ValueError, AttributeError):
        pass
    m = _VERDICT.search(text or "")
    if m:
        return m.group(1).lower(), "(reason truncated) " + text[m.end():][:200]
    return "unparsed", text[:200]


@dataclass
class AnswerResult:
    id: str
    question_type: str
    gold: str
    answer: str
    insufficient: bool
    retrieved_evidence: bool     # an evidence page was among the sources shown
    cited_evidence: bool         # a valid citation points to an evidence page
    citations_all_valid: bool
    n_citations: int
    numeric: str | None          # match / mismatch / None (not scorable)
    n_numbers: int = 0           # numbers in the answer; large values flag table dumps
    judge: str | None = None
    judge_reason: str | None = None
    judge_raw: str | None = None          # verbatim judge output, for audit and human review
    judge_stop_reason: str | None = None  # "max_tokens" explains truncated or empty verdicts
    judge_content_types: list | None = None
    judge_input_tokens: int | None = None
    judge_output_tokens: int | None = None
    parse_mode: str = ""
    truncated: bool = False
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: float = 0.0
    request_id: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def score_answer(item: dict, ans: Answer, usage: tuple[int | None, int | None] = (None, None)) -> AnswerResult:
    evidence = {(e["doc_name"], e["page_index"]) for e in item["evidence"]}
    shown = {(s["doc_id"], s["page_index"]) for s in ans.sources}
    cited = {(c.doc_id, c.page_index) for c in ans.valid_citations}
    return AnswerResult(
        id=item["id"], question_type=item.get("question_type", ""), gold=item["answer"],
        answer=ans.answer, insufficient=ans.insufficient,
        retrieved_evidence=bool(evidence & shown), cited_evidence=bool(evidence & cited),
        citations_all_valid=all(c.valid for c in ans.citations), n_citations=len(ans.citations),
        numeric=None if ans.insufficient else numeric_verdict(item["answer"], ans.answer),
        n_numbers=len(extract_numbers(ans.answer)),
        parse_mode=ans.parse_mode, truncated=ans.truncated, input_tokens=usage[0], output_tokens=usage[1],
        latency_ms=ans.latency_ms, request_id=ans.request_id,
    )


def summarize_answers(results: list[AnswerResult]) -> dict:
    n = len(results)
    if not n:
        return {"questions": 0}
    ret = [r for r in results if r.retrieved_evidence]
    noret = [r for r in results if not r.retrieved_evidence]
    num = [r for r in results if r.numeric is not None]
    out = {
        "questions": n,
        "answered": sum(not r.insufficient for r in results),
        "insufficient": sum(r.insufficient for r in results),
        "retrieved_evidence": len(ret),
        # refusing when retrieval missed is correct behaviour; refusing when it hit is a miss
        "insufficient_when_evidence_retrieved": sum(r.insufficient for r in ret),
        "insufficient_when_evidence_missing": sum(r.insufficient for r in noret),
        "cited_evidence": sum(r.cited_evidence for r in results),
        "cited_evidence_rate_when_retrieved": round(sum(r.cited_evidence for r in ret) / len(ret), 4) if ret else None,
        "invalid_citation_answers": sum(not r.citations_all_valid for r in results),
        "uncited_answers": sum(r.n_citations == 0 and not r.insufficient for r in results),
        "numeric_scorable": len(num),
        "numeric_match": sum(r.numeric == "match" for r in num),
        "numeric_match_rate": round(sum(r.numeric == "match" for r in num) / len(num), 4) if num else None,
        "parse_fallbacks": sum(r.parse_mode != "json" for r in results),
        "truncated": sum(r.truncated for r in results),
        "median_numbers_per_answer": sorted(r.n_numbers for r in results)[n // 2],
        "numeric_match_with_over_10_numbers": sum(r.numeric == "match" and r.n_numbers > 10 for r in num),
        "input_tokens": sum(r.input_tokens or 0 for r in results),
        "output_tokens": sum(r.output_tokens or 0 for r in results),
        "median_latency_ms": sorted(r.latency_ms for r in results)[n // 2],
    }
    judged = [r for r in results if r.judge]
    if judged:
        c = Counter(r.judge for r in judged)
        ans = [r for r in judged if not r.insufficient]
        ca = Counter(r.judge for r in ans)
        ev = [r for r in ans if r.retrieved_evidence]
        out["judge"] = dict(c) | {"correct_rate": round(c["correct"] / len(judged), 4)}
        # selective answering: coverage and accuracy among answered questions
        out["selective"] = {
            "coverage": round(len(ans) / n, 4),
            "answered_correct_rate": round(ca["correct"] / len(ans), 4) if ans else None,
            "answered_incorrect_rate": round(ca["incorrect"] / len(ans), 4) if ans else None,
            "answered_with_evidence_correct_rate":
                round(sum(r.judge == "correct" for r in ev) / len(ev), 4) if ev else None,
            "refusals_judged_correct": sum(r.judge == "correct" and r.insufficient for r in judged),
        }
        out["judge_unparsed"] = c.get("unparsed", 0)
        out["judge_hit_max_tokens"] = sum(r.judge_stop_reason == "max_tokens" for r in judged)
        out["judge_input_tokens"] = sum(r.judge_input_tokens or 0 for r in judged)
        out["judge_output_tokens"] = sum(r.judge_output_tokens or 0 for r in judged)
    return out


# ---------------- human spot check of the judge ----------------

SAMPLE_FIELDS = ["id", "question", "gold", "answer", "insufficient", "judge", "judge_reason",
                 "human_verdict", "human_notes"]
VERDICTS = ("correct", "partially_correct", "incorrect")


def judge_sample(results: list[dict], n: int, seed: int = 0) -> list[dict]:
    """Stratified sample: each judge verdict represented in proportion, at least one each.

    Deterministic for a given seed, so the sample itself is reproducible and auditable.
    """
    import random

    rng = random.Random(seed)
    by = {}
    for r in results:
        if r.get("judge"):
            by.setdefault(r["judge"], []).append(r)
    total = sum(len(v) for v in by.values())
    picked = []
    for verdict in sorted(by):
        group = sorted(by[verdict], key=lambda r: r["id"])
        k = max(1, round(n * len(group) / total)) if total else 0
        picked += rng.sample(group, min(k, len(group)))
    return sorted(picked, key=lambda r: r["id"])


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    """Agreement beyond chance between two raters over the same items."""
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    labels = set(a) | set(b)
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    return 1.0 if pe == 1 else round((po - pe) / (1 - pe), 4)
