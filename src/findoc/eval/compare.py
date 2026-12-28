"""Paired comparison of two retrieval settings on the same questions.

With 150 questions, one question is 0.0067 of hit@k, so small differences in
the summary table can be noise. A paired comparison looks at each question:
    win   B finds an evidence page within top k, A does not
    loss  A does, B does not
    tie   both or neither
and applies an exact two-sided sign test to wins vs losses (ties carry no
information about which is better). p < 0.05 is the usual bar; with few
discordant questions, even a lopsided split may not reach it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from math import comb
from pathlib import Path


def sign_test_p(wins: int, losses: int) -> float:
    """Exact two-sided binomial test of wins vs losses under p = 0.5."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


@dataclass
class Comparison:
    k: int
    wins: int
    losses: int
    ties: int
    p_value: float
    won: list[str]
    lost: list[str]

    def line(self, a: str, b: str) -> str:
        verdict = "significant" if self.p_value < 0.05 else "not significant"
        return (f"hit@{self.k:<2}  {b} vs {a}: wins {self.wins:3d}  losses {self.losses:3d}  "
                f"ties {self.ties:3d}  sign-test p={self.p_value:.3f} ({verdict})")


def _hit(rec: dict, k: int) -> bool:
    return rec["first_rank"] is not None and rec["first_rank"] <= k


def compare(a: list[dict], b: list[dict], k: int) -> Comparison:
    bmap = {r["id"]: r for r in b}
    if set(bmap) != {r["id"] for r in a}:
        raise ValueError("result sets cover different questions")
    won, lost, ties = [], [], 0
    for ra in a:
        ha, hb = _hit(ra, k), _hit(bmap[ra["id"]], k)
        if hb and not ha:
            won.append(ra["id"])
        elif ha and not hb:
            lost.append(ra["id"])
        else:
            ties += 1
    return Comparison(k, len(won), len(lost), ties, sign_test_p(len(won), len(lost)), won, lost)


def compare_flag(a: list[dict], b: list[dict], good) -> Comparison:
    """Paired comparison on any per-question success test, e.g. answer correctness."""
    bmap = {r["id"]: r for r in b}
    if set(bmap) != {r["id"] for r in a}:
        raise ValueError("result sets cover different questions")
    won, lost, ties = [], [], 0
    for ra in a:
        ga, gb = good(ra), good(bmap[ra["id"]])
        if gb and not ga:
            won.append(ra["id"])
        elif ga and not gb:
            lost.append(ra["id"])
        else:
            ties += 1
    return Comparison(0, len(won), len(lost), ties, sign_test_p(len(won), len(lost)), won, lost)


def load_results(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
