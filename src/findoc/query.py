"""Query understanding: turn company and fiscal-year mentions into filters.

Why: BM25 treats "3M" and "FY2018" as ordinary words. Most top-1 misses in the
baseline came from the wrong company (66/150) or the wrong year's filing
(34/150). The index already knows each chunk's company and fiscal period, so
resolving those mentions to metadata filters uses information we have.

Company resolution
- Known companies come from the index's own chunk metadata, so the resolver
  can only produce values that exist in the index.
- Each company matches its official name, the name without corporate
  suffixes ("AES Corporation" -> "AES"), and aliases from config (tickers,
  common nicknames). The alias table is hand-written for all companies; it is
  a stand-in for a real security master (CIK / ticker / LEI reference data).
- Aliases are matched case-insensitively with punctuation ignored
  ("Coca Cola" == "Coca-Cola"), except short or ambiguous single words
  ("3M", "KO", "AMEX", "Block", "J&J"), which must match exactly as written,
  so "block" or "cost" in ordinary text is not a company.

Period resolution
- Four-digit years 2000-2099 ("FY2018", "FY 2018", "2022"). When several are
  mentioned ("FY2021 vs FY2022"), the latest is used: filings report the
  current year with prior-year comparatives, so the latest year's filing
  normally contains both.

If nothing is detected, no filter is applied: a missing filter costs
precision, a wrong filter silently removes the answer.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from .retrieve import Filter

_SUFFIXES = {"corporation", "corp", "inc", "incorporated", "company", "co", "group", "holdings", "plc", "ltd"}
_COMMON_WORDS = {"block", "cost", "target", "gap", "visa", "apple", "ball"}
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_YEAR = re.compile(r"(?<!\d)(20\d\d)(?!\d)")


def normalize(s: str) -> str:
    return " " + _NON_ALNUM.sub(" ", s.lower()).strip() + " "


def _case_sensitive(alias: str) -> bool:
    if " " in alias.strip():
        return False
    core = alias.replace("-", "")
    return len(alias) <= 4 or alias.lower() in _COMMON_WORDS or not core.isalnum()


@dataclass
class Understanding:
    companies: list[str] = field(default_factory=list)
    period: int | None = None
    matched: list[str] = field(default_factory=list)  # which aliases fired, for audit/debug
    years: list[int] = field(default_factory=list)

    def to_filter(self, use_company: bool = True, use_period: bool = True) -> Filter:
        f = Filter()
        if use_company and self.companies:
            f.companies = list(self.companies)
        if use_period and self.period is not None:
            f.min_period = f.max_period = self.period
        return f

    def to_dict(self) -> dict:
        return asdict(self)


class QueryUnderstanding:
    def __init__(self, companies: list[str], aliases: dict[str, list[str]] | None = None):
        aliases = aliases or {}
        unknown = set(aliases) - set(companies)
        if unknown:
            raise ValueError(f"aliases for companies not in the index: {sorted(unknown)}")
        self.patterns: list[tuple[str, str, bool]] = []  # (company, alias, case_sensitive)
        for c in companies:
            names = {c, *aliases.get(c, [])}
            words = c.split()
            stripped = [w for w in words if w.lower().strip(".,") not in _SUFFIXES]
            if stripped and len(stripped) < len(words):
                names.add(" ".join(stripped))
            for n in sorted(names):
                self.patterns.append((c, n, _case_sensitive(n)))

    def parse(self, query: str) -> Understanding:
        u = Understanding()
        norm = normalize(query)
        for company, alias, exact in self.patterns:
            if exact:
                hit = re.search(rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", query)
            else:
                hit = normalize(alias) in norm
            if hit:
                if company not in u.companies:
                    u.companies.append(company)
                u.matched.append(alias)
        u.years = sorted({int(y) for y in _YEAR.findall(query)})
        u.period = u.years[-1] if u.years else None
        return u
