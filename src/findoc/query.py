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


def normalize(s: str) -> str:
    return " " + _NON_ALNUM.sub(" ", s.lower()).strip() + " "


def _case_sensitive(alias: str) -> bool:
    if " " in alias.strip():
        return False
    core = alias.replace("-", "")
    return len(alias) <= 4 or alias.lower() in _COMMON_WORDS or not core.isalnum()


_POSSESSIVE = r"(?:['\u2019]s)?"
# A year mention as written: "FY2018", "FY 2018", "fiscal 2018", "fiscal year 2018", "2018"
_YEAR_MENTION = re.compile(r"(?i)(?<![A-Za-z0-9])(?:FY\s?|fiscal\s+(?:year\s+)?)?(20\d\d)(?![0-9])")
_AS_OF = re.compile(r"(?i)\bas\s+of\s+(?:the\s+end\s+of\s+)?(?:FY\s?|fiscal\s+(?:year\s+)?)?(20\d\d)(?![0-9])")
_FORWARD = re.compile(
    r"(?i)\b(?:forecast\w*|expect\w*|guidance|outlook|anticipat\w*|project(?:ed|ion|ions)?|plan(?:s|ned)?\s+to)\b"
)


def _alias_regex(alias: str, exact: bool) -> re.Pattern:
    """Regex that finds the alias in the original text (so we know its span)."""
    if exact:
        return re.compile(rf"(?<![A-Za-z0-9]){re.escape(alias)}{_POSSESSIVE}(?![A-Za-z0-9])")
    tokens = _NON_ALNUM.sub(" ", alias.lower()).split()
    body = r"[^A-Za-z0-9]+".join(re.escape(t) for t in tokens)
    return re.compile(rf"(?i)(?<![A-Za-z0-9]){body}{_POSSESSIVE}(?![A-Za-z0-9])")


@dataclass
class Understanding:
    query: str = ""
    companies: list[str] = field(default_factory=list)
    period: int | None = None          # the fiscal year the question is about
    min_period: int | None = None      # lower bound when the rule allows earlier filings
    period_rule: str = ""              # "latest", "as-of", "+forward" (for audit/debug)
    matched: list[str] = field(default_factory=list)  # which aliases fired
    years: list[int] = field(default_factory=list)
    company_spans: list[tuple[int, int]] = field(default_factory=list)
    year_spans: list[tuple[int, int]] = field(default_factory=list)

    def to_filter(self, use_company: bool = True, use_period: bool = True) -> Filter:
        f = Filter()
        if use_company and self.companies:
            f.companies = list(self.companies)
        if use_period and self.period is not None:
            f.max_period = self.period
            f.min_period = self.min_period if self.min_period is not None else self.period
        return f

    def residual_query(self, strip_company: bool = True, strip_period: bool = True) -> str:
        """The query with mentions that became filters removed.

        Inside a filtered set every chunk is about that company and year, so those
        words no longer separate relevant pages from irrelevant ones; left in, they
        favour pages that merely repeat them (subsidiary lists, cover pages).
        A mention is only removed if its filter is actually applied.
        """
        spans = []
        if strip_company and self.companies:
            spans += self.company_spans
        if strip_period and self.period is not None:
            spans += self.year_spans
        if not spans:
            return self.query
        keep, pos = [], 0
        for a, b in sorted(spans):
            if a >= pos:
                keep.append(self.query[pos:a])
                pos = b
            else:
                pos = max(pos, b)
        keep.append(self.query[pos:])
        residual = re.sub(r"\s+", " ", " ".join(keep)).strip()
        return residual if re.search(r"[A-Za-z0-9]", residual) else self.query

    def to_dict(self) -> dict:
        return asdict(self)


class QueryUnderstanding:
    def __init__(self, companies: list[str], aliases: dict[str, list[str]] | None = None):
        aliases = aliases or {}
        unknown = set(aliases) - set(companies)
        if unknown:
            raise ValueError(f"aliases for companies not in the index: {sorted(unknown)}")
        self.patterns: list[tuple[str, str, re.Pattern]] = []  # (company, alias, regex)
        for c in companies:
            names = {c, *aliases.get(c, [])}
            words = c.split()
            stripped = [w for w in words if w.lower().strip(".,") not in _SUFFIXES]
            if stripped and len(stripped) < len(words):
                names.add(" ".join(stripped))
            for n in sorted(names):
                self.patterns.append((c, n, _alias_regex(n, _case_sensitive(n))))

    def parse(self, query: str, soft_period: bool = False) -> Understanding:
        """soft_period=False: period = latest year mentioned (experiment 1 rule).
        soft_period=True: "as of FY X" sets the period to X; forward-looking
        wording (forecast, expect, guidance, outlook, ...) also admits the prior
        year's filing, where forecasts for year X are published.
        """
        u = Understanding(query=query)
        for company, alias, rx in self.patterns:
            spans = [m.span() for m in rx.finditer(query)]
            if spans:
                if company not in u.companies:
                    u.companies.append(company)
                u.matched.append(alias)
                u.company_spans += spans
        mentions = list(_YEAR_MENTION.finditer(query))
        u.years = sorted({int(m.group(1)) for m in mentions})
        u.year_spans = [m.span() for m in mentions]
        if not u.years:
            return u
        u.period, u.period_rule = u.years[-1], "latest"
        if soft_period:
            as_of = _AS_OF.search(query)
            if as_of:
                u.period, u.period_rule = int(as_of.group(1)), "as-of"
            if _FORWARD.search(query):
                u.min_period = u.period - 1
                u.period_rule += "+forward"
        return u
