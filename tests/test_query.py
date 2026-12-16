import pytest

from findoc.query import QueryUnderstanding

COMPANIES = ["3M", "AES Corporation", "Block", "Coca-Cola", "Johnson & Johnson", "American Express", "Costco"]
ALIASES = {"Johnson & Johnson": ["JnJ", "J&J"], "American Express": ["AMEX"], "Coca-Cola": ["KO"],
           "Costco": ["COST"]}


@pytest.fixture
def qu():
    return QueryUnderstanding(COMPANIES, ALIASES)


@pytest.mark.parametrize("q, company", [
    ("What is the FY2018 capex for 3M?", "3M"),
    ("ROA for Coca Cola in FY2017", "Coca-Cola"),          # punctuation-insensitive
    ("What is Coca-Cola's margin?", "Coca-Cola"),
    ("Are JnJ's FY2022 financials high growth?", "Johnson & Johnson"),
    ("Did J&J raise guidance?", "Johnson & Johnson"),
    ("Does AMEX have an improving margin?", "American Express"),
    ("What was AES revenue?", "AES Corporation"),          # corporate suffix stripped
    ("Block's net revenue in 2022", "Block"),
])
def test_company_detection(qu, q, company):
    assert qu.parse(q).companies == [company]


@pytest.mark.parametrize("q", [
    "Which segment is a building block of growth?",        # lowercase common word
    "What drove the cost of goods sold?",                   # 'cost' is not COST
    "Did the company keep it OK?",                          # 'OK' is not 'KO'
    "Show 13M units sold",                                  # '3M' inside another token
])
def test_no_false_positives(qu, q):
    assert qu.parse(q).companies == []


def test_period_uses_latest_year(qu):
    u = qu.parse("Was there a drop in cash between FY 2023 and Q2 of FY2024 for 3M?")
    assert u.years == [2023, 2024] and u.period == 2024


def test_no_year_no_period_filter(qu):
    f = qu.parse("Is 3M capital intensive?").to_filter()
    assert f.companies == ["3M"] and f.max_period is None and f.min_period is None


def test_to_filter_exact_period_and_company_only_mode(qu):
    u = qu.parse("3M FY2018 capex")
    assert (u.to_filter().min_period, u.to_filter().max_period) == (2018, 2018)
    assert u.to_filter(use_period=False).max_period is None


def test_multiple_companies(qu):
    assert set(qu.parse("Compare 3M and AMEX margins").companies) == {"3M", "American Express"}


def test_aliases_for_unknown_company_rejected():
    with pytest.raises(ValueError, match="not in the index"):
        QueryUnderstanding(["3M"], {"Nonexistent Co": ["NX"]})
