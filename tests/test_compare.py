import pytest

from findoc.eval.compare import compare, sign_test_p


def r(qid, rank):
    return {"id": qid, "first_rank": rank}


def test_sign_test_known_values():
    assert sign_test_p(0, 0) == 1.0
    assert sign_test_p(5, 5) == 1.0
    assert sign_test_p(6, 0) == pytest.approx(2 / 64)      # 0.03125
    assert sign_test_p(5, 0) == pytest.approx(2 / 32)      # 0.0625: 5-0 is not enough
    assert sign_test_p(0, 6) == sign_test_p(6, 0)          # two-sided


def test_compare_counts_wins_losses_ties():
    a = [r("q1", 1), r("q2", None), r("q3", 8), r("q4", None)]
    b = [r("q1", 2), r("q2", 3), r("q3", None), r("q4", None)]
    c = compare(a, b, k=5)
    assert (c.wins, c.losses, c.ties) == (1, 0, 3)   # q2 won; q3 miss either way at k=5
    assert c.won == ["q2"]
    c10 = compare(a, b, k=10)
    assert (c10.wins, c10.losses) == (1, 1) and c10.lost == ["q3"]


def test_compare_rejects_mismatched_sets():
    with pytest.raises(ValueError):
        compare([r("q1", 1)], [r("q2", 1)], 5)
