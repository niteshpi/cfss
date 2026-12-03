import pytest

from src.measure import load_protocol, percentiles, rep_counts


def test_protocol_loads():
    p = load_protocol()
    assert p.gpu == "rtx4000ada"
    assert p.max_reps == 50 and p.min_reps == 5 and p.max_warmup == 10
    assert p.atol == p.rtol == 1e-2


def test_rep_counts_respect_budget_and_caps():
    p = load_protocol()
    assert rep_counts(0.01, p) == (10, 50)      # fast kernel: capped by count
    assert rep_counts(100.0, p) == (1, 5)       # slow kernel: budget, but at least 5 timed
    w, r = rep_counts(5.0, p)                   # 25 ms warmup / 150 ms timed budget
    assert (w, r) == (5, 30)


def test_percentiles():
    q = percentiles([float(x) for x in range(1, 11)])
    assert q["median_ms"] == pytest.approx(5.5)
    assert q["p10_ms"] == pytest.approx(1.9)
    assert q["p90_ms"] == pytest.approx(9.1)
    assert percentiles([2.0]) == {"p10_ms": 2.0, "median_ms": 2.0, "p90_ms": 2.0}
