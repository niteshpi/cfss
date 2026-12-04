import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from analyze_sweep import noise, performance_audit, report, validity_audit  # noqa: E402


def row(shape, cfg, ms=None, errors=(), launched=True, correct=True, repeat=0):
    r = {"shape": shape, "config": cfg, "split": "train", "repeat": repeat, "launched": launched,
         "verifier": {"rejects": bool(errors), "errors": list(errors), "warnings": []}}
    if launched:
        r.update(correct=correct, timing={"median_ms": ms})
    return r


ROWS = [
    row("s", "a", 1.00),
    row("s", "b", 1.02, errors=["R3"]),            # near-best, rejected by a performance rule
    row("s", "c", None, errors=["R1"], launched=False),
    row("s", "d", None, launched=False),           # a miss
    row("s", "e", 2.0, errors=["R1"]),             # a validity false reject
    {"shape": "s", "config": "cublas", "split": "train", "launched": True, "timing": {"median_ms": 0.9}},
]


def test_validity_audit_counts():
    v = validity_audit([r for r in ROWS if r["config"] != "cublas"])
    assert (v["rejected_failed"], v["rejected_launched"], v["accepted_failed"], v["accepted_launched"]) == (1, 1, 1, 2)
    assert v["catch_rate"] == 0.5


def test_performance_audit_finds_near_best_rejections():
    p = performance_audit([r for r in ROWS if r["config"] != "cublas"])
    assert p["winner_rejected"] == 0
    assert p["near_best_rejected"] == 1 and p["near_best_rejected_by_rule"] == {"R3": 1}


def test_noise_cv():
    rows = [row("s", "a", ms, repeat=i) for i, ms in enumerate([1.0, 1.1, 0.9])]
    n = noise(rows)[0]
    assert n["n"] == 3 and round(n["cv"], 3) == 0.1


def test_report_renders():
    text = report(ROWS, [])
    assert "False-reject rate" in text and "| s | train | a |" in text
