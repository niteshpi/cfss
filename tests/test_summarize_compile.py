import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from summarize_compile import report, summarize_variant  # noqa: E402


def crow(cid, shared, spill=0, error=None):
    st = {s: 0.1 for s in ("frontend", "ttir", "ttgir", "llir", "ptx", "cubin")}
    return {"config_id": cid, "variant": "aligned", "shared_bytes": shared, "spill_store_bytes": spill,
            "stage_seconds": st, "total_seconds": 0.6, "error": error}


def test_r1_and_r3_counts():
    rows = [
        crow("m64_n64_k32_w4_s2_g1", 8_192),                  # estimate exact, fits
        crow("m128_n256_k64_w8_s4_g8", 147_456),              # over the Ada limit, R1 rejects
        crow("m256_n256_k32_w2_s2_g1", 32_768, spill=4096),   # R3 rejects and it spills
        crow("m16_n32_k32_w2_s2_g1", 0, error="boom"),
    ]
    s = summarize_variant(rows)
    assert s["errors"] == 1 and s["smem_exact"] == 3
    assert s["r1"]["rtx4000ada"] == {"over_limit": 1, "false_rejects": 0, "misses": 0}
    assert s["r3"]["rejected"] == 1 and s["r3"]["rejected_that_spill"] == 1 and s["spilling"] == 1
    assert abs(s["to_ttgir_median_s"] - 0.3) < 1e-9


def test_report_renders():
    text = report([summarize_variant([crow("m64_n64_k32_w4_s2_g1", 8_192)])], "rtx4000ada")
    assert "Verifier R1" in text and "| aligned |" in text
