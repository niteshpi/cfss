from mlir.verify import (ERROR, GPUS, WARNING, Thresholds, acc_regs_per_thread,
                         estimate_smem, pipelined, rejected, verify)
from src.shapes import Shape
from src.space import Config, enumerate_configs


def rules(findings, severity=None):
    return {f.rule for f in findings if severity is None or f.severity == severity}


def test_smem_estimate_matches_triton_examples():
    # Values read from Triton's metadata.shared (sm_80, aligned, fp16).
    assert estimate_smem(Config(128, 128, 64, 4, 3, 8)) == 65_536
    assert estimate_smem(Config(128, 128, 64, 4, 4, 8)) == 98_304
    assert estimate_smem(Config(128, 256, 64, 8, 4, 8)) == 147_456
    assert estimate_smem(Config(64, 64, 32, 4, 2, 1)) == 8_192
    assert estimate_smem(Config(128, 128, 64, 4, 3, 8), "m0_n0_k0") == 32_768  # one A+B buffer


def test_pipelining_depends_on_n_and_k_only():
    assert pipelined("aligned")
    assert pipelined("m0_n1_k1")
    assert not pipelined("m1_n0_k1")
    assert not pipelined("m1_n1_k0")


def test_r1_depends_on_gpu():
    cfg = Config(128, 256, 64, 8, 4, 8)  # 147,456 B
    assert "R1" not in rules(verify(cfg, "a100"))
    assert "R1" in rules(verify(cfg, "rtxa4500"), ERROR)


def test_r1_unpipelined_variant_needs_less_smem():
    cfg = Config(128, 256, 64, 8, 4, 8)
    assert "R1" not in rules(verify(cfg, "rtxa4500", variant="m0_n0_k0"))


def test_r2_never_fires_in_our_space():
    assert not any("R2" in rules(verify(c, "a100")) for c in enumerate_configs())


def test_r3_accumulator_budget():
    assert acc_regs_per_thread(Config(256, 256, 32, 2, 2, 1)) == 1024
    assert "R3" in rules(verify(Config(256, 256, 32, 2, 2, 1)), ERROR)
    assert "R3" in rules(verify(Config(128, 128, 32, 4, 2, 1)), WARNING)
    assert "R3" not in rules(verify(Config(64, 64, 32, 4, 2, 1)))
    loose = Thresholds(acc_warning=2000, acc_error=4000)
    assert "R3" not in rules(verify(Config(256, 256, 32, 2, 2, 1), th=loose))


def test_r5_oversize_is_warning_only():
    decode = Shape("d", 8, 4096, 4096, "skinny_decode", "test")
    found = verify(Config(256, 64, 32, 4, 2, 1), "a100", shape=decode)
    assert "R5" in rules(found, WARNING)
    assert not rejected([f for f in found if f.rule == "R5"])


def test_some_configs_pass_on_every_gpu():
    for gpu in GPUS:
        assert any(not rejected(verify(c, gpu)) for c in enumerate_configs())


def test_smem_estimate_ignores_epilogue_when_pipelined():
    # Triton reports 12,288 B here; the output tile (16,384 B) is not allocated.
    assert estimate_smem(Config(64, 128, 32, 2, 2, 1)) == 12_288


def test_smem_estimate_unpipelined_matches_gpu():
    # Read on an RTX 4000 Ada (Triton 3.9) for a 999x999x999 shape.
    assert estimate_smem(Config(16, 32, 32, 2, 2, 1), "m0_n0_k0") == 3_072
    assert estimate_smem(Config(64, 64, 32, 4, 2, 1), "m0_n0_k0") == 8_192
    # Only the largest tiles exceed the Ada limit when unpipelined.
    assert estimate_smem(Config(256, 256, 128, 4, 2, 1), "m0_n0_k0") > GPUS["rtx4000ada"].max_smem_per_block
    assert estimate_smem(Config(256, 256, 64, 4, 2, 1), "m0_n0_k0") <= GPUS["rtx4000ada"].max_smem_per_block
