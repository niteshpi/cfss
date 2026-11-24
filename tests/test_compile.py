import pytest

triton = pytest.importorskip("triton")

from mlir.verify import estimate_smem  # noqa: E402
from src.compile import compile_staged  # noqa: E402
from src.space import Config  # noqa: E402

CFG = Config(64, 64, 32, 4, 3, 8)


@pytest.mark.parametrize("variant", ["aligned", "m0_n0_k0"])
def test_full_compile_reports_feedback(variant):
    r = compile_staged(CFG, variant, arch=80)
    assert r.error is None, r.error
    assert set(r.stage_seconds) == {"frontend", "ttir", "ttgir", "llir", "ptx", "cubin"}
    assert r.shared_bytes == estimate_smem(CFG, variant)
    assert r.n_regs is not None and 0 < r.n_regs <= 255
    assert r.spill_store_bytes is not None
    assert "ttg." in r.ttgir


def test_stop_after_ttgir_skips_backend():
    r = compile_staged(CFG, "aligned", arch=80, stop_after="ttgir")
    assert r.error is None
    assert "llir" not in r.stage_seconds and r.n_regs is None
    assert r.ttgir and "async_copy" in r.ttgir  # pipelined loads


def test_unaligned_variant_is_not_pipelined():
    r = compile_staged(CFG, "m0_n0_k0", arch=80, stop_after="ttgir")
    assert "async_copy" not in r.ttgir
