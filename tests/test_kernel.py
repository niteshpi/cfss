import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

from kernels.matmul import matmul  # noqa: E402
from src.space import Config  # noqa: E402

# One shape per family, small enough to run in seconds.
SHAPES = [(512, 512, 512), (128, 4096, 4096), (1216, 2816, 4352), (999, 999, 999), (8, 4096, 4096)]
CONFIGS = [Config(64, 64, 32, 4, 3, 8), Config(128, 128, 64, 4, 3, 8), Config(16, 32, 32, 2, 2, 1)]


@pytest.mark.parametrize("M,N,K", SHAPES)
@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: c.id)
def test_matches_fp32_reference(M, N, K, cfg):
    torch.manual_seed(0)
    a = torch.randn(M, K, device="cuda", dtype=torch.float16)
    b = torch.randn(K, N, device="cuda", dtype=torch.float16)
    c, compiled = matmul(a, b, cfg)
    ref = a.float() @ b.float()
    torch.testing.assert_close(c.float(), ref, atol=1e-2, rtol=1e-2)
    assert compiled.metadata.shared >= 0
    assert "ttgir" in compiled.asm
