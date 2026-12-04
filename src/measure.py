"""Measure one (shape, config) point on the GPU.

For each point:
  1. the verifier's verdict is logged (the config is launched anyway, so false
     rejects and misses can be counted),
  2. the kernel is launched; a launch Triton refuses (e.g. shared memory over
     the GPU limit) is recorded as a result,
  3. the output is checked against torch.matmul on fp32 copies of the inputs,
  4. the kernel is timed with CUDA events, with the L2 cache flushed before
     every run (outside the timed region). Repetitions are capped by count and
     by a time budget (configs/measure.yaml), so slow configs stay cheap.

Pure helpers (rep_counts, percentiles) import without torch, for tests.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
MEASURE_YAML = REPO / "configs" / "measure.yaml"


@dataclass(frozen=True)
class Protocol:
    gpu: str
    atol: float
    rtol: float
    max_warmup: int
    max_reps: int
    min_reps: int
    warmup_ms: float
    rep_ms: float
    l2_flush_mb: int
    seed: int


def load_protocol(path: Path = MEASURE_YAML) -> Protocol:
    with open(path) as f:
        m = yaml.safe_load(f)
    t = m["timing"]
    return Protocol(
        gpu=m["gpu"], atol=m["correctness"]["atol"], rtol=m["correctness"]["rtol"],
        max_warmup=t["max_warmup"], max_reps=t["max_reps"], min_reps=t["min_reps"],
        warmup_ms=t["warmup_ms"], rep_ms=t["rep_ms"], l2_flush_mb=t["l2_flush_mb"],
        seed=m["inputs"]["seed"],
    )


def rep_counts(est_ms: float, p: Protocol) -> tuple[int, int]:
    """Warmup and timed repetitions for a kernel that takes about est_ms."""
    est_ms = max(est_ms, 1e-3)
    warmup = max(1, min(p.max_warmup, math.ceil(p.warmup_ms / est_ms)))
    reps = max(p.min_reps, min(p.max_reps, math.ceil(p.rep_ms / est_ms)))
    return warmup, reps


def percentiles(xs: list[float]) -> dict[str, float]:
    """p10, median and p90 by linear interpolation."""
    if not xs:
        raise ValueError("no samples")
    s = sorted(xs)

    def q(f: float) -> float:
        k = (len(s) - 1) * f
        lo, hi = math.floor(k), math.ceil(k)
        return s[lo] + (s[hi] - s[lo]) * (k - lo)

    return {"p10_ms": q(0.1), "median_ms": q(0.5), "p90_ms": q(0.9)}


class Inputs:
    """fp16 inputs and the fp32 reference for one shape, made once and reused."""

    def __init__(self, shape, seed: int):
        import torch

        g = torch.Generator(device="cuda").manual_seed(seed)
        self.a = torch.randn(shape.M, shape.K, device="cuda", dtype=torch.float16, generator=g)
        self.b = torch.randn(shape.K, shape.N, device="cuda", dtype=torch.float16, generator=g)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.ref = self.a.float() @ self.b.float()
        self.c = torch.empty(shape.M, shape.N, device="cuda", dtype=torch.float16)


class L2Flush:
    def __init__(self, mb: int):
        import torch

        self.buf = torch.empty(mb * 2**20 // 4, dtype=torch.int32, device="cuda")

    def __call__(self) -> None:
        self.buf.zero_()


def time_fn(fn, flush: L2Flush, p: Protocol) -> dict:
    """Time fn() with CUDA events, flushing L2 before every run."""
    import torch

    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    fn()  # untimed first call, so one-time setup (e.g. cuBLAS init) is not in the estimate
    flush()
    s.record()
    fn()
    e.record()
    torch.cuda.synchronize()
    warmup, reps = rep_counts(s.elapsed_time(e), p)
    for _ in range(warmup):
        flush()
        fn()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    for i in range(reps):
        flush()
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    times = [st.elapsed_time(en) for st, en in zip(starts, ends)]
    return {**percentiles(times), "n_warmup": warmup, "n_reps": reps}


def measure_point(shape, cfg, inputs: Inputs, flush: L2Flush, p: Protocol) -> dict:
    """One row of the dataset for (shape, config)."""
    import torch

    from kernels.matmul import matmul
    from mlir.verify import verify

    findings = verify(cfg, p.gpu, shape=shape)
    row = {
        "shape": shape.name, "M": shape.M, "N": shape.N, "K": shape.K,
        "family": shape.family, "split": shape.split, "variant": shape.variant,
        "config": cfg.id, **cfg.as_dict(), "gpu": p.gpu,
        "verifier": {"rejects": any(f.severity == "error" for f in findings),
                     "errors": [f.rule for f in findings if f.severity == "error"],
                     "warnings": [f.rule for f in findings if f.severity == "warning"]},
    }
    try:
        t0 = time.perf_counter()
        _, compiled = matmul(inputs.a, inputs.b, cfg, c=inputs.c)
        torch.cuda.synchronize()
        row["first_launch_s"] = time.perf_counter() - t0  # includes compile if not cached
    except Exception as e:  # e.g. triton OutOfResources: a launch failure is data
        row.update(launched=False, error=f"{type(e).__name__}: {e}"[:300])
        return row
    if getattr(compiled, "n_regs", None) is None and hasattr(compiled, "_init_handles"):
        compiled._init_handles()
    out = inputs.c.float()
    row.update(
        launched=True, error=None,
        shared=compiled.metadata.shared,
        n_regs=getattr(compiled, "n_regs", None), n_spills=getattr(compiled, "n_spills", None),
        correct=bool(torch.allclose(out, inputs.ref, atol=p.atol, rtol=p.rtol)),
        max_abs_err=(out - inputs.ref).abs().max().item(),
    )
    timing = time_fn(lambda: matmul(inputs.a, inputs.b, cfg, c=inputs.c), flush, p)
    row["timing"] = timing
    row["tflops"] = shape.flops / (timing["median_ms"] * 1e-3) / 1e12
    return row


def measure_cublas(shape, inputs: Inputs, flush: L2Flush, p: Protocol) -> dict:
    """Baseline: torch.matmul (cuBLAS) on the same fp16 inputs, timed the same way."""
    import torch

    timing = time_fn(lambda: torch.matmul(inputs.a, inputs.b, out=inputs.c), flush, p)
    return {
        "shape": shape.name, "M": shape.M, "N": shape.N, "K": shape.K,
        "family": shape.family, "split": shape.split, "variant": shape.variant,
        "config": "cublas", "gpu": p.gpu, "launched": True, "error": None,
        "timing": timing, "tflops": shape.flops / (timing["median_ms"] * 1e-3) / 1e12,
    }
