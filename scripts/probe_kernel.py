"""Phase 1a GPU probe: is the kernel correct, and does offline compile match the JIT?

Run on a GPU node (Euler interactive session or the RTX 3060):

    python scripts/probe_kernel.py --out results/processed/probe.json

For a few configs on one aligned and one non-aligned shape it:
  1. checks the output against torch.matmul on fp32 copies (atol = rtol = 1e-2),
  2. reads n_regs, n_spills and metadata.shared from the JIT-compiled kernel,
  3. compiles the same config offline with src.compile and compares shared
     memory and registers (offline compile is what the cascade relies on),
  4. launches a config whose shared memory exceeds the GPU limit and records
     whether Triton refuses it (ground truth for verifier rule R1),
  5. times a stop-after-TTGIR compile against a full compile.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402
import triton  # noqa: E402

from kernels.matmul import matmul  # noqa: E402
from mlir.verify import estimate_smem, rejected, verify  # noqa: E402
from src.compile import compile_staged  # noqa: E402
from src.shapes import Shape  # noqa: E402
from src.space import Config  # noqa: E402

PROBE_CONFIGS = [
    Config(128, 128, 64, 4, 3, 8),
    Config(64, 64, 32, 4, 2, 1),
    Config(128, 256, 64, 8, 4, 8),
    Config(16, 32, 32, 2, 2, 1),
]
PROBE_SHAPES = [Shape("probe_aligned", 512, 512, 512, "probe", "train"),
                Shape("probe_odd", 999, 999, 999, "probe", "train")]
TOO_BIG = Config(256, 256, 128, 8, 5, 8)  # far beyond any GPU's shared memory


def loaded_counts(compiled) -> tuple[int | None, int | None]:
    if getattr(compiled, "n_regs", None) is None and hasattr(compiled, "_init_handles"):
        compiled._init_handles()
    return getattr(compiled, "n_regs", None), getattr(compiled, "n_spills", None)


def probe_one(cfg: Config, shape: Shape, arch: int) -> dict:
    torch.manual_seed(0)
    a = torch.randn(shape.M, shape.K, device="cuda", dtype=torch.float16)
    b = torch.randn(shape.K, shape.N, device="cuda", dtype=torch.float16)
    c, compiled = matmul(a, b, cfg)
    torch.cuda.synchronize()
    ref = a.float() @ b.float()
    ok = torch.allclose(c.float(), ref, atol=1e-2, rtol=1e-2)
    max_err = (c.float() - ref).abs().max().item()
    n_regs, n_spills = loaded_counts(compiled)
    off = compile_staged(cfg, shape.variant, arch)
    return {
        "config": cfg.id, "shape": shape.name, "variant": shape.variant,
        "correct": bool(ok), "max_abs_err": max_err,
        "jit": {"shared": compiled.metadata.shared, "n_regs": n_regs, "n_spills": n_spills,
                "asm_keys": sorted(compiled.asm.keys())},
        "offline": {"shared": off.shared_bytes, "n_regs": off.n_regs,
                    "spill_store_bytes": off.spill_store_bytes, "error": off.error},
        "smem_estimate": estimate_smem(cfg, shape.variant),
        "match_shared": compiled.metadata.shared == off.shared_bytes,
        "match_regs": n_regs == off.n_regs,
    }


def probe_too_big(arch: int, gpu_name: str) -> dict:
    a = torch.randn(512, 512, device="cuda", dtype=torch.float16)
    b = torch.randn(512, 512, device="cuda", dtype=torch.float16)
    try:
        matmul(a, b, TOO_BIG)
        torch.cuda.synchronize()
        launched, err = True, None
    except Exception as e:  # expected: triton OutOfResources
        launched, err = False, f"{type(e).__name__}: {e}"[:300]
    findings = verify(TOO_BIG, gpu_name) if gpu_name else []
    return {"config": TOO_BIG.id, "launched": launched, "error": err,
            "verifier_rejects": rejected(findings) if gpu_name else None}


def stage_timing(arch: int) -> dict:
    cfg = Config(128, 128, 64, 4, 3, 8)
    t0 = time.perf_counter()
    r1 = compile_staged(cfg, "aligned", arch, stop_after="ttgir")
    t_ttgir = time.perf_counter() - t0
    r2 = compile_staged(cfg, "aligned", arch)
    return {"stop_after_ttgir_s": t_ttgir, "ttgir_ok": r1.ttgir is not None and r1.error is None,
            "full_stage_seconds": r2.stage_seconds, "full_total_s": r2.total_seconds}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default=None, help="verifier GPU key, e.g. a100 (see mlir/verify.py)")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "processed" / "probe.json")
    args = ap.parse_args()

    major, minor = torch.cuda.get_device_capability()
    arch = major * 10 + minor
    report = {
        "device": torch.cuda.get_device_name(), "arch": arch,
        "torch": torch.__version__, "triton": triton.__version__, "cuda": torch.version.cuda,
        "runs": [probe_one(c, s, arch) for s in PROBE_SHAPES for c in PROBE_CONFIGS],
        "too_big": probe_too_big(arch, args.gpu),
        "stage_timing": stage_timing(arch),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    for r in report["runs"]:
        print(f"{r['shape']:14s} {r['config']:24s} correct={r['correct']} "
              f"shared jit/offline={r['jit']['shared']}/{r['offline']['shared']} "
              f"regs jit/offline={r['jit']['n_regs']}/{r['offline']['n_regs']} spills={r['jit']['n_spills']}")
    print("too big:", report["too_big"])
    print("stage timing:", report["stage_timing"])
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
