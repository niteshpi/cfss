"""Static verifier for Triton GEMM schedules (cascade stage 0).

Each rule looks only at the config, the target GPU and (optionally) the shape,
so it runs in microseconds with no compile. Findings are either errors (the
config is rejected) or warnings (kept, but flagged). In the measurement sweep
the verdict is logged and the config is compiled anyway, so every rule's false
rejects and misses can be counted against real compile and launch outcomes (H4).

Rules
  R1 shared memory: estimated shared memory exceeds the per-block limit
  R2 threads:       num_warps * 32 exceeds the per-block thread limit
  R3 accumulator:   fp32 accumulator registers per thread exceed a budget
  R4 dot tile:      a tl.dot dimension is below 16
  R5 tile oversize: a tile dimension is far larger than the problem (warning)
"""

from __future__ import annotations

import re
from dataclasses import dataclass

ERROR = "error"
WARNING = "warning"


@dataclass(frozen=True)
class GpuSpec:
    name: str
    arch: int                   # compute capability, e.g. 80 for sm_80
    max_smem_per_block: int     # bytes, opt-in maximum (what Triton checks at launch)
    max_threads_per_block: int = 1024
    max_regs_per_thread: int = 255


# Per-block shared memory limits from the CUDA programming guide
# (compute capability table, "maximum shared memory per thread block").
GPUS = {
    "a100": GpuSpec("a100", 80, 166_912),
    "h100": GpuSpec("h100", 90, 232_448),
    "rtxa4500": GpuSpec("rtxa4500", 86, 101_376),
    "rtx4000ada": GpuSpec("rtx4000ada", 89, 101_376),
    "rtx3060": GpuSpec("rtx3060", 86, 101_376),
}


@dataclass(frozen=True)
class Finding:
    rule: str
    severity: str
    message: str


@dataclass(frozen=True)
class Thresholds:
    # R3: fp32 accumulator registers per thread. Calibrated on all 1,440 sm_80
    # compiles: every config above 128 spills (240 of 240, so no false rejects);
    # at 128, 128 of 216 spill, so it is only a warning.
    acc_warning: int = 64
    acc_error: int = 128
    # R5: warn when a tile dimension is at least this many times the padded problem dimension.
    oversize_factor: int = 2


def pipelined(variant: str) -> bool:
    """Whether Triton can software-pipeline the loads for this shape variant.

    Pipelining needs async copies, which need the row strides of A (= K) and
    B (= N) to be divisible by 16. M only affects masks.
    """
    if variant == "aligned":
        return True
    m = re.fullmatch(r"m([01])_n([01])_k([01])", variant)
    if not m:
        raise ValueError(f"bad variant {variant!r}")
    return m.group(2) == "1" and m.group(3) == "1"


def estimate_smem(cfg, variant: str = "aligned", elem_bytes: int = 2) -> int:
    """Shared memory Triton allocates for this config, in bytes.

    Pipelined: (num_stages - 1) buffers of the A and B tiles. Unpipelined: one
    buffer of the A and B tiles, or the fp16 output tile used for the epilogue
    layout conversion, whichever is larger.

    Pipelined case checked against Triton 3.9 metadata.shared for all 1,440
    aligned configs on sm_80: exact for 1,424; the other 16 also use an epilogue
    buffer and are underestimated, but none sits near a GPU limit. Unpipelined
    case checked on an RTX 4000 Ada (e.g. 16x32x32 needs 3,072 B, not the
    1,024 B of the output tile alone).
    """
    ab_tiles = (cfg.BLOCK_M * cfg.BLOCK_K + cfg.BLOCK_K * cfg.BLOCK_N) * elem_bytes
    if not pipelined(variant):
        return max(ab_tiles, cfg.BLOCK_M * cfg.BLOCK_N * elem_bytes)
    return (cfg.num_stages - 1) * ab_tiles


def acc_regs_per_thread(cfg) -> float:
    return cfg.BLOCK_M * cfg.BLOCK_N / (cfg.num_warps * 32)


def verify(cfg, gpu: GpuSpec | str = "rtx4000ada", shape=None, variant: str | None = None,
           th: Thresholds = Thresholds()) -> list[Finding]:
    """Check one config. `shape` (a src.shapes.Shape) enables R5 and sets the variant."""
    gpu = GPUS[gpu] if isinstance(gpu, str) else gpu
    if variant is None:
        variant = shape.variant if shape is not None else "aligned"
    out: list[Finding] = []

    smem = estimate_smem(cfg, variant)
    if smem > gpu.max_smem_per_block:
        out.append(Finding("R1", ERROR, f"shared memory {smem} B > {gpu.max_smem_per_block} B on {gpu.name}"))

    threads = cfg.num_warps * 32
    if threads > gpu.max_threads_per_block:
        out.append(Finding("R2", ERROR, f"{threads} threads > {gpu.max_threads_per_block}"))

    acc = acc_regs_per_thread(cfg)
    if acc > th.acc_error:
        out.append(Finding("R3", ERROR, f"accumulator needs {acc:.0f} regs/thread > {th.acc_error}"))
    elif acc > th.acc_warning:
        out.append(Finding("R3", WARNING, f"accumulator needs {acc:.0f} regs/thread > {th.acc_warning}"))

    small = [n for n in ("BLOCK_M", "BLOCK_N", "BLOCK_K") if getattr(cfg, n) < 16]
    if small:
        out.append(Finding("R4", ERROR, f"tl.dot needs tiles >= 16, got {', '.join(small)} < 16"))

    if shape is not None:
        big = [f"{n}={getattr(cfg, n)} vs {d}={getattr(shape, d)}"
               for n, d in (("BLOCK_M", "M"), ("BLOCK_N", "N"), ("BLOCK_K", "K"))
               if getattr(cfg, n) >= th.oversize_factor * _pad16(getattr(shape, d))]
        if big:
            out.append(Finding("R5", WARNING, "tile much larger than problem: " + "; ".join(big)))
    return out


def rejected(findings: list[Finding]) -> bool:
    return any(f.severity == ERROR for f in findings)


def _pad16(x: int) -> int:
    return -(-x // 16) * 16
