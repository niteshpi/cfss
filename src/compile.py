"""Stage-by-stage Triton compile for one (config, shape variant), no GPU needed.

Triton lowers a kernel through ttir -> ttgir -> llir -> ptx -> cubin. This
module runs those stages one at a time in order to:

  * time each stage (cascade question C3: which stage earns its cost),
  * stop after any stage (e.g. after TTGIR, for cascade stage 1),
  * read compiler feedback without a GPU: shared memory from Triton's metadata,
    registers and spills from the ptxas log of the cubin stage.

It mirrors the specialization Triton's JIT applies at launch: pointers are
16-byte aligned, integer arguments divisible by 16 get a divisibility hint, and
the unit inner strides (row-major inputs) become constants. scripts/probe_kernel.py
checks on a GPU that the result matches what the JIT compiles.
"""

from __future__ import annotations

import contextlib
import io
import re
import time
from dataclasses import dataclass, field

STAGES = ("ttir", "ttgir", "llir", "ptx", "cubin")
_PTXAS_REGS = re.compile(r"Used (\d+) registers")
_PTXAS_SPILL = re.compile(r"(\d+) bytes spill stores, (\d+) bytes spill loads")


@dataclass
class CompileResult:
    config_id: str
    variant: str
    arch: int
    stopped_after: str
    stage_seconds: dict[str, float] = field(default_factory=dict)
    shared_bytes: int | None = None
    n_regs: int | None = None
    spill_store_bytes: int | None = None
    spill_load_bytes: int | None = None
    ttgir: str | None = None
    error: str | None = None
    triton_version: str | None = None

    @property
    def total_seconds(self) -> float:
        return sum(self.stage_seconds.values())

    @property
    def spills(self) -> bool | None:
        if self.spill_store_bytes is None:
            return None
        return self.spill_store_bytes > 0 or self.spill_load_bytes > 0


def _variant_flags(variant: str) -> tuple[bool, bool, bool]:
    if variant == "aligned":
        return True, True, True
    m = re.fullmatch(r"m([01])_n([01])_k([01])", variant)
    if not m:
        raise ValueError(f"bad variant {variant!r}")
    return tuple(g == "1" for g in m.groups())


def _source(cfg, variant: str):
    from triton.compiler import ASTSource

    from kernels.matmul import matmul_kernel

    m_div, n_div, k_div = _variant_flags(variant)
    signature = {
        "a_ptr": "*fp16", "b_ptr": "*fp16", "c_ptr": "*fp16",
        "M": "i32", "N": "i32", "K": "i32",
        "stride_am": "i32", "stride_ak": "constexpr",
        "stride_bk": "i32", "stride_bn": "constexpr",
        "stride_cm": "i32", "stride_cn": "constexpr",
        "BLOCK_M": "constexpr", "BLOCK_N": "constexpr", "BLOCK_K": "constexpr",
        "GROUP_M": "constexpr",
    }
    constexprs = {
        "stride_ak": 1, "stride_bn": 1, "stride_cn": 1,
        "BLOCK_M": cfg.BLOCK_M, "BLOCK_N": cfg.BLOCK_N, "BLOCK_K": cfg.BLOCK_K,
        "GROUP_M": cfg.GROUP_M,
    }
    # Row-major strides: stride_am = K, stride_bk = N, stride_cm = N.
    divisible = {"a_ptr": True, "b_ptr": True, "c_ptr": True,
                 "M": m_div, "N": n_div, "K": k_div,
                 "stride_am": k_div, "stride_bk": n_div, "stride_cm": n_div}
    names = list(signature)
    attrs = {(names.index(n),): [["tt.divisibility", 16]] for n, d in divisible.items() if d}
    return ASTSource(fn=matmul_kernel, signature=signature, constexprs=constexprs, attrs=attrs)


def compile_staged(cfg, variant: str = "aligned", arch: int = 80,
                   stop_after: str = "cubin") -> CompileResult:
    """Compile one config for one shape variant, stopping after `stop_after`."""
    import triton
    from triton import knobs
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import make_backend

    if stop_after not in STAGES:
        raise ValueError(f"stop_after must be one of {STAGES}")
    res = CompileResult(cfg.id, variant, arch, stop_after, triton_version=triton.__version__)
    target = GPUTarget("cuda", arch, 32)
    backend = make_backend(target)
    options = backend.parse_options({"num_warps": cfg.num_warps, "num_stages": cfg.num_stages})
    stages: dict = {}
    backend.add_stages(stages, options, _language())
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    metadata = {"hash": cfg.id, "target": target, **options.__dict__}
    try:
        t0 = time.perf_counter()
        src = _source(cfg, variant)
        module = src.make_ir(target, options, backend.get_codegen_implementation(options),
                             backend.get_module_map(), context)
        res.stage_seconds["frontend"] = time.perf_counter() - t0
        for name, step in stages.items():
            log = io.StringIO()
            old = knobs.nvidia.dump_ptxas_log
            knobs.nvidia.dump_ptxas_log = name == "cubin"
            try:
                t0 = time.perf_counter()
                with contextlib.redirect_stdout(log):
                    module = step(module, metadata)
                res.stage_seconds[name] = time.perf_counter() - t0
            finally:
                knobs.nvidia.dump_ptxas_log = old
            if name == "ttgir":
                res.ttgir = str(module)
                res.shared_bytes = metadata.get("shared")
            if name == "cubin":
                _parse_ptxas(log.getvalue(), res)
            if name == stop_after:
                break
        if "shared" in metadata:
            res.shared_bytes = metadata["shared"]
    except Exception as e:  # compile failures are data (verifier ground truth)
        res.error = f"{type(e).__name__}: {e}"[:2000]
    return res


def _language():
    from triton.backends.compiler import Language
    return Language.TRITON


def _parse_ptxas(log: str, res: CompileResult) -> None:
    regs = _PTXAS_REGS.search(log)
    spill = _PTXAS_SPILL.search(log)
    if regs:
        res.n_regs = int(regs.group(1))
    if spill:
        res.spill_store_bytes, res.spill_load_bytes = int(spill.group(1)), int(spill.group(2))
