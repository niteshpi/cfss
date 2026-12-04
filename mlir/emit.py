"""Write a schedule as MLIR text and read it back.

Each config becomes one op in MLIR's generic form, so any MLIR tool (mlir-opt,
xDSL) can parse it without a registered dialect:

    "sched.gemm_schedule"() {block_m = 128 : i64, block_n = 64 : i64,
        block_k = 32 : i64, num_warps = 4 : i64, num_stages = 3 : i64,
        group_m = 8 : i64, target = "sm_89"} : () -> ()

A module holds one op per config. The xDSL dialect (mlir/sched_dialect.py)
will give the op a typed definition and attach the verifier rules to it.
"""

from __future__ import annotations

import re

from src.space import Config

OP_NAME = "sched.gemm_schedule"
FIELDS = (("block_m", "BLOCK_M"), ("block_n", "BLOCK_N"), ("block_k", "BLOCK_K"),
          ("num_warps", "num_warps"), ("num_stages", "num_stages"), ("group_m", "GROUP_M"))
_ATTR = re.compile(r'(\w+)\s*=\s*(?:(-?\d+)\s*:\s*i64|"([^"]*)")')
_OP = re.compile(r'"' + re.escape(OP_NAME) + r'"\(\)\s*\{([^}]*)\}\s*:\s*\(\)\s*->\s*\(\)')


def emit_op(cfg: Config, target: str = "sm_89") -> str:
    attrs = ", ".join(f"{a} = {getattr(cfg, f)} : i64" for a, f in FIELDS)
    return f'"{OP_NAME}"() {{{attrs}, target = "{target}"}} : () -> ()'


def emit_module(configs: list[Config], target: str = "sm_89") -> str:
    body = "\n".join(f"  {emit_op(c, target)}" for c in configs)
    return f'"builtin.module"() ({{\n{body}\n}}) : () -> ()\n'


def parse_op(text: str) -> tuple[Config, str]:
    m = _OP.search(text)
    if not m:
        raise ValueError(f"no {OP_NAME} op in: {text[:80]!r}")
    ints, strs = {}, {}
    for name, num, s in _ATTR.findall(m.group(1)):
        if num:
            ints[name] = int(num)
        else:
            strs[name] = s
    missing = [a for a, _ in FIELDS if a not in ints]
    if missing:
        raise ValueError(f"missing attributes: {missing}")
    return Config(*(ints[a] for a, _ in FIELDS)), strs.get("target", "")


def parse_module(text: str) -> list[tuple[Config, str]]:
    return [parse_op(m.group(0)) for m in _OP.finditer(text)]
