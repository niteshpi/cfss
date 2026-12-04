"""Summarize offline compile sweeps: stage times, resources, and the verifier against them.

    python scripts/summarize_compile.py results/raw/compile_sm89_*.jsonl \
        --gpu rtx4000ada --out results/processed/compile_sm89_summary.md

Each input file is one shape variant (from scripts/compile_sweep.py). For each it
reports compile-stage times, how often configs spill, and how the verifier's
estimates compare with what the compiler reports:
  * R1: shared memory estimate vs Triton's metadata, and false rejects / misses
    at each GPU's per-block limit (a config is over the limit if the compiler's
    shared memory exceeds it),
  * R3: accumulator-register rule vs configs that actually spill (ptxas log).
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from mlir.verify import GPUS, Thresholds, acc_regs_per_thread, estimate_smem  # noqa: E402
from src.space import Config  # noqa: E402

STAGES = ("frontend", "ttir", "ttgir", "llir", "ptx", "cubin")


def load(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def summarize_variant(rows: list[dict], th: Thresholds = Thresholds()) -> dict:
    ok = [r for r in rows if not r.get("error")]
    variant = rows[0]["variant"] if rows else "?"
    out = {"variant": variant, "configs": len(rows), "errors": len(rows) - len(ok)}
    if not ok:
        return out
    out["stage_median_s"] = {s: st.median(r["stage_seconds"][s] for r in ok if s in r["stage_seconds"])
                             for s in STAGES}
    out["to_ttgir_median_s"] = st.median(
        sum(r["stage_seconds"].get(s, 0.0) for s in ("frontend", "ttir", "ttgir")) for r in ok)
    out["full_median_s"] = st.median(r["total_seconds"] for r in ok)
    cfg = {r["config_id"]: Config.from_id(r["config_id"]) for r in ok}
    est = {cid: estimate_smem(c, variant) for cid, c in cfg.items()}
    out["smem_exact"] = sum(r["shared_bytes"] == est[r["config_id"]] for r in ok)
    out["r1"] = {}
    for name, gpu in GPUS.items():
        lim = gpu.max_smem_per_block
        over = sum(r["shared_bytes"] > lim for r in ok)
        false_rej = sum(est[r["config_id"]] > lim and r["shared_bytes"] <= lim for r in ok)
        miss = sum(est[r["config_id"]] <= lim and r["shared_bytes"] > lim for r in ok)
        out["r1"][name] = {"over_limit": over, "false_rejects": false_rej, "misses": miss}
    spills = {r["config_id"] for r in ok if (r.get("spill_store_bytes") or 0) > 0}
    flagged = {cid for cid, c in cfg.items() if acc_regs_per_thread(c) > th.acc_error}
    out["spilling"] = len(spills)
    out["r3"] = {"rejected": len(flagged), "rejected_that_spill": len(flagged & spills),
                 "spilling_caught": len(flagged & spills)}
    return out


def report(summaries: list[dict], gpu: str) -> str:
    lines = ["# Offline compile summary", "",
             "All 1,440 configs compiled on CPU per shape variant (`scripts/compile_sweep.py`). "
             "Shared memory from Triton's metadata; registers and spills from the ptxas log.", ""]
    lines += ["## Compile stages (median seconds per config)", "",
              "| Variant | Configs | Errors | " + " | ".join(STAGES) + " | Up to TTGIR | Full |",
              "| --- | --- | --- | " + " | ".join("---" for _ in STAGES) + " | --- | --- |"]
    for s in summaries:
        if "stage_median_s" not in s:
            lines.append(f"| {s['variant']} | {s['configs']} | {s['errors']} |" + " |" * (len(STAGES) + 2))
            continue
        lines.append(f"| {s['variant']} | {s['configs']} | {s['errors']} | "
                     + " | ".join(f"{s['stage_median_s'][x]:.3f}" for x in STAGES)
                     + f" | {s['to_ttgir_median_s']:.3f} | {s['full_median_s']:.3f} |")
    lines += ["", "## Verifier R1 (shared memory) against the compiler", "",
              "Over limit = configs whose compiled shared memory exceeds the GPU's per-block limit.", "",
              "| Variant | Estimate exact | GPU | Over limit | False rejects | Misses |",
              "| --- | --- | --- | --- | --- | --- |"]
    for s in summaries:
        if "r1" not in s:
            continue
        for name in [gpu] + [g for g in s["r1"] if g != gpu]:
            r = s["r1"][name]
            lines.append(f"| {s['variant']} | {s['smem_exact']} / {s['configs'] - s['errors']} | {name} | "
                         f"{r['over_limit']} | {r['false_rejects']} | {r['misses']} |")
    lines += ["", "## Verifier R3 (accumulator registers) against spills", "",
              "| Variant | Configs that spill | R3 rejects | Of those, spill | Spilling configs caught |",
              "| --- | --- | --- | --- | --- |"]
    for s in summaries:
        if "r3" in s:
            lines.append(f"| {s['variant']} | {s['spilling']} | {s['r3']['rejected']} | "
                         f"{s['r3']['rejected_that_spill']} | {s['r3']['spilling_caught']} of {s['spilling']} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--gpu", default="rtx4000ada", help="GPU listed first in the R1 table")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    text = report([summarize_variant(load(p)) for p in args.files], args.gpu)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
