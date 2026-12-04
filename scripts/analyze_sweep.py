"""Summarize measurement sweeps: verifier accuracy, correctness, headroom, noise.

    python scripts/analyze_sweep.py results/raw/measure_pilot_all_s*of8.jsonl \
        --noise results/raw/measure_noise_noise_s0of1.jsonl \
        --out results/processed/pilot_summary.md

Verifier accuracy (H4) is reported two ways, because the rules play two roles:
  * validity: does a rejected config really fail to launch, and does every
    config that fails to launch get rejected? (R1, R2, R4)
  * performance: does the verifier ever reject a config that is near the best
    for its shape? Losing the winner is the costly mistake for search. (all rules)
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

VALIDITY_RULES = {"R1", "R2", "R4"}


def load(paths: list[Path]) -> list[dict]:
    rows, seen = [], set()
    for p in paths:
        with open(p) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = (r["shape"], r["config"], r.get("repeat", 0))
                if key not in seen:
                    seen.add(key)
                    rows.append(r)
    return rows


def split_rows(rows):
    triton = [r for r in rows if r["config"] != "cublas"]
    cublas = {r["shape"]: r for r in rows if r["config"] == "cublas"}
    return triton, cublas


def validity_audit(rows: list[dict]) -> dict:
    """Validity rules against launches: confusion counts."""
    out = {"rejected_failed": 0, "rejected_launched": 0, "accepted_launched": 0, "accepted_failed": 0}
    for r in rows:
        rej = bool(set(r["verifier"]["errors"]) & VALIDITY_RULES)
        if rej:
            out["rejected_failed" if not r["launched"] else "rejected_launched"] += 1
        else:
            out["accepted_launched" if r["launched"] else "accepted_failed"] += 1
    failed = out["rejected_failed"] + out["accepted_failed"]
    launched = out["rejected_launched"] + out["accepted_launched"]
    out["false_reject_rate"] = out["rejected_launched"] / launched if launched else 0.0
    out["catch_rate"] = out["rejected_failed"] / failed if failed else 1.0
    return out


def best_per_shape(rows: list[dict], only=None) -> dict[str, dict]:
    best = {}
    for r in rows:
        if not r["launched"] or not r.get("correct") or (only and not only(r)):
            continue
        t = r["timing"]["median_ms"]
        if r["shape"] not in best or t < best[r["shape"]]["timing"]["median_ms"]:
            best[r["shape"]] = r
    return best


def performance_audit(rows: list[dict], within: float = 0.03) -> dict:
    """Does any rule reject a config within `within` of the best for its shape?"""
    best = best_per_shape(rows)
    lost_winner, near_best_rejected, by_rule = 0, 0, defaultdict(int)
    best_kept = best_per_shape(rows, only=lambda r: not r["verifier"]["rejects"])
    slowdown = {}
    for shape, b in best.items():
        if b["verifier"]["rejects"]:
            lost_winner += 1
        kept = best_kept.get(shape)
        slowdown[shape] = kept["timing"]["median_ms"] / b["timing"]["median_ms"] if kept else float("inf")
    for r in rows:
        b = best.get(r["shape"])
        if not b or not r["launched"] or not r.get("correct") or not r["verifier"]["rejects"]:
            continue
        if r["timing"]["median_ms"] <= b["timing"]["median_ms"] * (1 + within):
            near_best_rejected += 1
            for rule in r["verifier"]["errors"]:
                by_rule[rule] += 1
    return {"shapes": len(best), "winner_rejected": lost_winner,
            "near_best_rejected": near_best_rejected, "near_best_rejected_by_rule": dict(by_rule),
            "best_kept_over_best": slowdown}


def noise(rows: list[dict]) -> list[dict]:
    """Spread of the median over repeated measurements of the same point."""
    groups = defaultdict(list)
    for r in rows:
        if r["launched"] and r.get("timing"):
            groups[(r["shape"], r["config"])].append(r["timing"]["median_ms"])
    out = []
    for (shape, cfg), xs in sorted(groups.items()):
        if len(xs) < 2:
            continue
        m = st.mean(xs)
        out.append({"shape": shape, "config": cfg, "n": len(xs), "mean_ms": m,
                    "cv": st.stdev(xs) / m, "range_pct": (max(xs) - min(xs)) / m})
    return out


def report(rows: list[dict], noise_rows: list[dict]) -> str:
    triton, cublas = split_rows(rows)
    lines = ["# Sweep summary", ""]
    shapes = sorted({r["shape"] for r in triton})
    launched = [r for r in triton if r["launched"]]
    incorrect = [r for r in launched if r.get("correct") is False]
    lines += [f"- Points: {len(triton)} over {len(shapes)} shapes and "
              f"{len({r['config'] for r in triton})} configs",
              f"- Launched: {len(launched)}; refused: {len(triton) - len(launched)}; "
              f"incorrect: {len(incorrect)}", ""]

    v = validity_audit(triton)
    lines += ["## Verifier validity rules (R1, R2, R4) against launches", "",
              "| | Launch refused | Launched |", "| --- | --- | --- |",
              f"| Rejected | {v['rejected_failed']} | {v['rejected_launched']} (false reject) |",
              f"| Accepted | {v['accepted_failed']} (miss) | {v['accepted_launched']} |", "",
              f"False-reject rate {v['false_reject_rate']:.2%}; catch rate {v['catch_rate']:.2%}.", ""]

    p = performance_audit(triton)
    worst = max(p["best_kept_over_best"].values(), default=1.0)
    lines += ["## Verifier and the best config per shape", "",
              f"- Shapes where the fastest config is rejected by the verifier: {p['winner_rejected']} of {p['shapes']}",
              f"- Rejected configs within 3% of the best: {p['near_best_rejected']} "
              f"(by rule: {p['near_best_rejected_by_rule'] or 'none'})",
              f"- Worst slowdown from searching only verifier-accepted configs: {worst:.3f}x", ""]

    best = best_per_shape(triton)
    lines += ["## Best Triton config vs cuBLAS", "",
              "| Shape | Split | Best config | Best ms | cuBLAS ms | Triton / cuBLAS speed |",
              "| --- | --- | --- | --- | --- | --- |"]
    for s in shapes:
        b = best.get(s)
        c = cublas.get(s)
        if not b:
            lines.append(f"| {s} | | (none correct) | | | |")
            continue
        cm = c["timing"]["median_ms"] if c else None
        ratio = f"{cm / b['timing']['median_ms']:.2f}x" if cm else "n/a"
        lines.append(f"| {s} | {b['split']} | {b['config']} | {b['timing']['median_ms']:.3f} | "
                     f"{cm:.3f} | {ratio} |" if cm else
                     f"| {s} | {b['split']} | {b['config']} | {b['timing']['median_ms']:.3f} | n/a | n/a |")
    lines.append("")

    if noise_rows:
        nz = noise(noise_rows)
        lines += ["## Noise (repeated measurements of the same point)", "",
                  "| Shape | Config | Repeats | Mean ms | CV | Range |", "| --- | --- | --- | --- | --- | --- |"]
        lines += [f"| {n['shape']} | {n['config']} | {n['n']} | {n['mean_ms']:.3f} | "
                  f"{n['cv']:.2%} | {n['range_pct']:.2%} |" for n in nz]
        if nz:
            lines += ["", f"Median CV {st.median(n['cv'] for n in nz):.2%}; "
                      f"worst range {max(n['range_pct'] for n in nz):.2%}."]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--noise", nargs="*", type=Path, default=[])
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    text = report(load(args.files), load(args.noise) if args.noise else [])
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
