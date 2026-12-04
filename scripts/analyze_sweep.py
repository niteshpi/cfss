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
import math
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


def times_by_shape(rows: list[dict]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = defaultdict(dict)
    for r in rows:
        if r["config"] != "cublas" and r["launched"] and r.get("correct"):
            out[r["shape"]][r["config"]] = r["timing"]["median_ms"]
    return out


def headroom(rows: list[dict]) -> dict[str, dict]:
    """Per shape: how much slower the median and the worst launched config are than the best."""
    out = {}
    for shape, d in times_by_shape(rows).items():
        v = sorted(d.values())
        out[shape] = {"n": len(v), "median_over_best": st.median(v) / v[0], "worst_over_best": v[-1] / v[0]}
    return out


def best_fixed_config(rows: list[dict]) -> dict:
    """The single config, valid on every shape, with the lowest geometric-mean slowdown vs each shape's best."""
    by = times_by_shape(rows)
    common = set.intersection(*(set(d) for d in by.values())) if by else set()
    if not common:
        return {}

    def slow(c, s):
        return by[s][c] / min(by[s].values())

    def gm(c):
        return math.exp(st.mean(math.log(slow(c, s)) for s in by))

    best = min(common, key=gm)
    return {"config": best, "geomean_slowdown": gm(best),
            "worst_slowdown": max(slow(best, s) for s in by), "valid_on_all": len(common)}


def rejected_slowdown(rows: list[dict]) -> dict:
    """For configs the verifier rejects but that launch and run correctly: how slow are they?"""
    by = times_by_shape(rows)
    sl = [r["timing"]["median_ms"] / min(by[r["shape"]].values()) for r in rows
          if r["config"] != "cublas" and r["launched"] and r.get("correct") and r["verifier"]["rejects"]]
    if not sl:
        return {"n": 0}
    return {"n": len(sl), "min": min(sl), "median": st.median(sl)}


def _ranks(xs: list[float]) -> list[int]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0] * len(xs)
    for k, i in enumerate(order):
        r[i] = k
    return r


def spearman(a: list[float], b: list[float]) -> float:
    n = len(a)
    if n < 2:
        return float("nan")
    ra, rb = _ranks(a), _ranks(b)
    return 1 - 6 * sum((x - y) ** 2 for x, y in zip(ra, rb)) / (n * (n * n - 1))


def compare_devices(rows_a: list[dict], rows_b: list[dict]) -> dict:
    """Same (shape, config) points measured on two GPUs: speed ratio and whether rankings agree."""
    a, b = times_by_shape(rows_a), times_by_shape(rows_b)
    ratios, rhos, same_best, loss = [], [], 0, []
    for shape in sorted(set(a) & set(b)):
        keys = sorted(set(a[shape]) & set(b[shape]))
        if len(keys) < 2:
            continue
        ta, tb = [a[shape][k] for k in keys], [b[shape][k] for k in keys]
        ratios += [y / x for x, y in zip(ta, tb)]
        rhos.append(spearman(ta, tb))
        best_a, best_b = min(keys, key=lambda k: a[shape][k]), min(keys, key=lambda k: b[shape][k])
        same_best += best_a == best_b
        loss.append(a[shape][best_b] / a[shape][best_a])
    q = sorted(ratios)
    return {"points": len(ratios), "shapes": len(rhos), "ratio_median": st.median(q),
            "ratio_p10": q[len(q) // 10], "ratio_p90": q[9 * len(q) // 10],
            "rho_median": st.median(rhos), "rho_min": min(rhos), "same_best": same_best,
            "loss_median": st.median(loss), "loss_worst": max(loss)}


def report(rows: list[dict], noise_rows: list[dict], other: list[dict] | None = None) -> str:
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

    rs = rejected_slowdown(triton)
    if rs["n"]:
        lines += [f"- Rejected configs that still launch ({rs['n']}, mostly R3: they spill) are "
                  f"{rs['min']:.2f}x to {rs['median']:.1f}x (median) slower than the best for their shape.", ""]

    hr = headroom(triton)
    fixed = best_fixed_config(triton)
    lines += ["## Tuning headroom", "",
              "| Shape | Launched configs | Median config / best | Worst config / best |", "| --- | --- | --- | --- |"]
    lines += [f"| {s} | {h['n']} | {h['median_over_best']:.2f}x | {h['worst_over_best']:.1f}x |"
              for s, h in sorted(hr.items())]
    if fixed:
        lines += ["", f"Best single config for all shapes: {fixed['config']} "
                  f"({fixed['geomean_slowdown']:.3f}x slower than per-shape tuning on geometric mean, "
                  f"{fixed['worst_slowdown']:.2f}x on its worst shape; {fixed['valid_on_all']} configs run on every shape).", ""]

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
    if other:
        c = compare_devices(triton, [r for r in other if r["config"] != "cublas"])
        dev_a = sorted({r.get("device", "?") for r in triton})
        dev_b = sorted({r.get("device", "?") for r in other})
        lines += ["", "## Same points on a second GPU", "",
                  f"{dev_b} against {dev_a}: {c['points']} points over {c['shapes']} shapes.", "",
                  f"- Time on the second GPU / time on the first: median {c['ratio_median']:.2f}x "
                  f"(p10 {c['ratio_p10']:.2f}x, p90 {c['ratio_p90']:.2f}x)",
                  f"- Per-shape Spearman rank correlation of configs: median {c['rho_median']:.3f}, minimum {c['rho_min']:.3f}",
                  f"- Same fastest config on both GPUs: {c['same_best']} of {c['shapes']} shapes",
                  f"- Using the second GPU's best config on the first: median slowdown {c['loss_median']:.3f}x, "
                  f"worst {c['loss_worst']:.3f}x"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--noise", nargs="*", type=Path, default=[])
    ap.add_argument("--compare", nargs="*", type=Path, default=[],
                    help="the same points measured on a second GPU")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    text = report(load(args.files), load(args.noise) if args.noise else [],
                  load(args.compare) if args.compare else None)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
