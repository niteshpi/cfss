"""Measure many (shape, config) points; resumable and splittable into shards.

Each job takes one shard of the configs (every nshards-th config) and measures
it on every chosen shape, so each config is compiled once per job. Rows are
appended to a JSONL file as they are measured; rerunning the same command skips
rows already written, so a preempted or timed-out job just continues.

    # pilot sweep, shard 3 of 8, on the main GPU
    python -m src.sweep --shapes pilot --shard 3 --nshards 8
    # timing smoke test
    python -m src.sweep --shapes smoke --configs smoke
    # noise study: 30 repeats of a few points
    python -m src.sweep --shapes noise --configs noise --repeats 30 --no-cublas
    # check a finished file
    python -m src.sweep --check results/raw/measure_pilot_s0of8.jsonl
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.shapes import SPLITS, load_shapes  # noqa: E402
from src.space import Config, enumerate_configs  # noqa: E402

SETS_YAML = REPO / "configs" / "sets.yaml"


def _sets() -> dict:
    with open(SETS_YAML) as f:
        return yaml.safe_load(f)


def select_shapes(spec: str):
    """A named set from sets.yaml, 'all', split names, or comma-separated shape names."""
    shapes = load_shapes()
    by_name = {s.name: s for s in shapes}
    sets = _sets()["shape_sets"]
    if spec == "all":
        return shapes
    if spec in sets:
        return [by_name[n] for n in sets[spec]]
    parts = spec.split(",")
    if all(p in SPLITS for p in parts):
        return [s for s in shapes if s.split in parts]
    missing = [p for p in parts if p not in by_name]
    if missing:
        raise SystemExit(f"unknown shapes or sets: {missing}")
    return [by_name[p] for p in parts]


def select_configs(spec: str, shard: int = 0, nshards: int = 1) -> list[Config]:
    """'all', a named set from sets.yaml, or comma-separated config ids; then one shard."""
    sets = _sets()["config_sets"]
    if spec == "all":
        configs = enumerate_configs()
    elif spec in sets:
        configs = [Config.from_id(c) for c in sets[spec]]
    else:
        configs = [Config.from_id(c) for c in spec.split(",")]
    if not 0 <= shard < nshards:
        raise SystemExit(f"shard {shard} out of range for {nshards} shards")
    return configs[shard::nshards]


def row_key(row: dict) -> tuple:
    return (row["shape"], row["config"], row.get("repeat", 0))


def done_keys(path: Path) -> set:
    if not path.exists():
        return set()
    keys = set()
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    keys.add(row_key(json.loads(line)))
                except json.JSONDecodeError:
                    pass  # a line cut off by preemption; it is measured again
    return keys


def devices_in(path: Path) -> set[str]:
    """GPU names recorded in an existing results file."""
    if not path.exists():
        return set()
    out = set()
    with open(path) as f:
        for line in f:
            try:
                d = json.loads(line).get("device")
            except json.JSONDecodeError:
                continue
            if d:
                out.add(d)
    return out


def check(path: Path) -> None:
    """Report rows, duplicates, launch failures and correctness for a JSONL file."""
    rows, bad = [], 0
    with open(path) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                bad += 1
    keys = [row_key(r) for r in rows]
    launched = [r for r in rows if r.get("launched")]
    print(f"{path}: {len(rows)} rows, {len(keys) - len(set(keys))} duplicates, {bad} unreadable lines")
    print(f"  shapes {len({r['shape'] for r in rows})}, configs {len({r['config'] for r in rows})}")
    print(f"  launched {len(launched)}, refused {len(rows) - len(launched)}, "
          f"incorrect {sum(1 for r in launched if r.get('correct') is False)}")
    print(f"  devices {sorted({r.get('device', '?') for r in rows})}, hosts {sorted({r.get('host', '?') for r in rows})}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="pilot")
    ap.add_argument("--configs", default="all")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=1, help="measure each point this many times")
    ap.add_argument("--no-cublas", action="store_true", help="skip the cuBLAS baseline rows")
    ap.add_argument("--require-device", default=None,
                    help="exit at once unless the GPU's name is exactly this (one model per dataset)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--check", type=Path, default=None, help="summarize a JSONL file and exit")
    args = ap.parse_args()

    if args.check:
        check(args.check)
        return

    import torch

    from src.measure import Inputs, L2Flush, load_protocol, measure_cublas, measure_point

    p = load_protocol()
    shapes = select_shapes(args.shapes)
    configs = select_configs(args.configs, args.shard, args.nshards)
    out = args.out or REPO / "results" / "raw" / (
        f"measure_{args.shapes}_{args.configs}_s{args.shard}of{args.nshards}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = done_keys(out)
    todo = [(s, c, r) for c in configs for s in shapes for r in range(args.repeats)
            if (s.name, c.id, r) not in done]
    meta = {"host": socket.gethostname(), "device": torch.cuda.get_device_name(),
            "torch": torch.__version__, "triton": __import__("triton").__version__}
    if args.require_device and meta["device"] != args.require_device:
        raise SystemExit(f"this job got {meta['device']!r}, not {args.require_device!r}; "
                         "resubmit it to land on the right card")
    earlier = devices_in(out)
    if earlier and earlier != {meta["device"]}:
        raise SystemExit(f"{out} was measured on {sorted(earlier)}, but this job has "
                         f"{meta['device']!r}; refusing to mix GPU models in one dataset")
    print(f"{len(done)} rows done, {len(todo)} to measure -> {out}", flush=True)
    print(f"{meta}", flush=True)

    flush = L2Flush(p.l2_flush_mb)
    inputs: dict[str, Inputs] = {}

    def get_inputs(s):
        if s.name not in inputs:
            inputs[s.name] = Inputs(s, p.seed)
        return inputs[s.name]

    t_start = time.time()
    with open(out, "a") as f:
        if args.shard == 0 and not args.no_cublas:
            for s in shapes:
                if (s.name, "cublas", 0) not in done:
                    row = measure_cublas(s, get_inputs(s), flush, p)
                    f.write(json.dumps({**row, **meta, "repeat": 0}) + "\n")
                    f.flush()
        for i, (s, c, r) in enumerate(todo, 1):
            row = measure_point(s, c, get_inputs(s), flush, p)
            f.write(json.dumps({**row, **meta, "repeat": r}) + "\n")
            f.flush()
            if i % 100 == 0:
                rate = i / (time.time() - t_start)
                print(f"{i}/{len(todo)}  {rate:.1f} points/s  "
                      f"~{(len(todo) - i) / rate / 60:.0f} min left", flush=True)
    print(f"done: {len(todo)} points in {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
