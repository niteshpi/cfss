"""Compile every config for one GPU arch and shape variant, on CPU (no GPU needed).

Writes one JSON line per config with per-stage compile times, shared memory,
registers and spills. Resumable: configs already in the output file are skipped.
TTGIR is saved under results/ttgir/ when --save-ttgir is set.

    python scripts/compile_sweep.py --arch 89 --variant aligned --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.compile import compile_staged  # noqa: E402
from src.space import Config, enumerate_configs  # noqa: E402


def _one(cid: str, variant: str, arch: int, save_ttgir: bool) -> dict:
    res = compile_staged(Config.from_id(cid), variant, arch)
    row = asdict(res)
    ttgir = row.pop("ttgir")
    if save_ttgir and ttgir:
        out = REPO / "results" / "ttgir" / f"sm{arch}_{variant}"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{cid}.ttgir").write_text(ttgir)
    row["total_seconds"] = res.total_seconds
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", type=int, default=89)
    ap.add_argument("--variant", default="aligned")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--limit", type=int, default=None, help="compile only the first N configs")
    ap.add_argument("--save-ttgir", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    out = args.out or REPO / "results" / "raw" / f"compile_sm{args.arch}_{args.variant}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with open(out) as f:
            done = {json.loads(line)["config_id"] for line in f if line.strip()}
    todo = [c.id for c in enumerate_configs()[: args.limit] if c.id not in done]
    print(f"{len(done)} done, {len(todo)} to compile -> {out}", flush=True)

    with ProcessPoolExecutor(args.workers) as pool, open(out, "a") as f:
        futs = [pool.submit(_one, cid, args.variant, args.arch, args.save_ttgir) for cid in todo]
        for i, fut in enumerate(as_completed(futs), 1):
            f.write(json.dumps(fut.result()) + "\n")
            f.flush()
            if i % 50 == 0:
                print(f"{i}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
