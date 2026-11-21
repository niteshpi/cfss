"""GEMM shapes and splits from configs/shapes.yaml."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
SHAPES_YAML = REPO / "configs" / "shapes.yaml"
SPLITS = ("train", "val", "calibration", "recalibration", "test")


@dataclass(frozen=True)
class Shape:
    name: str
    M: int
    N: int
    K: int
    family: str
    split: str

    @property
    def flops(self) -> int:
        return 2 * self.M * self.N * self.K

    @property
    def variant(self) -> str:
        """Which dims are divisible by 16, e.g. 'aligned' or 'm1_n0_k1'.

        Triton specializes integer arguments on divisibility by 16, so shapes
        with different variants compile to different kernels. For row-major
        A[M,K] and B[K,N] the strides are K and N, so K and N also decide
        whether loads can use async copies (and therefore software pipelining).
        """
        flags = tuple(d % 16 == 0 for d in (self.M, self.N, self.K))
        if all(flags):
            return "aligned"
        return "m{}_n{}_k{}".format(*(int(f) for f in flags))


def load_shapes(path: Path = SHAPES_YAML) -> list[Shape]:
    with open(path) as f:
        spec = yaml.safe_load(f)
    shapes = [Shape(**s) for s in spec["shapes"]]
    _check(shapes, spec.get("expected_counts", {}))
    return shapes


def by_split(shapes: list[Shape], *splits: str) -> list[Shape]:
    unknown = set(splits) - set(SPLITS)
    if unknown:
        raise ValueError(f"unknown split(s): {sorted(unknown)}")
    return [s for s in shapes if s.split in splits]


def _check(shapes: list[Shape], expected: dict[str, int]) -> None:
    names = [s.name for s in shapes]
    dupes = [n for n, c in Counter(names).items() if c > 1]
    if dupes:
        raise ValueError(f"duplicate shape names: {dupes}")
    dims = [(s.M, s.N, s.K) for s in shapes]
    if len(set(dims)) != len(dims):
        raise ValueError("duplicate (M, N, K) in shapes.yaml")
    for s in shapes:
        if s.split not in SPLITS:
            raise ValueError(f"{s.name}: unknown split {s.split!r}")
        if min(s.M, s.N, s.K) < 1:
            raise ValueError(f"{s.name}: non-positive dimension")
    counts = Counter(s.split for s in shapes)
    for split, n in expected.items():
        if counts.get(split, 0) != n:
            raise ValueError(f"split {split}: {counts.get(split, 0)} shapes, expected {n}")
