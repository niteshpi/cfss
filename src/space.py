"""Schedule space: enumerate Triton GEMM configs from configs/space.yaml."""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
SPACE_YAML = REPO / "configs" / "space.yaml"
PARAM_ORDER = ("BLOCK_M", "BLOCK_N", "BLOCK_K", "num_warps", "num_stages", "GROUP_M")


@dataclass(frozen=True, order=True)
class Config:
    BLOCK_M: int
    BLOCK_N: int
    BLOCK_K: int
    num_warps: int
    num_stages: int
    GROUP_M: int

    @property
    def id(self) -> str:
        """Stable short id, e.g. m128_n64_k32_w4_s3_g8."""
        return (f"m{self.BLOCK_M}_n{self.BLOCK_N}_k{self.BLOCK_K}"
                f"_w{self.num_warps}_s{self.num_stages}_g{self.GROUP_M}")

    @classmethod
    def from_id(cls, cid: str) -> "Config":
        parts = cid.split("_")
        if len(parts) != 6:
            raise ValueError(f"bad config id: {cid!r}")
        return cls(*(int(p[1:]) for p in parts))

    def as_dict(self) -> dict:
        return asdict(self)


def load_space(path: Path = SPACE_YAML) -> dict[str, list[int]]:
    with open(path) as f:
        spec = yaml.safe_load(f)
    params = spec["params"]
    missing = [p for p in PARAM_ORDER if p not in params]
    if missing:
        raise ValueError(f"space.yaml is missing {missing}")
    return {p: list(params[p]) for p in PARAM_ORDER}


def enumerate_configs(path: Path = SPACE_YAML) -> list[Config]:
    """All configs in a fixed order (Cartesian product in PARAM_ORDER)."""
    params = load_space(path)
    configs = [Config(*vals) for vals in itertools.product(*params.values())]
    with open(path) as f:
        expected = yaml.safe_load(f).get("expected_count")
    if expected is not None and len(configs) != expected:
        raise ValueError(f"space.yaml gives {len(configs)} configs, expected {expected}")
    return configs
