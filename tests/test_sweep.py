import json
from collections import Counter

import pytest

from src.sweep import devices_in, done_keys, select_configs, select_shapes


def test_pilot_covers_every_split_with_18_shapes():
    shapes = select_shapes("pilot")
    assert len(shapes) == 18
    assert Counter(s.split for s in shapes) == {"train": 9, "val": 2, "calibration": 3, "test": 4}
    test = [s for s in shapes if s.split == "test"]
    assert {s.family for s in test} == {"non_aligned", "skinny_decode"}


def test_noise_and_smoke_sets_avoid_test_shapes():
    for name in ("noise", "smoke"):
        assert all(s.split != "test" for s in select_shapes(name))


def test_shape_spec_forms():
    assert len(select_shapes("all")) == 78
    assert len(select_shapes("val")) == 4
    assert [s.name for s in select_shapes("sq_256,na_0")] == ["sq_256", "na_0"]
    with pytest.raises(SystemExit):
        select_shapes("no_such_shape")


def test_shards_partition_the_configs():
    shards = [select_configs("all", i, 8) for i in range(8)]
    ids = [c.id for s in shards for c in s]
    assert len(ids) == 1440 and len(set(ids)) == 1440
    assert max(len(s) for s in shards) - min(len(s) for s in shards) <= 1


def test_named_config_sets():
    assert len(select_configs("smoke")) == 6
    assert len(select_configs("noise")) == 5
    with pytest.raises(SystemExit):
        select_configs("all", 8, 8)


def test_resume_skips_written_rows_and_cut_lines(tmp_path):
    p = tmp_path / "m.jsonl"
    rows = [{"shape": "sq_256", "config": "m16_n32_k32_w2_s2_g1", "repeat": 0},
            {"shape": "sq_256", "config": "cublas", "repeat": 0}]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"shape": "sq_2')
    assert done_keys(p) == {("sq_256", "m16_n32_k32_w2_s2_g1", 0), ("sq_256", "cublas", 0)}
    assert done_keys(tmp_path / "missing.jsonl") == set()


def test_devices_recorded_in_file(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_text(json.dumps({"shape": "a", "config": "b", "device": "NVIDIA RTX 4000 Ada Generation"}) + "\n"
                 + json.dumps({"shape": "a", "config": "c", "device": "NVIDIA RTX 4000 Ada Generation"}) + "\n")
    assert devices_in(p) == {"NVIDIA RTX 4000 Ada Generation"}
    assert devices_in(tmp_path / "none.jsonl") == set()
