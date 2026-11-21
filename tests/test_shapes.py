import pytest

from src.shapes import SPLITS, Shape, by_split, load_shapes


def test_78_shapes_with_expected_splits():
    shapes = load_shapes()
    assert len(shapes) == 78
    counts = {s: len(by_split(shapes, s)) for s in SPLITS}
    assert counts == {"train": 36, "val": 4, "calibration": 20, "recalibration": 6, "test": 12}


def test_test_split_is_only_held_out_families():
    test = by_split(load_shapes(), "test")
    assert {s.family for s in test} == {"non_aligned", "skinny_decode"}


def test_families_with_test_shapes_never_appear_in_training():
    shapes = load_shapes()
    held_out = {s.family for s in by_split(shapes, "test")}
    assert not any(s.family in held_out for s in by_split(shapes, "train", "val", "calibration"))


def test_random_aligned_and_non_aligned_variants():
    shapes = load_shapes()
    assert all(s.variant == "aligned" for s in shapes if s.family == "random_aligned")
    assert all(s.variant == "m0_n0_k0" for s in shapes if s.family == "non_aligned")


def test_variant_flags():
    assert Shape("x", 64, 64, 64, "f", "train").variant == "aligned"
    assert Shape("x", 8, 4096, 4096, "f", "train").variant == "m0_n1_k1"


def test_unknown_split_rejected():
    with pytest.raises(ValueError):
        by_split(load_shapes(), "holdout")
