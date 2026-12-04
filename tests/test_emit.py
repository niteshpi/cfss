import pytest

from mlir.emit import emit_module, emit_op, parse_module, parse_op
from src.space import Config, enumerate_configs


def test_op_text():
    assert emit_op(Config(128, 64, 32, 4, 3, 8)) == (
        '"sched.gemm_schedule"() {block_m = 128 : i64, block_n = 64 : i64, block_k = 32 : i64, '
        'num_warps = 4 : i64, num_stages = 3 : i64, group_m = 8 : i64, target = "sm_89"} : () -> ()')


def test_every_config_round_trips():
    configs = enumerate_configs()
    parsed = parse_module(emit_module(configs))
    assert [c for c, _ in parsed] == configs
    assert {t for _, t in parsed} == {"sm_89"}


def test_parse_rejects_incomplete_op():
    with pytest.raises(ValueError):
        parse_op('"sched.gemm_schedule"() {block_m = 128 : i64} : () -> ()')


def test_xdsl_parses_the_module():
    pytest.importorskip("xdsl")
    from xdsl.dialects.builtin import Builtin
    from xdsl.parser import Parser
    try:
        from xdsl.context import Context
    except ImportError:  # older xDSL
        from xdsl.ir import MLContext as Context
    ctx = Context(allow_unregistered=True)
    ctx.load_dialect(Builtin)
    module = Parser(ctx, emit_module(enumerate_configs()[:5])).parse_module()
    assert len(list(module.ops)) == 5
