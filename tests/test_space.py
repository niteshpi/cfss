from src.space import Config, PARAM_ORDER, enumerate_configs, load_space


def test_space_has_1440_unique_configs():
    configs = enumerate_configs()
    assert len(configs) == 1440
    assert len(set(configs)) == 1440


def test_every_param_value_appears():
    configs = enumerate_configs()
    for p, values in load_space().items():
        assert {getattr(c, p) for c in configs} == set(values)


def test_config_id_round_trips():
    for c in enumerate_configs()[::97]:
        assert Config.from_id(c.id) == c
    assert Config(128, 64, 32, 4, 3, 8).id == "m128_n64_k32_w4_s3_g8"


def test_param_order_matches_dataclass():
    assert tuple(Config.__dataclass_fields__) == PARAM_ORDER
