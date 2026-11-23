import pytest

from envs.config import ConfigError, load_env_config


def test_default_config_loads(cfg):
    assert cfg.sim.pid_freq % cfg.sim.policy_freq == 0
    assert cfg.camera.width == 64 and cfg.camera.height == 64


def test_overrides_are_deep_merged():
    c = load_env_config(overrides={"camera": {"frame_stack": 3}})
    assert c.camera.frame_stack == 3
    assert c.camera.width == 64  # untouched sibling key kept


def test_unknown_key_rejected():
    with pytest.raises(ConfigError, match="unknown key"):
        load_env_config(overrides={"camera": {"widht": 32}})


def test_inconsistent_rates_rejected():
    with pytest.raises(ConfigError, match="policy_freq"):
        load_env_config(overrides={"sim": {"policy_freq": 7}})


def test_wrong_type_rejected():
    with pytest.raises(ConfigError, match="integer"):
        load_env_config(overrides={"camera": {"width": 64.5}})
