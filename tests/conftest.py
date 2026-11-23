"""Shared pytest fixtures."""
import pytest

from envs.config import load_env_config
from envs.nav_env import DroneNavEnv


@pytest.fixture(scope="session")
def cfg():
    return load_env_config()


@pytest.fixture
def make_env():
    """Factory that builds envs and closes them after the test."""
    envs = []

    def _make(config=None, **overrides):
        env = DroneNavEnv(config if config is not None else load_env_config(overrides=overrides or None))
        envs.append(env)
        return env

    yield _make
    for env in envs:
        env.close()
