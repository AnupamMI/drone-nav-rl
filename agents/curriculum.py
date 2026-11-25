"""Obstacle-density curriculum: stage schedule, per-episode stage mix, env wrapper.

Stage ``k`` is active from ``stage_starts[k]`` env steps on. To limit forgetting,
stages do not hard-switch: while stage ``k >= 1`` is active, each new episode is
drawn from stage ``k - 1`` with probability ``prev_stage_fraction``, otherwise from
stage ``k``. The draw is a pure function of the episode seed (not RNG state), so
the mix is reproducible and nothing extra has to be checkpointed for it.

A stage change applies to episodes that start after it; running episodes finish
in the stage they started in.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Sequence

import gymnasium as gym
import numpy as np

from envs.config import EnvConfig

MIX_SALT = 0x5EED_C0DE  # separates the mix draw from the layout RNG seeded by the same seed


@dataclass(frozen=True)
class StageSchedule:
    names: tuple[str, ...]
    starts: tuple[int, ...]
    prev_stage_fraction: float

    def __post_init__(self) -> None:
        if not self.names or len(self.names) != len(self.starts):
            raise ValueError("curriculum: need one start step per stage")
        if self.starts[0] != 0 or any(b <= a for a, b in zip(self.starts, self.starts[1:])):
            raise ValueError(f"curriculum: stage_starts must begin at 0 and increase, got {self.starts}")
        if not 0.0 <= self.prev_stage_fraction < 1.0:
            raise ValueError("curriculum: prev_stage_fraction must be in [0, 1)")

    def stage_at(self, timesteps: int) -> int:
        return bisect.bisect_right(self.starts, timesteps) - 1


def draws_previous_stage(seed: int, fraction: float) -> bool:
    """Deterministic Bernoulli(fraction) draw keyed on the episode seed."""
    return bool(np.random.default_rng([int(seed), MIX_SALT]).random() < fraction)


def episode_stage(stage: int, seed: int, fraction: float) -> int:
    """Stage an episode with this seed is drawn from while ``stage`` is active."""
    if stage > 0 and draws_previous_stage(seed, fraction):
        return stage - 1
    return stage


class CurriculumWrapper(gym.Wrapper):
    """Before every reset, points the DroneNavEnv at the config of this episode's stage.

    Must sit *inside* ``SeededResetWrapper`` so that ``reset`` receives the episode
    seed. Adds ``episode_env`` (stage name) and ``curriculum_stage`` (active stage)
    to the reset info.
    """

    def __init__(self, env: gym.Env, stage_cfgs: Sequence[EnvConfig], schedule: StageSchedule):
        super().__init__(env)
        if len(stage_cfgs) != len(schedule.names):
            raise ValueError("one env config per curriculum stage")
        self.stage_cfgs, self.schedule = list(stage_cfgs), schedule
        self.stage = 0

    def set_curriculum_stage(self, stage: int) -> None:
        if not 0 <= stage < len(self.stage_cfgs):
            raise ValueError(f"stage {stage} out of range")
        self.stage = stage

    def get_curriculum_stage(self) -> int:
        return self.stage

    def reset(self, *, seed=None, options=None):
        if seed is None:
            raise RuntimeError("CurriculumWrapper needs an explicit episode seed (wrap in SeededResetWrapper)")
        k = episode_stage(self.stage, seed, self.schedule.prev_stage_fraction)
        self.env.unwrapped.set_episode_config(self.stage_cfgs[k])
        obs, info = self.env.reset(seed=seed, options=options)
        info["episode_env"] = self.schedule.names[k]
        info["curriculum_stage"] = self.stage
        return obs, info
