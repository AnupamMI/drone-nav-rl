"""Gymnasium wrappers used for training."""
from __future__ import annotations

import gymnasium as gym
import numpy as np


class SeededResetWrapper(gym.Wrapper):
    """Gives every episode an explicit seed from a disjoint per-worker sequence.

    Worker ``rank`` of ``n_envs`` uses seeds ``base + rank + n_envs * k`` for
    k = 0, 1, 2, ... so all training episodes are reproducible and provably disjoint
    from the eval seeds (anything >= ``forbidden_from`` raises). Seeds passed in by
    the vec env are ignored.
    """

    def __init__(self, env: gym.Env, base: int, rank: int, n_envs: int, forbidden_from: int):
        super().__init__(env)
        self.base, self.rank, self.n_envs, self.forbidden_from = base, rank, n_envs, forbidden_from
        self.episode = 0

    def get_episode_counter(self) -> int:
        return self.episode

    def set_episode_counter(self, n: int) -> None:
        """Resume support: continue the seed sequence where a checkpoint left it."""
        self.episode = int(n)

    def next_seed(self) -> int:
        return self.base + self.rank + self.n_envs * self.episode

    def reset(self, *, seed=None, options=None):
        s = self.next_seed()
        if s >= self.forbidden_from:
            raise RuntimeError(f"training seed {s} reached the eval seed range (>= {self.forbidden_from})")
        self.episode += 1
        obs, info = self.env.reset(seed=s, options=options)
        info["episode_seed"] = s
        return obs, info


class EpisodeStatsWrapper(gym.Wrapper):
    """Accumulates per-episode reward terms and path length; reports them on the
    final step as ``info["episode_stats"]``."""

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._env_name = info.get("episode_env")  # curriculum stage name, if any
        self._terms: dict[str, float] = {k: 0.0 for k in info["reward_terms"]}
        self._path = 0.0
        self._last_pos = np.asarray(info["position"], dtype=np.float64)
        self._ret = 0.0
        return obs, info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        for k, v in info["reward_terms"].items():
            self._terms[k] += v
        pos = np.asarray(info["position"], dtype=np.float64)
        self._path += float(np.linalg.norm(pos - self._last_pos))
        self._last_pos = pos
        self._ret += r
        if term or trunc:
            info["episode_stats"] = {
                "reason": info["termination_reason"],
                "terms": dict(self._terms),
                "path_length": self._path,
                "length": info["step"],
                "return": self._ret,
                "env": self._env_name,
            }
        return obs, r, term, trunc, info
