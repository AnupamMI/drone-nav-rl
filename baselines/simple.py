"""Reference policies that set the bar for learning (not the classical planner).

Both are picklable *policy factories* for ``eval.rollout.evaluate``.
"""
from __future__ import annotations

import numpy as np


class RandomPolicy:
    """Uniform random actions in [-1, 1]^4, seeded per worker."""

    def __init__(self, seed: int = 0):
        self.seed = seed

    def __call__(self, env):
        rng = np.random.default_rng(self.seed)
        return lambda obs: rng.uniform(-1.0, 1.0, size=env.action_space.shape).astype(np.float32)


class GoToGoalPolicy:
    """Fly straight at the goal using only the state vector (ignores depth).

    Turns towards the goal (P-control on bearing), flies forward when roughly
    aligned, and matches the goal altitude. Obstacle-blind by design: it measures
    how much of the task is solvable without perception.
    """

    def __init__(self, yaw_gain: float, align_threshold_rad: float):
        self.yaw_gain = yaw_gain
        self.align_threshold = align_threshold_rad

    def __call__(self, env):
        goal_scale = env.cfg.observation.goal_scale

        def act(obs):
            g = obs["state"][:3] * goal_scale            # goal in body frame [m]
            bearing = float(np.arctan2(g[1], g[0]))
            fwd = float(np.clip(g[0], -1.0, 1.0)) if abs(bearing) < self.align_threshold else 0.0
            return np.array([fwd, 0.0, np.clip(g[2], -1.0, 1.0), np.clip(self.yaw_gain * bearing, -1.0, 1.0)],
                            dtype=np.float32)
        return act
