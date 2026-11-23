"""Per-layout descriptors used to slice evaluation results."""
from __future__ import annotations

import numpy as np

from envs.config import EnvConfig
from envs.obstacles import Layout, sample_layout


def layout_for_seed(cfg: EnvConfig, seed: int) -> Layout:
    """The exact layout ``DroneNavEnv.reset(seed=seed)`` produces.

    Gymnasium seeds ``np_random`` as ``Generator(PCG64(SeedSequence(seed)))``, which
    is what ``np.random.default_rng(seed)`` builds, and ``reset`` samples the layout
    first. tests/test_final_eval.py checks this equivalence against the env.
    """
    return sample_layout(cfg, np.random.default_rng(seed))


def blocks_straight_path(layout: Layout, margin: float) -> bool:
    """True if any obstacle footprint (inflated by ``margin``) intersects the
    straight horizontal start->goal segment."""
    s, g = layout.start[:2], layout.goal[:2]
    d = g - s
    dd = float(np.dot(d, d))
    for ob in layout.obstacles:
        t = float(np.clip(np.dot(ob.center[:2] - s, d) / dd, 0.0, 1.0)) if dd > 0 else 0.0
        if np.linalg.norm(s + t * d - ob.center[:2]) < ob.footprint_radius + margin:
            return True
    return False
