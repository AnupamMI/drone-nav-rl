"""Random episode layouts: start, goal and floor-standing box / cylinder obstacles.

Sampling is pure numpy (driven by the env's seeded ``np_random``) so layouts are
reproducible and can be validated without a physics engine. Obstacles are checked
using a conservative circular footprint (a box's footprint radius is its half
diagonal), which guarantees:

* every obstacle lies fully inside the arena minus ``arena.margin``;
* no obstacle footprint comes within ``start_clear_radius`` / ``goal_clear_radius``
  (horizontally) of the start / goal;
* any two obstacles are at least ``min_gap`` apart.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pybullet as p

from envs.config import EnvConfig


class LayoutError(RuntimeError):
    """Raised when no valid start/goal pair can be sampled."""


@dataclass(frozen=True)
class Obstacle:
    kind: str                      # "box" | "cylinder"
    center: np.ndarray             # (x, y, z) of the shape centre [m]
    half_extents: np.ndarray       # box: (hx, hy, hz); cylinder: (r, r, hz)
    yaw: float                     # rotation about z [rad] (boxes only)

    @property
    def footprint_radius(self) -> float:
        hx, hy = self.half_extents[:2]
        return float(np.hypot(hx, hy)) if self.kind == "box" else float(hx)

    @property
    def height(self) -> float:
        return float(2.0 * self.half_extents[2])


@dataclass(frozen=True)
class Layout:
    start: np.ndarray              # (3,)
    goal: np.ndarray               # (3,)
    start_yaw: float
    obstacles: list[Obstacle] = field(default_factory=list)
    requested_obstacles: int = 0   # how many were requested (some may be dropped)


def _arena_bounds(cfg: EnvConfig) -> tuple[np.ndarray, np.ndarray]:
    half = np.asarray(cfg.arena.size_xy, dtype=np.float64) / 2.0
    m = cfg.arena.margin
    return -half + m, half - m


def _sample_start_goal(cfg: EnvConfig, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = _arena_bounds(cfg)
    t = cfg.task
    for _ in range(t.max_sample_attempts):
        s_xy, g_xy = rng.uniform(lo, hi), rng.uniform(lo, hi)
        if np.linalg.norm(g_xy - s_xy) >= t.min_start_goal_dist:
            start = np.array([*s_xy, rng.uniform(*t.start_z_range)])
            goal = np.array([*g_xy, rng.uniform(*t.goal_z_range)])
            return start, goal
    raise LayoutError("could not sample start/goal; reduce task.min_start_goal_dist")


def _sample_shape(cfg: EnvConfig, rng: np.random.Generator) -> tuple[str, np.ndarray, float]:
    o = cfg.obstacles
    hz = rng.uniform(*o.height_range) / 2.0
    if rng.random() < o.box_fraction:
        hx, hy = rng.uniform(*o.box_half_extent_range, size=2)
        return "box", np.array([hx, hy, hz]), float(rng.uniform(-np.pi, np.pi))
    r = rng.uniform(*o.cylinder_radius_range)
    return "cylinder", np.array([r, r, hz]), 0.0


def _sample_xy(cfg: EnvConfig, rng: np.random.Generator, start: np.ndarray, goal: np.ndarray) -> np.ndarray:
    o = cfg.obstacles
    lo, hi = _arena_bounds(cfg)
    if rng.random() < o.path_bias:
        # near the start-goal segment: put obstacles where they actually matter
        s, g = start[:2], goal[:2]
        d = g - s
        normal = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        return s + rng.uniform(0.0, 1.0) * d + rng.normal(0.0, o.path_bias_std) * normal
    return rng.uniform(lo, hi)


def is_valid_placement(cfg: EnvConfig, xy: np.ndarray, radius: float, start: np.ndarray,
                       goal: np.ndarray, placed: list[Obstacle]) -> bool:
    """True if a footprint circle (xy, radius) satisfies all layout constraints."""
    o = cfg.obstacles
    lo, hi = _arena_bounds(cfg)
    if np.any(xy - radius < lo) or np.any(xy + radius > hi):
        return False
    if np.linalg.norm(xy - start[:2]) < radius + o.start_clear_radius:
        return False
    if np.linalg.norm(xy - goal[:2]) < radius + o.goal_clear_radius:
        return False
    for ob in placed:
        if np.linalg.norm(xy - ob.center[:2]) < radius + ob.footprint_radius + o.min_gap:
            return False
    return True


def sample_layout(cfg: EnvConfig, rng: np.random.Generator) -> Layout:
    """Sample a full episode layout from ``cfg`` using ``rng``."""
    start, goal = _sample_start_goal(cfg, rng)
    heading = float(np.arctan2(goal[1] - start[1], goal[0] - start[0]))
    if cfg.task.start_yaw == "toward_goal":
        noise = np.deg2rad(cfg.task.start_yaw_noise_deg)
        yaw = heading + float(rng.uniform(-noise, noise))
    else:
        yaw = float(rng.uniform(-np.pi, np.pi))
    yaw = float((yaw + np.pi) % (2 * np.pi) - np.pi)

    o = cfg.obstacles
    n = int(rng.integers(o.count_range[0], o.count_range[1] + 1))
    placed: list[Obstacle] = []
    for _ in range(n):
        kind, half, oyaw = _sample_shape(cfg, rng)
        radius = float(np.hypot(half[0], half[1])) if kind == "box" else float(half[0])
        for _ in range(o.max_place_attempts):
            xy = _sample_xy(cfg, rng, start, goal)
            if is_valid_placement(cfg, xy, radius, start, goal, placed):
                placed.append(Obstacle(kind, np.array([xy[0], xy[1], half[2]]), half, oyaw))
                break
    return Layout(start=start, goal=goal, start_yaw=yaw, obstacles=placed, requested_obstacles=n)


def spawn_obstacles(layout: Layout, client: int) -> list[int]:
    """Create static PyBullet bodies for the layout's obstacles; returns body ids."""
    ids = []
    for ob in layout.obstacles:
        if ob.kind == "box":
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=ob.half_extents.tolist(), physicsClientId=client)
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=ob.half_extents.tolist(), physicsClientId=client)
        else:
            r, h = float(ob.half_extents[0]), ob.height
            col = p.createCollisionShape(p.GEOM_CYLINDER, radius=r, height=h, physicsClientId=client)
            vis = p.createVisualShape(p.GEOM_CYLINDER, radius=r, length=h, physicsClientId=client)
        ids.append(p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=ob.center.tolist(),
            baseOrientation=p.getQuaternionFromEuler([0.0, 0.0, ob.yaw]),
            physicsClientId=client,
        ))
    return ids
