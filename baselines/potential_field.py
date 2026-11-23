"""Classical baseline: reactive artificial potential field on the depth image.

Fair comparison with the learned policy: it consumes the *same* observation
(normalised depth image + 7-d state vector), with no access to the obstacle list,
the map or privileged state.

Per step:
1. **Range scan.** For each image column take the nearest metric depth in a
   horizontal band around the optical centre (rows lower down mostly see the
   ground). With pinhole intrinsics ``f = (H/2) / tan(vfov/2)`` (square pixels),
   column ``u`` at eye-space depth ``z`` is the body-frame point
   ``(x, y) = (z, z * (cx - u) / f)``; columns left of centre are +y (left).
2. **Repulsion.** Every scan point closer than ``d0`` pushes the drone away with
   magnitude ``k_rep * (1/d - 1/d0) / d^2`` (Khatib's potential), averaged over
   the image columns so the gain does not depend on resolution.
3. **Attraction.** Pull towards the goal (body-frame goal vector from the state),
   unit length beyond ``saturation_dist`` and linear inside it.
4. **Commands.** Yaw towards the net force; fly forward only when roughly aligned,
   scaled down as the frontal clearance approaches ``stop_dist``; sidestep with
   the lateral component; track the goal altitude. If the frontal clearance is
   exhausted while the net force points straight ahead (attraction and repulsion
   cancel: the classic local minimum), turn towards the side with more free space.

Limitations (by design, they are what the comparison is about): the camera sees
90 deg forward only, the planner has no memory, so obstacles that leave the field
of view are forgotten, and potential fields have local minima.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from envs.config import REPO_ROOT, build_dataclass

DEFAULT_PF_CONFIG = REPO_ROOT / "configs" / "planner_pf.yaml"


@dataclass(frozen=True)
class ScanConfig:
    band_rows_above: int
    band_rows_below: int


@dataclass(frozen=True)
class RepulsionConfig:
    influence_dist: float
    gain: float


@dataclass(frozen=True)
class AttractionConfig:
    gain: float
    saturation_dist: float


@dataclass(frozen=True)
class ControlConfig:
    yaw_gain: float
    align_deg: float
    lateral_gain: float
    vertical_gain: float
    front_half_angle_deg: float
    stop_dist: float
    slow_dist: float
    escape_yaw: float


@dataclass(frozen=True)
class PFConfig:
    scan: ScanConfig
    repulsion: RepulsionConfig
    attraction: AttractionConfig
    control: ControlConfig


def load_pf_config(path: str | Path | None = None) -> PFConfig:
    return build_dataclass(PFConfig, yaml.safe_load(Path(path or DEFAULT_PF_CONFIG).read_text()))


class PotentialFieldPlanner:
    """Stateless planner bound to a camera geometry: ``act(obs) -> action``."""

    def __init__(self, cfg: PFConfig, img_w: int, img_h: int, vfov_deg: float, max_range: float,
                 goal_scale: float):
        self.cfg = cfg
        self.max_range = max_range
        self.goal_scale = goal_scale
        cy = img_h / 2.0
        self.rows = slice(max(int(round(cy)) - cfg.scan.band_rows_above, 0),
                          min(int(round(cy)) + cfg.scan.band_rows_below, img_h))
        f = (img_h / 2.0) / np.tan(np.deg2rad(vfov_deg) / 2.0)
        u = np.arange(img_w) + 0.5
        self.lateral_per_depth = (img_w / 2.0 - u) / f          # y / z for each column (+ = left)
        self.bearing = np.arctan(self.lateral_per_depth)          # column bearing (+ = left)
        self.front = np.abs(self.bearing) <= np.deg2rad(cfg.control.front_half_angle_deg)
        self.left = self.bearing > 0

    def scan(self, depth_norm: np.ndarray) -> np.ndarray:
        """Nearest metric depth per column in the horizon band, shape (W,)."""
        return depth_norm[self.rows, :].min(axis=0).astype(np.float64) * self.max_range

    def forces(self, depth_norm: np.ndarray, goal_body: np.ndarray):
        c = self.cfg
        z = self.scan(depth_norm)
        pts = np.stack([z, z * self.lateral_per_depth], axis=1)    # (W, 2) body-frame xy
        d = np.linalg.norm(pts, axis=1)
        d0 = c.repulsion.influence_dist
        near = (d < d0) & (z < self.max_range * 0.999)              # max-range readings = free space
        f_rep = np.zeros(2)
        if np.any(near):
            dn = np.maximum(d[near], 1e-3)
            mag = c.repulsion.gain * (1.0 / dn - 1.0 / d0) / dn**2
            f_rep = -(mag[:, None] * pts[near] / dn[:, None]).sum(axis=0) / len(z)
        g = goal_body[:2]
        gn = np.linalg.norm(g)
        f_att = c.attraction.gain * g / max(gn, c.attraction.saturation_dist)
        return f_att, f_rep, z

    def act(self, obs: dict) -> np.ndarray:
        c = self.cfg.control
        depth = obs["depth"][-1]                                    # most recent frame
        goal_body = obs["state"][:3].astype(np.float64) * self.goal_scale
        f_att, f_rep, z = self.forces(depth, goal_body)
        f = f_att + f_rep
        heading = float(np.arctan2(f[1], f[0]))
        front = float(z[self.front].min())
        speed = float(np.clip((front - c.stop_dist) / (c.slow_dist - c.stop_dist), 0.0, 1.0))

        yaw = c.yaw_gain * heading
        if speed == 0.0 and abs(heading) < np.deg2rad(c.align_deg):
            # frontal deadlock: turn towards the side with more free space
            side = 1.0 if z[self.left].mean() >= z[~self.left].mean() else -1.0
            yaw = side * c.escape_yaw
        fwd = speed * max(np.cos(heading), 0.0) if abs(heading) < np.deg2rad(c.align_deg) else 0.0
        fn = np.linalg.norm(f)
        lat = c.lateral_gain * (f[1] / fn if fn > 1e-9 else 0.0)
        vz = c.vertical_gain * goal_body[2]
        return np.clip(np.array([fwd, lat, vz, yaw], dtype=np.float32), -1.0, 1.0)


class PotentialFieldPolicy:
    """Picklable policy factory for ``eval.rollout.evaluate``."""

    def __init__(self, cfg: PFConfig):
        self.cfg = cfg

    def __call__(self, env):
        cam = env.cfg.camera
        planner = PotentialFieldPlanner(self.cfg, cam.width, cam.height, cam.fov_deg, cam.max_range,
                                        env.cfg.observation.goal_scale)
        return planner.act
