"""Typed, strict configuration for the navigation environment.

All values come from YAML (``configs/env_default.yaml``); these dataclasses only
declare structure and types. ``load_env_config`` deep-merges optional override
files / dicts onto the defaults and rejects unknown or missing keys, so typos in a
config fail loudly instead of silently falling back to a default.
"""
from __future__ import annotations

import copy
import dataclasses
import types
import typing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_CONFIG = REPO_ROOT / "configs" / "env_default.yaml"

Range = tuple[float, float]


@dataclass(frozen=True)
class SimConfig:
    drone_model: str
    pyb_freq: int
    pid_freq: int
    policy_freq: int
    max_episode_s: float


@dataclass(frozen=True)
class ArenaConfig:
    size_xy: Range
    height: float
    margin: float


@dataclass(frozen=True)
class TaskConfig:
    start_z_range: Range
    goal_z_range: Range
    min_start_goal_dist: float
    success_radius: float
    start_yaw: str
    start_yaw_noise_deg: float
    max_sample_attempts: int


@dataclass(frozen=True)
class ObstacleConfig:
    count_range: tuple[int, int]
    box_fraction: float
    box_half_extent_range: Range
    cylinder_radius_range: Range
    height_range: Range
    min_gap: float
    start_clear_radius: float
    goal_clear_radius: float
    path_bias: float
    path_bias_std: float
    max_place_attempts: int


@dataclass(frozen=True)
class CameraConfig:
    width: int
    height: int
    fov_deg: float
    near: float
    max_range: float
    mount_offset: tuple[float, float, float]
    mount_pitch_deg: float
    shadow: bool
    frame_stack: int
    noise_std_base: float
    noise_std_quad: float
    dropout_prob: float
    dropout_value: float


@dataclass(frozen=True)
class ActionConfig:
    max_vel_forward: float
    max_vel_lateral: float
    max_vel_vertical: float
    max_yaw_rate: float


@dataclass(frozen=True)
class ObservationConfig:
    goal_scale: float
    vel_scale: float
    yaw_rate_scale: float


@dataclass(frozen=True)
class RewardConfig:
    progress: float
    time: float
    smoothness: float
    collision: float
    out_of_bounds: float
    success: float


@dataclass(frozen=True)
class EnvConfig:
    seed: int
    sim: SimConfig
    arena: ArenaConfig
    task: TaskConfig
    obstacles: ObstacleConfig
    camera: CameraConfig
    action: ActionConfig
    observation: ObservationConfig
    reward: RewardConfig

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def __post_init__(self) -> None:
        _validate(self)


class ConfigError(ValueError):
    """Raised for malformed or inconsistent configuration."""


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = copy.deepcopy(dict(base))
    for key, val in override.items():
        if isinstance(val, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def build_dataclass(cls: type, data: Any, where: str = "") -> Any:
    """Build dataclass ``cls`` from a mapping, strictly (no missing / extra keys)."""
    if not isinstance(data, Mapping):
        raise ConfigError(f"{where or 'config'}: expected a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    extra, missing = set(data) - names, names - set(data)
    if extra:
        raise ConfigError(f"{where or 'config'}: unknown key(s) {sorted(extra)}")
    if missing:
        raise ConfigError(f"{where or 'config'}: missing key(s) {sorted(missing)}")
    kwargs = {}
    for name in names:
        typ, val, key = hints[name], data[name], f"{where}.{name}" if where else name
        if dataclasses.is_dataclass(typ):
            kwargs[name] = build_dataclass(typ, val, key)
        elif typing.get_origin(typ) is tuple:
            args = typing.get_args(typ)
            if len(args) == 2 and args[1] is Ellipsis:  # tuple[X, ...]: any length
                if not isinstance(val, (list, tuple)):
                    raise ConfigError(f"{key}: expected a list, got {val!r}")
                kwargs[name] = tuple(_coerce(args[0], v, key) for v in val)
                continue
            if not isinstance(val, (list, tuple)) or len(val) != len(args):
                raise ConfigError(f"{key}: expected a list of {len(args)} values, got {val!r}")
            kwargs[name] = tuple(_coerce(a, v, key) for a, v in zip(args, val))
        else:
            kwargs[name] = _coerce(typ, val, key)
    return cls(**kwargs)


def _coerce(typ: type, val: Any, key: str) -> Any:
    origin = typing.get_origin(typ)
    if origin in (typing.Union, types.UnionType):  # Optional[X] written as `X | None`
        args = [a for a in typing.get_args(typ) if a is not type(None)]
        if len(args) != 1:
            raise ConfigError(f"{key}: unsupported union type {typ}")
        return None if val is None else _coerce(args[0], val, key)
    if typ is bool:
        if not isinstance(val, bool):
            raise ConfigError(f"{key}: expected true/false, got {val!r}")
        return val
    if typ is int:
        if isinstance(val, bool) or not isinstance(val, int):
            raise ConfigError(f"{key}: expected an integer, got {val!r}")
        return val
    if typ is float:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ConfigError(f"{key}: expected a number, got {val!r}")
        return float(val)
    if typ is str:
        if not isinstance(val, str):
            raise ConfigError(f"{key}: expected a string, got {val!r}")
        return val
    raise ConfigError(f"{key}: unsupported type {typ}")


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)


def _validate(c: EnvConfig) -> None:
    s = c.sim
    _check(s.pyb_freq % s.pid_freq == 0, "sim.pid_freq must divide sim.pyb_freq")
    _check(s.pid_freq % s.policy_freq == 0, "sim.policy_freq must divide sim.pid_freq")
    _check(s.max_episode_s > 0, "sim.max_episode_s must be > 0")
    ranges = {
        "task.start_z_range": c.task.start_z_range,
        "task.goal_z_range": c.task.goal_z_range,
        "obstacles.count_range": c.obstacles.count_range,
        "obstacles.box_half_extent_range": c.obstacles.box_half_extent_range,
        "obstacles.cylinder_radius_range": c.obstacles.cylinder_radius_range,
        "obstacles.height_range": c.obstacles.height_range,
    }
    for name, (lo, hi) in ranges.items():
        _check(0 <= lo <= hi, f"{name} must satisfy 0 <= low <= high, got {(lo, hi)}")
    inner = [L - 2 * c.arena.margin for L in c.arena.size_xy]
    _check(min(inner) > 0, "arena.margin leaves no usable area")
    _check(c.task.min_start_goal_dist < float(sum(v * v for v in inner)) ** 0.5,
           "task.min_start_goal_dist is larger than the usable arena diagonal")
    _check(c.task.start_z_range[1] < c.arena.height and c.task.goal_z_range[1] < c.arena.height,
           "start/goal altitude must be below arena.height")
    _check(c.task.start_yaw in ("toward_goal", "random"), "task.start_yaw must be toward_goal|random")
    _check(0.0 <= c.obstacles.box_fraction <= 1.0, "obstacles.box_fraction must be in [0, 1]")
    _check(0.0 <= c.obstacles.path_bias <= 1.0, "obstacles.path_bias must be in [0, 1]")
    cam = c.camera
    _check(0 < cam.near < cam.max_range, "camera: need 0 < near < max_range")
    _check(cam.width > 0 and cam.height > 0 and cam.frame_stack >= 1, "camera: bad size/frame_stack")
    _check(0.0 <= cam.dropout_prob <= 1.0, "camera.dropout_prob must be in [0, 1]")
    _check(0.0 <= cam.dropout_value <= 1.0, "camera.dropout_value must be in [0, 1]")
    a = c.action
    _check(min(a.max_vel_forward, a.max_vel_lateral, a.max_vel_vertical, a.max_yaw_rate) > 0,
           "action: max speeds must be > 0")
    o = c.observation
    _check(min(o.goal_scale, o.vel_scale, o.yaw_rate_scale) > 0, "observation: scales must be > 0")


def load_env_config(
    path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> EnvConfig:
    """Load the default env config, then merge ``path`` (YAML) and ``overrides`` onto it.

    ``path`` may contain only the keys it changes. If the YAML file has a top-level
    ``env:`` section (e.g. a combined training config), only that section is used.
    """
    data = yaml.safe_load(DEFAULT_ENV_CONFIG.read_text())
    if path is not None:
        user = yaml.safe_load(Path(path).read_text()) or {}
        if "env" in user and isinstance(user["env"], Mapping):
            user = user["env"]
        data = deep_merge(data, user)
    if overrides:
        data = deep_merge(data, overrides)
    return build_dataclass(EnvConfig, data)
