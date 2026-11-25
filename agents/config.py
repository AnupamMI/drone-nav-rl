"""Typed, strict training configuration (``configs/train_default.yaml``).

Same rules as the env config: every value lives in YAML, overrides are deep-merged,
and unknown or missing keys are errors.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from envs.config import REPO_ROOT, ConfigError, build_dataclass, deep_merge

DEFAULT_TRAIN_CONFIG = REPO_ROOT / "configs" / "train_default.yaml"


@dataclass(frozen=True)
class PPOConfig:
    n_steps: int
    batch_size: int
    n_epochs: int
    learning_rate: float
    gamma: float
    gae_lambda: float
    clip_range: float
    ent_coef: float
    vf_coef: float
    max_grad_norm: float
    target_kl: float | None
    lr_schedule: str


@dataclass(frozen=True)
class PolicyConfig:
    cnn_channels: tuple[int, int, int]
    cnn_kernels: tuple[int, int, int]
    cnn_strides: tuple[int, int, int]
    cnn_out_dim: int
    state_hidden: tuple[int, int]
    pi_hidden: tuple[int, int]
    vf_hidden: tuple[int, int]
    log_std_init: float


@dataclass(frozen=True)
class EvalConfig:
    freq_steps: int
    seeds_start: int
    n_episodes: int
    n_workers: int
    extra_envs: tuple[str, ...]


@dataclass(frozen=True)
class CurriculumConfig:
    stage_envs: tuple[str, ...]
    stage_starts: tuple[int, ...]
    prev_stage_fraction: float


@dataclass(frozen=True)
class TrainConfig:
    env_config: str
    seed: int
    n_envs: int
    total_timesteps: int
    device: str
    normalize_reward: bool
    train_seed_block: int
    checkpoint_freq_steps: int
    stats_window: int
    ppo: PPOConfig
    policy: PolicyConfig
    eval: EvalConfig
    curriculum: CurriculumConfig

    def __post_init__(self) -> None:
        rollout = self.ppo.n_steps * self.n_envs
        if rollout % self.ppo.batch_size != 0:
            raise ConfigError(f"ppo.batch_size ({self.ppo.batch_size}) must divide "
                              f"n_steps * n_envs ({rollout})")
        if self.ppo.lr_schedule not in ("constant", "linear"):
            raise ConfigError("ppo.lr_schedule must be constant|linear")
        if self.ppo.target_kl is not None and self.ppo.target_kl <= 0:
            raise ConfigError("ppo.target_kl must be > 0 or null")
        if self.n_envs < 1 or self.eval.n_workers < 1:
            raise ConfigError("n_envs and eval.n_workers must be >= 1")
        c = self.curriculum
        if c.stage_envs:
            from agents.curriculum import StageSchedule
            try:
                StageSchedule(tuple(c.stage_envs), c.stage_starts, c.prev_stage_fraction)
            except ValueError as e:
                raise ConfigError(str(e)) from None
            if c.stage_starts[-1] >= self.total_timesteps:
                raise ConfigError("curriculum: every stage must start before total_timesteps")
        elif c.stage_starts:
            raise ConfigError("curriculum: stage_starts given without stage_envs")
        if (self.seed + 1) * self.train_seed_block > self.eval.seeds_start:
            raise ConfigError("training seed block overlaps eval.seeds_start; lower seed or "
                              "train_seed_block, or raise eval.seeds_start")

    @property
    def env_config_path(self) -> Path:
        p = Path(self.env_config)
        return p if p.is_absolute() else REPO_ROOT / p

    @property
    def has_curriculum(self) -> bool:
        return bool(self.curriculum.stage_envs)

    def schedule(self):
        """StageSchedule named by env config stem (e.g. env_easy, env_medium, env_default)."""
        from agents.curriculum import StageSchedule
        c = self.curriculum
        return StageSchedule(tuple(resolve_path(e).stem for e in c.stage_envs), c.stage_starts,
                             c.prev_stage_fraction)

    def eval_seeds(self) -> list[int]:
        return list(range(self.eval.seeds_start, self.eval.seeds_start + self.eval.n_episodes))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def load_train_config(path: str | Path | None = None,
                      overrides: Mapping[str, Any] | None = None) -> TrainConfig:
    data = yaml.safe_load(DEFAULT_TRAIN_CONFIG.read_text())
    if path is not None:
        data = deep_merge(data, yaml.safe_load(Path(path).read_text()) or {})
    if overrides:
        data = deep_merge(data, overrides)
    return build_dataclass(TrainConfig, data)


class LinearSchedule:
    """SB3 learning-rate schedule: ``initial * progress_remaining`` (1 -> 0 over training).

    A class (not a lambda) so saved models record a readable, picklable schedule.
    """

    def __init__(self, initial: float):
        self.initial = initial

    def __call__(self, progress_remaining: float) -> float:
        # SB3 trains in whole rollouts, so num_timesteps can overshoot total_timesteps
        # and progress_remaining goes slightly negative; never return a negative LR
        # (easy_ppo_s0_stable's last update used -1.06e-6 before this clamp).
        return self.initial * max(progress_remaining, 0.0)

    def __repr__(self) -> str:
        return f"LinearSchedule({self.initial})"


def make_lr_schedule(p: PPOConfig):
    return LinearSchedule(p.learning_rate) if p.lr_schedule == "linear" else p.learning_rate
