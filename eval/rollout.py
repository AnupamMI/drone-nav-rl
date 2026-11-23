"""Deterministic evaluation on fixed seeds, optionally across worker processes.

A *policy factory* is a picklable callable ``factory(env) -> policy_fn`` where
``policy_fn(obs) -> action``. It is called once per worker process, so heavy
objects (a torch network) are built in the worker, not pickled per episode.
Results are identical for any number of workers because each episode is fully
determined by its seed and the (deterministic) policy.
"""
from __future__ import annotations

import multiprocessing as mp
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from envs.config import EnvConfig

REASONS = ("success", "collision", "out_of_bounds", "timeout")


@dataclass
class EpisodeResult:
    seed: int
    reason: str
    steps: int
    ret: float
    path_length: float
    straight_dist: float           # shortest possible path: start -> success sphere, 3D
    terms: dict[str, float]
    path: np.ndarray | None = None  # (T, 3) positions if recorded
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def success(self) -> bool:
        return self.reason == "success"


def run_episode(env, policy_fn: Callable, seed: int, record_path: bool = False) -> EpisodeResult:
    obs, info = env.reset(seed=seed)
    start = np.asarray(info["position"], dtype=np.float64)
    goal = env.layout.goal
    terms = {k: 0.0 for k in info["reward_terms"]}
    path = [start]
    ret, length, last = 0.0, 0.0, start
    while True:
        obs, r, term, trunc, info = env.step(policy_fn(obs))
        ret += r
        for k, v in info["reward_terms"].items():
            terms[k] += v
        pos = np.asarray(info["position"], dtype=np.float64)
        length += float(np.linalg.norm(pos - last))
        last = pos
        if record_path:
            path.append(pos)
        if term or trunc:
            break
    return EpisodeResult(
        seed=seed, reason=info["termination_reason"], steps=info["step"], ret=ret,
        path_length=length,
        straight_dist=max(float(np.linalg.norm(goal - start)) - env.cfg.task.success_radius, 0.0), terms=terms,
        path=np.array(path) if record_path else None,
    )


def _worker(env_cfg: EnvConfig, factory: Callable, seeds: Sequence[int], record_path: bool) -> list[EpisodeResult]:
    from envs.nav_env import DroneNavEnv

    try:
        import torch
        torch.set_num_threads(1)  # one core per worker; avoid oversubscription
    except ImportError:
        pass
    env = DroneNavEnv(env_cfg)
    try:
        policy_fn = factory(env)
        return [run_episode(env, policy_fn, s, record_path) for s in seeds]
    finally:
        env.close()


def evaluate(env_cfg: EnvConfig, factory: Callable, seeds: Sequence[int], n_workers: int = 1,
             record_path: bool = False, pool: ProcessPoolExecutor | None = None) -> list[EpisodeResult]:
    """Run one deterministic episode per seed; results are returned in seed order."""
    seeds = list(seeds)
    if n_workers <= 1 and pool is None:
        return _worker(env_cfg, factory, seeds, record_path)
    n = pool._max_workers if pool is not None else n_workers
    chunks = [seeds[i::n] for i in range(n) if seeds[i::n]]
    own = pool is None
    pool = pool or make_pool(n_workers)
    try:
        futures = [pool.submit(_worker, env_cfg, factory, c, record_path) for c in chunks]
        by_seed = {r.seed: r for f in futures for r in f.result()}
    finally:
        if own:
            pool.shutdown()
    return [by_seed[s] for s in seeds]


def make_pool(n_workers: int) -> ProcessPoolExecutor:
    # forkserver: safe with CUDA initialised in the parent, cheaper than spawn
    return ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("forkserver"))


def summarize(results: Sequence[EpisodeResult]) -> dict[str, float]:
    n = len(results)
    counts = Counter(r.reason for r in results)
    succ = [r for r in results if r.success]
    out = {f"{k}_rate": counts.get(k, 0) / n for k in REASONS}
    out.update({
        "n_episodes": n,
        "mean_return": float(np.mean([r.ret for r in results])),
        "mean_steps": float(np.mean([r.steps for r in results])),
        "mean_path_length": float(np.mean([r.path_length for r in results])),
        # path efficiency over successful episodes: straight-line / flown (1 = perfect)
        "mean_path_length_success": float(np.mean([r.path_length for r in succ])) if succ else float("nan"),
        "path_efficiency_success": float(np.mean([r.straight_dist / max(r.path_length, 1e-6) for r in succ]))
        if succ else float("nan"),
    })
    return out


def format_summary(name: str, s: dict[str, float]) -> str:
    return (f"{name:<14} success {s['success_rate']:6.1%}  collision {s['collision_rate']:6.1%}  "
            f"oob {s['out_of_bounds_rate']:6.1%}  timeout {s['timeout_rate']:6.1%}  "
            f"return {s['mean_return']:7.2f}  steps {s['mean_steps']:6.1f}  "
            f"path(succ) {s['mean_path_length_success']:5.2f} m  eff {s['path_efficiency_success']:.2f}")
