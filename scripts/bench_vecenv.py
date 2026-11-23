#!/usr/bin/env python3
"""Benchmark DroneNavEnv throughput with stable-baselines3 vectorised envs.

Runs random actions through DummyVecEnv (1 env, in-process) and SubprocVecEnv
with N worker processes, and reports aggregate env steps/s. Depth rendering is on.

Usage:
    python scripts/bench_vecenv.py [--workers 1 2 4 8 12] [--seconds 20]
                                   [--csv results/bench_vecenv.csv]
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from envs.config import load_env_config
from envs.nav_env import DroneNavEnv


def make_env(config_path, seed):
    def _init():
        env = DroneNavEnv(load_env_config(config_path))
        env.reset(seed=seed)
        return env
    return _init


def bench(vec_cls, n: int, seconds: float, config_path, seed: int) -> tuple[float, int]:
    venv = vec_cls([make_env(config_path, seed + i) for i in range(n)])
    rng = np.random.default_rng(seed)
    venv.reset()
    for _ in range(20):  # warm-up: workers started, caches hot
        venv.step(rng.uniform(-1, 1, (n, 4)).astype(np.float32))
    steps, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        venv.step(rng.uniform(-1, 1, (n, 4)).astype(np.float32))  # auto-resets finished envs
        steps += n
    dt = time.perf_counter() - t0
    venv.close()
    return steps / dt, steps


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 6, 8, 10, 12])
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--csv", default="results/bench_vecenv.csv")
    args = ap.parse_args()

    print(f"CPU cores: {os.cpu_count()}, {args.seconds:.0f}s per setting, random actions, depth on\n")
    rows = []
    base, _ = bench(DummyVecEnv, 1, args.seconds, args.config, args.seed)
    rows.append(("DummyVecEnv", 1, base))
    print(f"{'vec env':>13} {'envs':>4} {'steps/s':>9} {'per env':>8} {'speed-up':>8}")
    print(f"{'DummyVecEnv':>13} {1:>4} {base:>9.1f} {base:>8.1f} {1.0:>7.2f}x")
    for n in args.workers:
        sps, _ = bench(SubprocVecEnv, n, args.seconds, args.config, args.seed)
        rows.append(("SubprocVecEnv", n, sps))
        print(f"{'SubprocVecEnv':>13} {n:>4} {sps:>9.1f} {sps / n:>8.1f} {sps / base:>7.2f}x")

    out = Path(args.csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["vec_env", "num_envs", "env_steps_per_s", "speedup_vs_single"])
        for name, n, sps in rows:
            w.writerow([name, n, f"{sps:.1f}", f"{sps / base:.2f}"])
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
