#!/usr/bin/env python3
"""Reference baselines on the fixed eval seeds: random actions and fly-straight-at-goal.

These set the bar a learned policy must beat. Seeds come from the train config's
eval section, so the numbers are directly comparable with the PPO eval curve.

Usage:
    python scripts/eval_baselines.py [--train-config configs/train_default.yaml]
                                     [--env-config configs/env_easy.yaml]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from agents.config import load_train_config
from baselines.simple import GoToGoalPolicy, RandomPolicy
from envs.config import load_env_config
from eval.rollout import evaluate, format_summary, summarize


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train-config", default=None, help="override of configs/train_default.yaml")
    ap.add_argument("--env-config", default=None, help="default: the train config's env_config")
    ap.add_argument("--yaw-gain", type=float, default=2.0, help="go-to-goal bearing P gain [1/rad]")
    ap.add_argument("--align-deg", type=float, default=30.0, help="go-to-goal: fly forward only within this bearing")
    ap.add_argument("--out", default=None, help="JSON output (default results/baselines_<env>.json)")
    args = ap.parse_args()

    tcfg = load_train_config(args.train_config)
    env_path = Path(args.env_config) if args.env_config else tcfg.env_config_path
    env_cfg = load_env_config(env_path)
    seeds = tcfg.eval_seeds()
    print(f"env: {env_path.name}, {len(seeds)} eval seeds [{seeds[0]}..{seeds[-1]}], "
          f"{tcfg.eval.n_workers} workers\n")

    import numpy as np
    policies = {
        "random": RandomPolicy(seed=0),
        "go_to_goal": GoToGoalPolicy(yaw_gain=args.yaw_gain, align_threshold_rad=float(np.deg2rad(args.align_deg))),
    }
    summary = {}
    for name, factory in policies.items():
        t0 = time.perf_counter()
        res = evaluate(env_cfg, factory, seeds, n_workers=tcfg.eval.n_workers)
        s = summarize(res)
        summary[name] = s
        print(format_summary(name, s) + f"   ({time.perf_counter() - t0:.1f}s)")

    out = Path(args.out or f"results/baselines_{env_path.stem}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"env_config": str(env_path.name), "eval_seeds": [seeds[0], seeds[-1]],
                               "results": summary}, indent=2))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
