#!/usr/bin/env python3
"""Grid-search the potential-field planner gains on the SELECTION seeds only.

    python scripts/tune_planner.py [--eval-config configs/eval_final.yaml]

The held-out seed set is never touched here. Prints a ranked table and writes
results/final_eval/planner_tuning.csv; copy the chosen values into
configs/planner_pf.yaml by hand (so the choice is visible in git).
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import itertools
import time
from pathlib import Path

import yaml

from baselines.potential_field import PotentialFieldPolicy, load_pf_config
from envs.config import REPO_ROOT, load_env_config
from eval.rollout import evaluate, summarize

GRID = {  # (section, key): candidate values
    ("repulsion", "gain"): [0.5, 1.5, 4.0],
    ("repulsion", "influence_dist"): [1.5, 2.0, 2.5],
    ("control", "lateral_gain"): [0.3, 0.6],
}


def with_values(cfg, values: dict):
    for (section, key), v in values.items():
        cfg = dataclasses.replace(cfg, **{section: dataclasses.replace(getattr(cfg, section), **{key: v})})
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eval-config", default=str(REPO_ROOT / "configs" / "eval_final.yaml"))
    args = ap.parse_args()
    ecfg = yaml.safe_load(Path(args.eval_config).read_text())
    env_cfg = load_env_config(REPO_ROOT / ecfg["env_config"])
    sel = ecfg["seed_sets"]["selection"]
    seeds = list(range(sel["start"], sel["start"] + sel["count"]))
    base = load_pf_config()

    rows = []
    for combo in itertools.product(*GRID.values()):
        values = dict(zip(GRID.keys(), combo))
        t0 = time.perf_counter()
        s = summarize(evaluate(env_cfg, PotentialFieldPolicy(with_values(base, values)), seeds,
                               n_workers=ecfg["n_workers"]))
        rows.append((values, s))
        print(" ".join(f"{k[1]}={v}" for k, v in values.items()),
              f"-> success {s['success_rate']:.0%} collision {s['collision_rate']:.0%} "
              f"timeout {s['timeout_rate']:.0%} ({time.perf_counter() - t0:.0f}s)", flush=True)

    rows.sort(key=lambda r: (r[1]["success_rate"], -r[1]["mean_steps"]), reverse=True)
    out = REPO_ROOT / "results" / "final_eval" / "planner_tuning.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([f"{s}.{k}" for s, k in GRID] + ["success", "collision", "oob", "timeout", "mean_steps"])
        for values, s in rows:
            w.writerow([*values.values(), s["success_rate"], s["collision_rate"], s["out_of_bounds_rate"],
                        s["timeout_rate"], f"{s['mean_steps']:.1f}"])
    print(f"\nbest on selection seeds: {rows[0][0]} -> {rows[0][1]['success_rate']:.0%}\nsaved {out}")


if __name__ == "__main__":
    main()
