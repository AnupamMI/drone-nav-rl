#!/usr/bin/env python3
"""Grid-search the potential-field planner gains on the SELECTION seeds only.

    python scripts/tune_planner.py --env configs/env_easy.yaml [--base configs/planner_pf.yaml]

The held-out seed set is never touched here. Prints a ranked table and writes
results/final_eval/planner_tuning_<env stem>.csv with every config's result; the
row whose values equal the --base config is flagged is_base (the untuned
reference). Copy the chosen values into a planner config by hand (so the choice
is visible in git). Ranking: success, then fewer collisions, then fewer steps.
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
from eval.rollout import evaluate, make_pool, summarize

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
    ap.add_argument("--env", required=True, help="env config to tune on (e.g. configs/env_easy.yaml)")
    ap.add_argument("--base", default=None, help="planner config the grid modifies (default planner_pf.yaml)")
    args = ap.parse_args()
    ecfg = yaml.safe_load(Path(args.eval_config).read_text())
    env_path = Path(args.env) if Path(args.env).is_absolute() else REPO_ROOT / args.env
    env_cfg = load_env_config(env_path)
    sel = ecfg["seed_sets"]["selection"]
    seeds = list(range(sel["start"], sel["start"] + sel["count"]))
    base = load_pf_config(args.base)
    base_values = {k: getattr(getattr(base, k[0]), k[1]) for k in GRID}
    print(f"tuning on {env_path.name}, selection seeds {seeds[0]}..{seeds[-1]}, base {base_values}", flush=True)

    rows = []
    pool = make_pool(ecfg["n_workers"])
    try:
        for combo in itertools.product(*GRID.values()):
            values = dict(zip(GRID.keys(), combo))
            t0 = time.perf_counter()
            s = summarize(evaluate(env_cfg, PotentialFieldPolicy(with_values(base, values)), seeds, pool=pool))
            rows.append((values, s))
            print(" ".join(f"{k[1]}={v}" for k, v in values.items()),
                  f"-> success {s['success_rate']:.0%} collision {s['collision_rate']:.0%} "
                  f"timeout {s['timeout_rate']:.0%} ({time.perf_counter() - t0:.0f}s)", flush=True)
    finally:
        pool.shutdown()

    rows.sort(key=lambda r: (-r[1]["success_rate"], r[1]["collision_rate"], r[1]["mean_steps"]))
    out = REPO_ROOT / "results" / "final_eval" / f"planner_tuning_{env_path.stem}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank"] + [f"{s}.{k}" for s, k in GRID] +
                   ["is_base", "success", "collision", "oob", "timeout", "mean_steps", "path_eff_success"])
        for i, (values, s) in enumerate(rows, 1):
            w.writerow([i, *values.values(), int(values == base_values), s["success_rate"], s["collision_rate"],
                        s["out_of_bounds_rate"], s["timeout_rate"], f"{s['mean_steps']:.1f}",
                        f"{s['path_efficiency_success']:.3f}"])
    base_row = next((i, s) for i, (v, s) in enumerate(rows, 1) if v == base_values)
    print(f"\nbase (untuned) rank {base_row[0]}: success {base_row[1]['success_rate']:.0%}"
          f"\nbest on selection seeds: {rows[0][0]} -> {rows[0][1]['success_rate']:.0%}\nsaved {out}")


if __name__ == "__main__":
    main()
