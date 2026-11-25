#!/usr/bin/env python3
"""Grid-search the potential-field planner gains on the SELECTION seeds only.

    python scripts/tune_planner.py --env configs/env_easy.yaml [--base configs/planner_pf_untuned.yaml] [--reuse]

The held-out seed set is never touched here. Prints a ranked table and writes
results/final_eval/planner_tuning_<env stem>.csv with every config's result; the
row whose values equal the --base config is flagged is_base (the untuned
reference). With --reuse, configs already in that CSV are loaded instead of re-run
(evaluation is deterministic); the base row and the previous rank-1 row are still
re-run and must match the stored numbers exactly, else the script aborts.
Copy the chosen values into a planner config by hand (so the choice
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
    # 0.1 and 0.25 added after 0.5 won the first 3x3x2 grid at its lower edge
    ("repulsion", "gain"): [0.1, 0.25, 0.5, 1.5, 4.0],
    ("repulsion", "influence_dist"): [1.5, 2.0, 2.5],
    ("control", "lateral_gain"): [0.3, 0.6],
}


def with_values(cfg, values: dict):
    for (section, key), v in values.items():
        cfg = dataclasses.replace(cfg, **{section: dataclasses.replace(getattr(cfg, section), **{key: v})})
    return cfg


METRICS = {"success": "success_rate", "collision": "collision_rate", "oob": "out_of_bounds_rate",
           "timeout": "timeout_rate", "mean_steps": "mean_steps", "path_eff_success": "path_efficiency_success"}


def load_previous(path: Path) -> tuple[dict, tuple | None]:
    """Rows of an earlier tuning CSV keyed by grid values; also returns the rank-1 key."""
    if not path.exists():
        return {}, None
    prev, top = {}, None
    with path.open() as f:
        for r in csv.DictReader(f):
            key = tuple(float(r[f"{s}.{k}"]) for s, k in GRID)
            prev[key] = {m: float(r[c]) for c, m in METRICS.items()}
            if r["rank"] == "1":
                top = key
    return prev, top


def same(a: dict, b: dict) -> bool:
    # CSV stores mean_steps to 0.1 and path efficiency to 0.001
    return all(abs(a[m] - b[m]) <= (0.051 if m == "mean_steps" else 0.0006 if m == "path_efficiency_success"
                                    else 1e-9) for m in METRICS.values())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eval-config", default=str(REPO_ROOT / "configs" / "eval_final.yaml"))
    ap.add_argument("--env", required=True, help="env config to tune on (e.g. configs/env_easy.yaml)")
    ap.add_argument("--base", default=None, help="planner config the grid modifies (default planner_pf.yaml)")
    ap.add_argument("--reuse", action="store_true", help="load configs already in the output CSV (see docstring)")
    args = ap.parse_args()
    ecfg = yaml.safe_load(Path(args.eval_config).read_text())
    env_path = Path(args.env) if Path(args.env).is_absolute() else REPO_ROOT / args.env
    env_cfg = load_env_config(env_path)
    sel = ecfg["seed_sets"]["selection"]
    seeds = list(range(sel["start"], sel["start"] + sel["count"]))
    base = load_pf_config(args.base)
    base_values = {k: getattr(getattr(base, k[0]), k[1]) for k in GRID}
    print(f"tuning on {env_path.name}, selection seeds {seeds[0]}..{seeds[-1]}, base {base_values}", flush=True)

    out = REPO_ROOT / "results" / "final_eval" / f"planner_tuning_{env_path.stem}.csv"
    prev, prev_top = load_previous(out) if args.reuse else ({}, None)
    base_key = tuple(float(v) for v in base_values.values())
    rows = []
    pool = make_pool(ecfg["n_workers"])
    try:
        for combo in itertools.product(*GRID.values()):
            values = dict(zip(GRID.keys(), combo))
            key = tuple(float(v) for v in combo)
            if key in prev and key not in (base_key, prev_top):
                rows.append((values, prev[key]))
                print(" ".join(f"{k[1]}={v}" for k, v in values.items()), "-> reused", flush=True)
                continue
            t0 = time.perf_counter()
            s = summarize(evaluate(env_cfg, PotentialFieldPolicy(with_values(base, values)), seeds, pool=pool))
            if key in prev:
                ok = same(s, prev[key])
                print(f"  reproducibility check vs stored row: {'MATCH' if ok else 'MISMATCH'}", flush=True)
                if not ok:
                    raise SystemExit(f"re-run of {values} gave {s}, stored {prev[key]}; refusing to reuse rows")
            rows.append((values, s))
            print(" ".join(f"{k[1]}={v}" for k, v in values.items()),
                  f"-> success {s['success_rate']:.0%} collision {s['collision_rate']:.0%} "
                  f"timeout {s['timeout_rate']:.0%} ({time.perf_counter() - t0:.0f}s)", flush=True)
    finally:
        pool.shutdown()

    rows.sort(key=lambda r: (-r[1]["success_rate"], r[1]["collision_rate"], r[1]["mean_steps"]))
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
