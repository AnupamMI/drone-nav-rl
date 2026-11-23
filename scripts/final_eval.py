#!/usr/bin/env python3
"""Final evaluation: every policy x every seed set, plus the "blocked path" subset.

    python scripts/final_eval.py [--config configs/eval_final.yaml] [--env configs/env_default.yaml]
                                 [--only name1,name2]

--env overrides the config's env_config. A planner ``config`` path may contain
``{env}``, replaced by the env config's stem (e.g. env_easy), so each env can use
the planner gains tuned on that env's selection seeds.

Writes to results/final_eval/<env config stem>/:
    episodes.csv   one row per (policy, seed set, seed): outcome, steps, path, blocked flag
    summary.json   aggregate metrics per policy and seed set (all / blocked / clear)
    summary.md     the same as Markdown tables, with 95% Wilson intervals on success
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import yaml

from baselines.potential_field import PotentialFieldPolicy, load_pf_config
from baselines.simple import GoToGoalPolicy, RandomPolicy
from envs.config import REPO_ROOT, load_env_config
from eval.layout_metrics import blocks_straight_path, layout_for_seed
from eval.rollout import evaluate, summarize

POLICY_TYPES = ("random", "go_to_goal", "potential_field", "ppo")


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def build_factory(spec: dict, env_stem: str):
    t = spec["type"]
    if t == "random":
        return RandomPolicy(seed=int(spec["seed"]))
    if t == "go_to_goal":
        return GoToGoalPolicy(yaw_gain=float(spec["yaw_gain"]), align_threshold_rad=math.radians(spec["align_deg"]))
    if t == "potential_field":
        return PotentialFieldPolicy(load_pf_config(resolve(spec["config"].format(env=env_stem))))
    if t == "ppo":
        from stable_baselines3 import PPO

        from eval.onnx_policy import OnnxPolicyFactory
        return OnnxPolicyFactory.from_sb3_policy(PPO.load(resolve(spec["path"]), device="cpu").policy)
    raise ValueError(f"unknown policy type {t!r}; expected one of {POLICY_TYPES}")


def validate(cfg: dict) -> None:
    required = {"env_config", "n_workers", "blocking_margin", "seed_sets", "policies"}
    if set(cfg) != required:
        raise ValueError(f"eval config keys must be exactly {sorted(required)}, got {sorted(cfg)}")
    ranges = sorted((s["start"], s["start"] + s["count"], n) for n, s in cfg["seed_sets"].items())
    for (a0, a1, an), (b0, _, bn) in zip(ranges, ranges[1:]):
        if b0 < a1:
            raise ValueError(f"seed sets {an} and {bn} overlap")
    from agents.config import load_train_config
    train_limit = load_train_config().eval.seeds_start
    if ranges[0][0] < train_limit:
        raise ValueError(f"eval seeds must be >= {train_limit} (training seeds are below it)")
    names = [p["name"] for p in cfg["policies"]]
    if len(set(names)) != len(names):
        raise ValueError("duplicate policy names")
    for p in cfg["policies"]:
        if p["type"] not in POLICY_TYPES:
            raise ValueError(f"{p['name']}: unknown type {p['type']}")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(centre - half, 0.0), min(centre + half, 1.0)   # clamp float round-off (-1e-17 at k=0)


def subset_summary(results, mask) -> dict:
    sub = [r for r, m in zip(results, mask) if m]
    if not sub:
        return {"n_episodes": 0}
    s = summarize(sub)
    k = sum(r.success for r in sub)
    s["success_ci95"] = wilson(k, len(sub))
    return s


def fmt_rate(s: dict) -> str:
    if not s.get("n_episodes"):
        return "–"
    lo, hi = s["success_ci95"]
    return f"{s['success_rate']:.1%} [{lo:.0%}, {hi:.0%}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "eval_final.yaml"))
    ap.add_argument("--env", default=None, help="env config overriding the eval config's env_config")
    ap.add_argument("--only", default=None, help="comma-separated policy names to run")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.env:
        cfg["env_config"] = args.env
    validate(cfg)
    env_stem = Path(cfg["env_config"]).stem
    env_cfg = load_env_config(resolve(cfg["env_config"]))
    policies = cfg["policies"]
    if args.only:
        keep = set(args.only.split(","))
        policies = [p for p in policies if p["name"] in keep]
        if missing := keep - {p["name"] for p in policies}:
            raise SystemExit(f"unknown policy names: {sorted(missing)}")
    out = Path(args.out) if args.out else REPO_ROOT / "results" / "final_eval" / env_stem
    out.mkdir(parents=True, exist_ok=True)

    seed_sets = {n: list(range(s["start"], s["start"] + s["count"])) for n, s in cfg["seed_sets"].items()}
    blocked = {n: [blocks_straight_path(layout_for_seed(env_cfg, s), cfg["blocking_margin"]) for s in seeds]
               for n, seeds in seed_sets.items()}
    for n in seed_sets:
        print(f"seed set {n}: {len(seed_sets[n])} seeds, {sum(blocked[n])} with a blocked straight path")

    summary: dict = {}
    rows = []
    for spec in policies:
        factory = build_factory(spec, env_stem)
        summary[spec["name"]] = {}
        for set_name, seeds in seed_sets.items():
            t0 = time.perf_counter()
            res = evaluate(env_cfg, factory, seeds, n_workers=cfg["n_workers"])
            mask = blocked[set_name]
            summary[spec["name"]][set_name] = {
                "all": subset_summary(res, [True] * len(res)),
                "blocked": subset_summary(res, mask),
                "clear": subset_summary(res, [not m for m in mask]),
            }
            for r, b in zip(res, mask):
                rows.append([spec["name"], set_name, r.seed, r.reason, r.steps, f"{r.ret:.3f}",
                             f"{r.path_length:.3f}", f"{r.straight_dist:.3f}", int(b)])
            a = summary[spec["name"]][set_name]["all"]
            print(f"{spec['name']:<18} {set_name:<9} success {fmt_rate(a):<20} collision {a['collision_rate']:6.1%}"
                  f"  blocked-path success {fmt_rate(summary[spec['name']][set_name]['blocked'])}"
                  f"  ({time.perf_counter() - t0:.0f}s)", flush=True)

    with (out / "episodes.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy", "seed_set", "seed", "reason", "steps", "return", "path_length", "min_path", "blocked"])
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps({"config": cfg, "results": summary}, indent=2, default=float))

    lines = [f"# Final evaluation: {Path(args.config).name} (env {Path(cfg['env_config']).name})", "",
             "Deterministic policies, one episode per seed. Success shown with a 95% Wilson interval. "
             "'Blocked' = an obstacle footprint (+ blocking_margin) intersects the straight start->goal segment.",
             ""]
    for set_name, seeds in seed_sets.items():
        nb = sum(blocked[set_name])
        lines += [f"## {set_name}: {len(seeds)} seeds ({nb} with a blocked straight path)", "",
                  "| Policy | Success [95% CI] | Collision | OOB | Timeout | Mean steps | Path eff. | "
                  f"Blocked-path success (n={nb}) | Clear-path success (n={len(seeds) - nb}) |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for name in summary:
            s = summary[name][set_name]
            a = s["all"]
            lines.append(f"| {name} | {fmt_rate(a)} | {a['collision_rate']:.1%} | {a['out_of_bounds_rate']:.1%} | "
                         f"{a['timeout_rate']:.1%} | {a['mean_steps']:.0f} | {a['path_efficiency_success']:.2f} | "
                         f"{fmt_rate(s['blocked'])} | {fmt_rate(s['clear'])} |")
        lines.append("")
    (out / "summary.md").write_text("\n".join(lines))
    print(f"\nsaved {out}/episodes.csv, summary.json, summary.md")


if __name__ == "__main__":
    main()
