#!/usr/bin/env python3
"""Post-run analysis: learning curve and top-down trajectories of eval episodes.

    python scripts/plot_run.py runs/easy_ppo_s0 [--model best_model.zip] [--n-episodes 5]

Writes to results/<run>/:
    learning_curve.png        eval success rate vs steps (+ baselines) and termination breakdown
    eval_trajectories.png     top-down paths of the first N eval seeds (deterministic policy)
    eval_episodes.csv         per-episode outcome / steps / path length / reward terms
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

from envs.config import REPO_ROOT, EnvConfig, build_dataclass  # noqa: E402
from envs.nav_env import DroneNavEnv  # noqa: E402
from eval.onnx_policy import OnnxPolicyFactory  # noqa: E402
from eval.plots import draw_top_down, plot_learning_curve  # noqa: E402
from eval.rollout import evaluate  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir")
    ap.add_argument("--model", default="best_model.zip")
    ap.add_argument("--n-episodes", type=int, default=5)
    ap.add_argument("--baselines", default=None, help="baseline JSON (default results/baselines_<env>.json)")
    args = ap.parse_args()

    run = Path(args.run_dir)
    saved = yaml.safe_load((run / "config.yaml").read_text())
    env_cfg: EnvConfig = build_dataclass(EnvConfig, saved["env"])  # exactly what the run used
    tcfg = saved["train"]
    out = REPO_ROOT / "results" / run.name
    out.mkdir(parents=True, exist_ok=True)

    env_stem = Path(tcfg["env_config"]).stem
    bpath = Path(args.baselines) if args.baselines else REPO_ROOT / "results" / f"baselines_{env_stem}.json"
    baselines = {}
    if bpath.exists():
        b = json.loads(bpath.read_text())["results"]
        baselines = {f"{k.replace('_', '-')} baseline": v["success_rate"] for k, v in b.items()}
    plot_learning_curve(run / "eval.csv", out / "learning_curve.png", f"{run.name} ({env_stem})", baselines)

    model = PPO.load(run / args.model, device="cpu")
    seeds = list(range(tcfg["eval"]["seeds_start"], tcfg["eval"]["seeds_start"] + args.n_episodes))
    results = evaluate(env_cfg, OnnxPolicyFactory.from_sb3_policy(model.policy), seeds, n_workers=1, record_path=True)

    env = DroneNavEnv(env_cfg)  # to regenerate each seed's layout for drawing
    cols = min(args.n_episodes, 5)
    rows = int(np.ceil(args.n_episodes / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.4 * rows), squeeze=False)
    for ax, r in zip(axes.flat, results):
        env.reset(seed=r.seed)
        draw_top_down(ax, env_cfg, env.layout, r.path[:, :2], r.reason)
        ax.set_title(f"seed ...{r.seed % 1000:03d}: {r.reason}\n{r.steps} steps, path {r.path_length:.1f} m "
                     f"(min {r.straight_dist:.1f})", fontsize=9)
    for ax in list(axes.flat)[len(results):]:
        ax.axis("off")
    env.close()
    fig.suptitle(f"{run.name} / {args.model}: deterministic eval episodes", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "eval_trajectories.png", dpi=110)
    plt.close(fig)

    with (out / "eval_episodes.csv").open("w", newline="") as f:
        w = csv.writer(f)
        terms = list(results[0].terms)
        w.writerow(["seed", "reason", "steps", "return", "path_length", "min_path", *terms,
                    "z_min", "z_max"])
        for r in results:
            w.writerow([r.seed, r.reason, r.steps, f"{r.ret:.3f}", f"{r.path_length:.3f}", f"{r.straight_dist:.3f}",
                        *[f"{r.terms[t]:.3f}" for t in terms],
                        f"{r.path[:, 2].min():.2f}", f"{r.path[:, 2].max():.2f}"])
    for r in results:
        print(f"seed {r.seed}: {r.reason:13s} steps {r.steps:4d}  path {r.path_length:5.2f} m (min {r.straight_dist:4.2f})"
              f"  return {r.ret:6.2f}  " + "  ".join(f"{k} {v:+.2f}" for k, v in r.terms.items()))
    print(f"\nsaved {out / 'learning_curve.png'}, {out / 'eval_trajectories.png'}, {out / 'eval_episodes.csv'}")


if __name__ == "__main__":
    main()
