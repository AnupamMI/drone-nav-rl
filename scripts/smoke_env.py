#!/usr/bin/env python3
"""Headless smoke test for DroneNavEnv with random actions.

Prints per-episode length / termination reason / reward-term totals and env
throughput with depth rendering on (split into physics+control vs rendering),
and saves depth frames and a top-down plot of one episode to --out.

Usage:
    python scripts/smoke_env.py [--config configs/env_default.yaml] [--episodes 5]
                                [--seed 0] [--out results/smoke]
"""
from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import patches  # noqa: E402

from envs.config import load_env_config  # noqa: E402
from envs.nav_env import REWARD_TERMS, DroneNavEnv  # noqa: E402

REASON_COLORS = {"success": "tab:green", "collision": "tab:red", "out_of_bounds": "tab:orange",
                 "timeout": "tab:gray"}


def plot_top_down(cfg, layout, path_xy, reason, out_file: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    hx, hy = np.asarray(cfg.arena.size_xy) / 2
    ax.add_patch(patches.Rectangle((-hx, -hy), 2 * hx, 2 * hy, fill=False, lw=1.5, ec="black"))
    for ob in layout.obstacles:
        cx, cy = ob.center[:2]
        if ob.kind == "box":
            w, h = 2 * ob.half_extents[:2]
            rect = patches.Rectangle((cx - w / 2, cy - h / 2), w, h, angle=np.rad2deg(ob.yaw),
                                     rotation_point="center", fc="0.55", ec="0.25")
            ax.add_patch(rect)
        else:
            ax.add_patch(patches.Circle((cx, cy), ob.half_extents[0], fc="0.55", ec="0.25"))
    ax.add_patch(patches.Circle(layout.goal[:2], cfg.task.success_radius, fc="none", ec="tab:green", ls="--"))
    for pt, clear in ((layout.start, cfg.obstacles.start_clear_radius), (layout.goal, cfg.obstacles.goal_clear_radius)):
        ax.add_patch(patches.Circle(pt[:2], clear, fc="none", ec="0.7", ls=":"))
    ax.plot(path_xy[:, 0], path_xy[:, 1], color=REASON_COLORS.get(reason, "tab:blue"), lw=1.8, label=f"path ({reason})")
    ax.plot(*layout.start[:2], "o", color="tab:blue", ms=8, label="start")
    ax.plot(*layout.goal[:2], "*", color="tab:green", ms=14, label="goal")
    ax.arrow(*layout.start[:2], 0.8 * np.cos(layout.start_yaw), 0.8 * np.sin(layout.start_yaw),
             width=0.03, color="tab:blue")
    ax.set_xlim(-hx - 0.5, hx + 0.5)
    ax.set_ylim(-hy - 0.5, hy + 0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_file, dpi=120)
    plt.close(fig)


def save_depth_frames(frames: list[np.ndarray], steps: list[int], max_range: float, out_file: Path) -> None:
    fig, axes = plt.subplots(1, len(frames), figsize=(2.6 * len(frames), 2.9))
    axes = np.atleast_1d(axes)
    for ax, f, s in zip(axes, frames, steps):
        im = ax.imshow(f * max_range, cmap="viridis_r", vmin=0, vmax=max_range)
        ax.set_title(f"step {s}", fontsize=9)
        ax.axis("off")
    fig.colorbar(im, ax=axes.tolist(), shrink=0.8, label="depth [m]")
    fig.savefig(out_file, dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None, help="YAML overriding configs/env_default.yaml")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--seed", type=int, default=None, help="default: config seed")
    ap.add_argument("--out", default="results/smoke")
    ap.add_argument("--n-frames", type=int, default=5, help="depth frames to save from episode 0")
    args = ap.parse_args()

    cfg = load_env_config(args.config)
    seed = cfg.seed if args.seed is None else args.seed
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t_build = time.perf_counter()
    env = DroneNavEnv(cfg)
    t_build = time.perf_counter() - t_build
    env.action_space.seed(seed)
    print(f"env: {cfg.camera.width}x{cfg.camera.height} depth x{cfg.camera.frame_stack}, "
          f"policy {cfg.sim.policy_freq} Hz, {env.pid_steps_per_action} PID/physics steps per action, "
          f"max {env.max_steps} steps  (built in {t_build:.2f}s)\n")

    hdr = f"{'ep':>3} {'seed':>5} {'obst':>4} {'steps':>5} {'reason':>13} {'return':>8} " + \
          " ".join(f"{t[:8]:>8}" for t in REWARD_TERMS)
    print(hdr)
    print("-" * len(hdr))
    reasons: Counter = Counter()
    total_steps, t_reset, t_steps = 0, 0.0, 0.0
    for ep in range(args.episodes):
        t0 = time.perf_counter()
        obs, info = env.reset(seed=seed + ep)
        t_reset += time.perf_counter() - t0
        sums = dict.fromkeys(REWARD_TERMS, 0.0)
        path = [info["position"][:2]]
        frames, frame_steps = [obs["depth"][-1]], [0]
        t0 = time.perf_counter()
        while True:
            obs, r, term, trunc, info = env.step(env.action_space.sample())
            for k, v in info["reward_terms"].items():
                sums[k] += v
            path.append(info["position"][:2])
            frames.append(obs["depth"][-1])
            frame_steps.append(info["step"])
            if term or trunc:
                break
        t_steps += time.perf_counter() - t0
        total_steps += info["step"]
        reasons[info["termination_reason"]] += 1
        print(f"{ep:>3} {seed + ep:>5} {len(env.layout.obstacles):>4} {info['step']:>5} "
              f"{info['termination_reason']:>13} {sum(sums.values()):>8.2f} "
              + " ".join(f"{sums[t]:>8.2f}" for t in REWARD_TERMS))
        if ep == 0:
            idx = np.linspace(0, len(frames) - 1, min(args.n_frames, len(frames))).astype(int)
            save_depth_frames([frames[i] for i in idx], [frame_steps[i] for i in idx],
                              cfg.camera.max_range, out / "depth_frames_ep0.png")
            plot_top_down(cfg, env.layout, np.array(path), info["termination_reason"],
                          out / "topdown_ep0.png", f"Random policy, seed {seed}: {info['termination_reason']}")

    tm = env.timing
    n = tm["policy_steps"]
    env.close()
    print(f"\ntermination reasons: {dict(reasons)}")
    print(f"\nthroughput (single env, 1 process, depth on): {total_steps / t_steps:.1f} env steps/s "
          f"({total_steps} steps in {t_steps:.2f}s; {t_steps / total_steps * 1e3:.2f} ms/step)")
    print(f"  physics + PID ({env.pid_steps_per_action} substeps): {tm['physics_s'] / n * 1e3:.2f} ms/step "
          f"({tm['physics_s'] / t_steps:.0%})")
    print(f"  depth render + normalise:   {tm['render_s'] / n * 1e3:.2f} ms/step ({tm['render_s'] / t_steps:.0%})")
    other = t_steps - tm["physics_s"] - tm["render_s"]
    print(f"  reward / obs / python:      {other / n * 1e3:.2f} ms/step ({other / t_steps:.0%})")
    print(f"  reset:                      {t_reset / args.episodes * 1e3:.1f} ms/episode")
    print(f"  sim-time speed-up: {total_steps / cfg.sim.policy_freq / t_steps:.1f}x real time")
    print(f"\nsaved: {out / 'depth_frames_ep0.png'}, {out / 'topdown_ep0.png'}")


if __name__ == "__main__":
    main()
