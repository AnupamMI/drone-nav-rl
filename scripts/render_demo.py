"""Render top-down demo replays: PPO (via the policy server), tuned planner and go-to-goal
flying the SAME held-out layout side by side, with PPO's depth input next to its panel.

    python scripts/render_demo.py --server 127.0.0.1:5555 --hil-episodes results/hil/lockstep_fp16/episodes.csv

Seeds are picked by fixed rules, as the first held-out seed (in seed order) that meets
each rule (outcomes: PPO from the client/server run, baselines from
results/final_eval/env_default/episodes.csv):

- clear_path:      straight line not blocked; PPO, planner and go-to-goal all succeed
- blocked_path:    straight line blocked; PPO and planner succeed, go-to-goal collides
- planner_stalls:  planner times out, PPO succeeds
- ppo_collides:    PPO collides

Writes demo/videos/<name>_seed<N>.mp4 (2x real time, git-ignored) and
demo/<name>_seed<N>.gif (from the MP4 via an ffmpeg palette, checked < 5 MB).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envs.config import REPO_ROOT, load_env_config  # noqa: E402

RULES = ("clear_path", "blocked_path", "planner_stalls", "ppo_collides")
COLORS = {"ppo": "#2563eb", "planner": "#d97706", "go_to_goal": "#7c3aed"}
GIF_LIMIT = 5 * 1024 * 1024


def pick_seeds(hil_csv: Path, baseline_csv: Path) -> dict[str, int]:
    with open(hil_csv) as fh:
        ppo = {int(r["seed"]): r["reason"] for r in csv.DictReader(fh)}
    pf, g2g, blocked = {}, {}, {}
    with open(baseline_csv) as fh:
        for r in csv.DictReader(fh):
            if r["seed_set"] != "heldout":
                continue
            s = int(r["seed"])
            blocked[s] = r["blocked"] == "1"
            if r["policy"] == "potential_field_tuned":
                pf[s] = r["reason"]
            elif r["policy"] == "go_to_goal":
                g2g[s] = r["reason"]
    rules = {
        "clear_path": lambda s: not blocked[s] and ppo[s] == pf[s] == g2g[s] == "success",
        "blocked_path": lambda s: blocked[s] and ppo[s] == pf[s] == "success" and g2g[s] == "collision",
        "planner_stalls": lambda s: pf[s] == "timeout" and ppo[s] == "success",
        "ppo_collides": lambda s: ppo[s] == "collision",
    }
    out = {}
    for name in RULES:
        hits = [s for s in sorted(ppo) if s in pf and s in g2g and rules[name](s)]
        if hits:
            out[name] = hits[0]
    return out


def fly(env, act, seed: int, keep_depth: bool = False) -> dict:
    obs, info = env.reset(seed=seed)
    pos, yaw, depth = [info["position"]], [info["yaw"]], [obs["depth"][-1]]
    while True:
        obs, _, term, trunc, info = env.step(act(obs))
        pos.append(info["position"])
        yaw.append(info["yaw"])
        if keep_depth:
            depth.append(obs["depth"][-1])
        if term or trunc:
            break
    return {"pos": np.array(pos), "yaw": np.array(yaw), "depth": np.array(depth) if keep_depth else None,
            "reason": info["termination_reason"], "steps": info["step"]}


def fly_remote(env, client, seed: int) -> dict:
    from hil.client import run_episode

    rec = {}
    res = run_episode(env, client, seed, record=rec)
    depth = np.concatenate([rec["depth"][:, -1], [rec["depth"][-1, -1]]])  # one frame per position
    return {"pos": rec["position"], "yaw": rec["yaw"], "depth": depth, "reason": res.reason, "steps": res.steps}


def obstacle_patch(o, **kw):
    from matplotlib.patches import Circle, Polygon

    cx, cy = o.center[:2]
    if o.kind == "cylinder":
        return Circle((cx, cy), o.half_extents[0], **kw)
    hx, hy = o.half_extents[:2]
    c, s = math.cos(o.yaw), math.sin(o.yaw)
    corners = [(cx + c * x - s * y, cy + s * x + c * y) for x, y in ((hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy))]
    return Polygon(corners, closed=True, **kw)


def render(seed: int, name: str, runs: dict, layout, cfg, labels: dict, mp4: Path, fps: int = 40) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.patches import Circle, Rectangle

    hx, hy = np.asarray(cfg.arena.size_xy) / 2
    fig = plt.figure(figsize=(12.8, 3.9), dpi=100)
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 0.62, 1, 1], wspace=0.08, left=0.01, right=0.99, top=0.84, bottom=0.03)
    ax = {"ppo": fig.add_subplot(gs[0]), "depth": fig.add_subplot(gs[1]),
          "planner": fig.add_subplot(gs[2]), "go_to_goal": fig.add_subplot(gs[3])}
    fig.suptitle(f"Held-out seed {seed} ({name.replace('_', ' ')}): same layout, three controllers  "
                 f"(top-down, {fps // cfg.sim.policy_freq}x real time)", fontsize=11)
    artists = {}
    for k in ("ppo", "planner", "go_to_goal"):
        a = ax[k]
        a.set_xlim(-hx, hx)
        a.set_ylim(-hy, hy)
        a.set_aspect("equal")
        a.set_xticks([])
        a.set_yticks([])
        a.add_patch(Rectangle((-hx, -hy), 2 * hx, 2 * hy, fill=False, lw=1.0, ec="#9ca3af"))
        for o in layout.obstacles:
            a.add_patch(obstacle_patch(o, fc="#4b5563", ec="#1f2937", lw=0.6))
        a.add_patch(Circle(layout.goal[:2], cfg.task.success_radius, fc="#86efac", ec="#15803d", lw=1.0, alpha=0.8))
        a.plot(*layout.start[:2], marker="o", ms=6, mfc="white", mec="black")
        a.plot([layout.start[0], layout.goal[0]], [layout.start[1], layout.goal[1]], ls=":", lw=0.8, c="#6b7280")
        line, = a.plot([], [], c=COLORS[k], lw=1.8)
        dot, = a.plot([], [], marker="o", ms=6, c=COLORS[k])
        head, = a.plot([], [], c=COLORS[k], lw=2.0)
        title = a.set_title("", fontsize=9.5)
        artists[k] = (line, dot, head, title)
    ax["depth"].set_xticks([])
    ax["depth"].set_yticks([])
    img = ax["depth"].imshow(runs["ppo"]["depth"][0], cmap="magma_r", vmin=0, vmax=1, interpolation="nearest")
    ax["depth"].set_title("PPO depth input, 64x64\n(bright = near, black = 5 m or more)", fontsize=9.5)
    n = max(len(r["pos"]) for r in runs.values())
    writer = FFMpegWriter(fps=fps, codec="libx264", bitrate=1800, extra_args=["-pix_fmt", "yuv420p"])
    mp4.parent.mkdir(parents=True, exist_ok=True)
    with writer.saving(fig, str(mp4), dpi=100):
        for t in range(n + fps):  # hold the last frame for 1 s
            for k, (line, dot, head, title) in artists.items():
                r = runs[k]
                i = min(t, len(r["pos"]) - 1)
                p, yaw = r["pos"][: i + 1], r["yaw"][i]
                line.set_data(p[:, 0], p[:, 1])
                dot.set_data([p[-1, 0]], [p[-1, 1]])
                head.set_data([p[-1, 0], p[-1, 0] + 0.6 * math.cos(yaw)], [p[-1, 1], p[-1, 1] + 0.6 * math.sin(yaw)])
                done = t >= len(r["pos"]) - 1
                status = (f"{r['reason']} after {r['steps'] / cfg.sim.policy_freq:.1f} s" if done
                          else f"t = {i / cfg.sim.policy_freq:.1f} s")
                title.set_text(f"{labels[k]}\n{status}")
                title.set_color({"success": "#15803d", "collision": "#b91c1c"}.get(r["reason"], "#92400e")
                                if done else "black")
            img.set_data(runs["ppo"]["depth"][min(t, len(runs["ppo"]["depth"]) - 1)])
            writer.grab_frame()
    plt.close(fig)


def to_gif(mp4: Path, gif: Path, width: int, fps: int, colors: int) -> int:
    vf = (f"fps={fps},scale={width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors={colors}:stats_mode=diff[p];"
          f"[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-vf", vf, "-loop", "0", str(gif)],
                   check=True)
    return gif.stat().st_size


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--server", default="127.0.0.1:5555")
    ap.add_argument("--hil-episodes", default="results/hil/lockstep_fp16/episodes.csv")
    ap.add_argument("--baselines", default="results/final_eval/env_default/episodes.csv")
    ap.add_argument("--env", default="configs/env_default.yaml")
    ap.add_argument("--gif-dir", default="demo")
    ap.add_argument("--video-dir", default="demo/videos")
    args = ap.parse_args(argv)

    from baselines.potential_field import PotentialFieldPolicy, load_pf_config
    from baselines.simple import GoToGoalPolicy
    from envs.nav_env import DroneNavEnv
    from hil.client import PolicyClient, obs_spec_for

    seeds = pick_seeds(REPO_ROOT / args.hil_episodes, REPO_ROOT / args.baselines)
    print("demo seeds:", seeds, flush=True)
    env = DroneNavEnv(load_env_config(REPO_ROOT / args.env))
    client = PolicyClient(args.server, obs_spec_for(env, "float32"), "lockstep", env.cfg.sim.policy_freq)
    planner = PotentialFieldPolicy(load_pf_config(REPO_ROOT / "configs" / "planner_pf.yaml"))(env)
    g2g = GoToGoalPolicy(yaw_gain=2.0, align_threshold_rad=math.radians(30.0))(env)
    prec = client.server_info.get("engine_precision", "?").upper()
    backend = "TensorRT" if client.server_info.get("backend", "").startswith("trt") else "ONNX Runtime"
    labels = {"ppo": f"PPO seed 1 ({backend} {prec}, over socket)", "planner": "Potential field (tuned)",
              "go_to_goal": "Go-to-goal (obstacle-blind)"}
    index = []
    try:
        for name, seed in seeds.items():
            runs = {"ppo": fly_remote(env, client, seed)}
            layout = env.layout
            runs["planner"] = fly(env, planner, seed)
            runs["go_to_goal"] = fly(env, g2g, seed)
            stem = f"{name}_seed{seed}"
            mp4 = REPO_ROOT / args.video_dir / f"{stem}.mp4"
            render(seed, name, runs, layout, env.cfg, labels, mp4)
            gif = REPO_ROOT / args.gif_dir / f"{stem}.gif"
            for width, fps, colors in ((960, 10, 128), (720, 10, 64), (560, 8, 32)):
                size = to_gif(mp4, gif, width, fps, colors)
                if size < GIF_LIMIT:
                    break
            else:
                raise SystemExit(f"{gif} is {size / 1e6:.1f} MB even at the smallest setting")
            outcomes = {k: f"{r['reason']} ({r['steps']} steps)" for k, r in runs.items()}
            index.append({"rule": name, "seed": seed, "gif": os.path.relpath(gif, REPO_ROOT),
                          "mp4": os.path.relpath(mp4, REPO_ROOT), "gif_bytes": size, "gif_width": width,
                          "outcomes": outcomes})
            print(f"{stem}: {outcomes}  gif {size / 1e6:.2f} MB ({width}px)", flush=True)
    finally:
        client.close()
        env.close()
    (REPO_ROOT / args.gif_dir / "demo_index.json").write_text(json.dumps(index, indent=2))


if __name__ == "__main__":
    main()
