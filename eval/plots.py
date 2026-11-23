"""Plot helpers: top-down episode view and learning curves."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import patches  # noqa: E402

REASON_COLORS = {"success": "tab:green", "collision": "tab:red", "out_of_bounds": "tab:orange",
                 "timeout": "tab:gray"}


def draw_top_down(ax, cfg, layout, path_xy=None, reason=None, label=None) -> None:
    hx, hy = np.asarray(cfg.arena.size_xy) / 2
    ax.add_patch(patches.Rectangle((-hx, -hy), 2 * hx, 2 * hy, fill=False, lw=1.5, ec="black"))
    for ob in layout.obstacles:
        cx, cy = ob.center[:2]
        if ob.kind == "box":
            w, h = 2 * ob.half_extents[:2]
            ax.add_patch(patches.Rectangle((cx - w / 2, cy - h / 2), w, h, angle=np.rad2deg(ob.yaw),
                                           rotation_point="center", fc="0.55", ec="0.25"))
        else:
            ax.add_patch(patches.Circle((cx, cy), ob.half_extents[0], fc="0.55", ec="0.25"))
    ax.add_patch(patches.Circle(layout.goal[:2], cfg.task.success_radius, fc="none", ec="tab:green", ls="--"))
    if path_xy is not None:
        ax.plot(path_xy[:, 0], path_xy[:, 1], color=REASON_COLORS.get(reason, "tab:blue"), lw=1.8,
                label=label or f"path ({reason})")
    ax.plot(*layout.start[:2], "o", color="tab:blue", ms=7, label="start")
    ax.plot(*layout.goal[:2], "*", color="tab:green", ms=13, label="goal")
    ax.arrow(*layout.start[:2], 0.6 * np.cos(layout.start_yaw), 0.6 * np.sin(layout.start_yaw),
             width=0.03, color="tab:blue")
    ax.set_xlim(-hx - 0.5, hx + 0.5)
    ax.set_ylim(-hy - 0.5, hy + 0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")


def plot_top_down(cfg, layout, path_xy, reason, out_file: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    draw_top_down(ax, cfg, layout, path_xy, reason)
    for pt, clear in ((layout.start, cfg.obstacles.start_clear_radius), (layout.goal, cfg.obstacles.goal_clear_radius)):
        ax.add_patch(patches.Circle(pt[:2], clear, fc="none", ec="0.7", ls=":"))
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_file, dpi=120)
    plt.close(fig)


def read_eval_csv(path: Path) -> dict[str, np.ndarray]:
    with Path(path).open() as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]} if rows else {}


def plot_learning_curve(eval_csv: Path, out_file: Path, title: str,
                        baselines: dict[str, float] | None = None) -> None:
    """Eval success / collision / oob / timeout rates vs env steps."""
    d = read_eval_csv(eval_csv)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    x = d["timesteps"] / 1e3
    ax1.plot(x, d["success_rate"], "-o", color="tab:green", ms=3, lw=2, label="PPO (deterministic eval)")
    for (name, val), ls in zip((baselines or {}).items(), ("--", ":", "-.")):
        ax1.axhline(val, color="0.4", ls=ls, lw=1.2, label=f"{name}: {val:.0%}")
    ax1.set_ylim(-0.02, 1.02)
    ax1.set_xlabel("env steps [k]")
    ax1.set_ylabel("success rate")
    ax1.set_title("Success rate on fixed eval seeds")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8, loc="lower right")
    for key, color in (("success_rate", "tab:green"), ("collision_rate", "tab:red"),
                       ("out_of_bounds_rate", "tab:orange"), ("timeout_rate", "tab:gray")):
        ax2.plot(x, d[key], "-", color=color, lw=1.8, label=key.replace("_rate", ""))
    ax2.set_ylim(-0.02, 1.02)
    ax2.set_xlabel("env steps [k]")
    ax2.set_ylabel("fraction of eval episodes")
    ax2.set_title("Termination breakdown")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_file, dpi=120)
    plt.close(fig)
