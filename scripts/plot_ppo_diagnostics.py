#!/usr/bin/env python3
"""PPO training diagnostics from TensorBoard, optionally overlaid for several runs.

    python scripts/plot_ppo_diagnostics.py runs/easy_ppo_s0_stable runs/easy_ppo_seed0 \
        --out results/easy_ppo_s0_stable/ppo_diagnostics.png

Panels: eval success, approx_kl (with the 1.5 x target_kl early-stop line),
clip_fraction, action std, learning rate, epochs completed per update.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402

from eval.plots import read_eval_csv  # noqa: E402

PANELS = [("train/approx_kl", "approx KL"), ("train/clip_fraction", "clip fraction"),
          ("train/std", "action std"), ("train/learning_rate", "learning rate"),
          ("train/epochs_completed", "epochs completed / update")]


def scalars(run: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    tb = sorted((run / "tb").glob("*"))[-1]
    ea = EventAccumulator(str(tb), size_guidance={"scalars": 0})
    ea.Reload()
    out = {}
    for tag in ea.Tags()["scalars"]:
        ev = ea.Scalars(tag)
        out[tag] = (np.array([e.step for e in ev]), np.array([e.value for e in ev]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    axes = axes.flat
    for run, color in zip(map(Path, args.runs), ("tab:blue", "tab:orange", "tab:purple", "tab:brown")):
        cfg = yaml.safe_load((run / "config.yaml").read_text())["train"]["ppo"]
        tkl = cfg.get("target_kl")
        label = f"{run.name} (lr {cfg.get('lr_schedule', 'constant')}, target_kl {tkl})"
        d = read_eval_csv(run / "eval.csv")
        axes[0].plot(d["timesteps"] / 1e3, d["success_rate"], "-o", ms=3, color=color, label=label)
        sc = scalars(run)
        for ax, (tag, title) in zip(axes[1:], PANELS):
            if tag in sc:
                s, v = sc[tag]
                ax.plot(s / 1e3, v, color=color, lw=1.3, label=label)
            if tag == "train/approx_kl" and tkl:
                ax.axhline(1.5 * tkl, color=color, ls="--", lw=1, label=f"early stop at 1.5 x {tkl}")
    axes[0].set_title("eval success rate (fixed seeds, deterministic)")
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].axhline(0.95, color="0.5", ls=":", lw=1, label="criterion 95%")
    for ax, (_, title) in zip(axes[1:], PANELS):
        ax.set_title(title)
    for ax in axes:
        ax.set_xlabel("env steps [k]")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, loc="lower right")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
