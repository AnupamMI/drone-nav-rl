"""Resumable checkpoints (survive a power cut / SIGKILL).

``runs/<name>/checkpoints/step_<num_timesteps>/`` holds:

    model.zip          SB3 PPO: policy weights, Adam optimizer state, num_timesteps,
                       n_updates and the LR schedule object
    vecnormalize.pkl   reward-normalisation running statistics
    state.pt           everything else needed to continue:
                         curriculum stage, per-worker episode-seed counters,
                         torch / CUDA / numpy / python RNG states,
                         eval-callback state (best score, last eval step, wall clock),
                         training-stats rolling windows,
                         and, for inspection, the optimizer's current LR
    best_model.zip     hard link to <run>/best_model.zip as of this checkpoint

Checkpoints are taken at rollout start, i.e. right after a PPO update, so weights,
optimizer and step counter are consistent. Each one is written to ``step_*.tmp``
and renamed when complete, then ``checkpoints/latest`` is replaced atomically, so
a crash mid-write leaves the previous checkpoint as the latest valid one.

Resume is continuous, not bit-identical: episodes running at checkpoint time are
dropped (their seeds are skipped), and the eval/train worker processes restart.
"""
from __future__ import annotations

import os
import random
import shutil
import signal
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

STATE_VERSION = 1


def rng_state() -> dict:
    return {"torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": np.random.get_state(), "random": random.getstate()}


def set_rng_state(s: dict) -> None:
    torch.set_rng_state(s["torch"])
    if s["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])
    np.random.set_state(s["numpy"])
    random.setstate(s["random"])


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def latest_checkpoint(run_dir: Path) -> Path | None:
    """The checkpoint named by ``checkpoints/latest``; falls back to the newest complete one."""
    ck = Path(run_dir) / "checkpoints"
    ptr = ck / "latest"
    if ptr.exists():
        d = ck / ptr.read_text().strip()
        if (d / "state.pt").exists():
            return d
    done = sorted(d for d in ck.glob("step_*") if d.is_dir() and not d.name.endswith(".tmp")
                  and (d / "state.pt").exists())
    return done[-1] if done else None


def load_state(ckpt: Path) -> dict:
    s = torch.load(Path(ckpt) / "state.pt", weights_only=False)
    if s.get("version") != STATE_VERSION:
        raise RuntimeError(f"{ckpt}: checkpoint state version {s.get('version')} != {STATE_VERSION}")
    return s


class ResumeCheckpointCallback(BaseCallback):
    """Every ``freq_steps`` env steps (checked at rollout start) write a resumable checkpoint.

    ``components`` maps a name to an object with ``state_dict()`` (callbacks whose
    state must survive a resume). ``curriculum`` is the CurriculumCallback or None.
    ``kill_after_step`` is a test hook: SIGKILL this process right after the first
    checkpoint at or beyond that step, like a power cut.
    """

    def __init__(self, run_dir: Path, freq_steps: int, components: dict, curriculum=None,
                 last_step: int = 0, kill_after_step: int | None = None):
        super().__init__()
        self.dir = Path(run_dir) / "checkpoints"
        self.run_dir = Path(run_dir)
        self.freq, self.components, self.curriculum = freq_steps, components, curriculum
        self.last, self.kill_after_step = last_step, kill_after_step

    def _on_step(self) -> bool:
        return True

    def _on_rollout_start(self) -> None:
        if self.num_timesteps - self.last >= self.freq:
            self.save()

    def save(self) -> Path:
        n = self.num_timesteps
        self.dir.mkdir(parents=True, exist_ok=True)
        final = self.dir / f"step_{n:09d}"
        tmp = self.dir / f"step_{n:09d}.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        self.model.save(tmp / "model.zip")
        vn = self.model.get_vec_normalize_env()
        if vn is not None:
            vn.save(str(tmp / "vecnormalize.pkl"))
        env = self.training_env
        state = {
            "version": STATE_VERSION,
            "num_timesteps": n,
            "n_updates": self.model._n_updates,
            "learning_rate": self.model.policy.optimizer.param_groups[0]["lr"],
            "curriculum_stage": self.curriculum.stage if self.curriculum is not None else None,
            "worker_stages": env.env_method("get_curriculum_stage") if self.curriculum is not None else None,
            "episode_counters": env.env_method("get_episode_counter"),
            "rng": rng_state(),
            "callbacks": {k: c.state_dict() for k, c in self.components.items()},
        }
        torch.save(state, tmp / "state.pt")
        best = self.run_dir / "best_model.zip"
        if best.exists():
            try:
                os.link(best, tmp / "best_model.zip")  # best is replaced via rename, so the link keeps this version
            except OSError:
                shutil.copy2(best, tmp / "best_model.zip")
        for f in tmp.iterdir():
            with f.open("rb") as fh:
                os.fsync(fh.fileno())
        shutil.rmtree(final, ignore_errors=True)
        os.replace(tmp, final)
        _write_atomic(self.dir / "latest", final.name + "\n")
        self.last = n
        print(f"[checkpoint] {n:>9,d} steps -> {final.relative_to(self.run_dir)}", flush=True)
        if self.kill_after_step is not None and n >= self.kill_after_step:
            print("[checkpoint] test hook: SIGKILL", flush=True)
            os.kill(os.getpid(), signal.SIGKILL)
        return final
