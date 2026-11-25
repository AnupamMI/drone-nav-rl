"""SB3 callbacks: rolling training statistics and fixed-seed deterministic eval."""
from __future__ import annotations

import csv
import os
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import MultiInputActorCriticPolicy

from envs.config import EnvConfig
from eval.onnx_policy import OnnxPolicyFactory
from eval.rollout import REASONS, evaluate, make_pool, summarize


class TrainStatsCallback(BaseCallback):
    """Logs rolling termination rates, per-term reward totals and wall-clock steps/s.

    Reads ``info["episode_stats"]`` written by ``agents.wrappers.EpisodeStatsWrapper``.
    Episode return / length are logged by SB3 itself (VecMonitor -> rollout/ep_*).
    """

    def __init__(self, window: int):
        super().__init__()
        self.window = window
        self.reasons: deque[str] = deque(maxlen=window)
        self.terms: deque[dict] = deque(maxlen=window)
        self.paths: deque[float] = deque(maxlen=window)
        self.env_names: deque[str | None] = deque(maxlen=window)  # curriculum stage of each episode
        self.episodes = 0

    def state_dict(self) -> dict:
        return {"reasons": list(self.reasons), "terms": list(self.terms), "paths": list(self.paths),
                "env_names": list(self.env_names), "episodes": self.episodes}

    def load_state_dict(self, d: dict) -> None:
        for k in ("reasons", "terms", "paths", "env_names"):
            getattr(self, k).extend(d[k])
        self.episodes = d["episodes"]

    def _on_training_start(self) -> None:
        self._t_last, self._n_last = time.perf_counter(), self.num_timesteps
        self._t_start = self._t_last
        self._t_rollout_end = None

    def _on_rollout_start(self) -> None:
        now = time.perf_counter()
        self._t_rollout_start = now
        if self._t_rollout_end is not None:
            # time between the previous rollout's end and this start = the PPO update
            self.logger.record("time/update_s", now - self._t_rollout_end)
            # SB3 counts one "update" per completed epoch; < n_epochs means target_kl stopped it
            self.logger.record("train/epochs_completed", self.model._n_updates - self._updates_last)
        self._updates_last = self.model._n_updates

    def _on_step(self) -> bool:
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done and "episode_stats" in info:
                st = info["episode_stats"]
                self.reasons.append(st["reason"])
                self.terms.append(st["terms"])
                self.paths.append(st["path_length"])
                self.env_names.append(st.get("env"))
                self.episodes += 1
        return True

    def _on_rollout_end(self) -> None:
        now = time.perf_counter()
        self._t_rollout_end = now
        # rollout_s includes any eval that ran during this rollout (see time/eval_s)
        self.logger.record("time/rollout_s", now - self._t_rollout_start)
        # steps/s over the last rollout *including* the previous PPO update
        self.logger.record("time/steps_per_sec", (self.num_timesteps - self._n_last) / max(now - self._t_last, 1e-9))
        self.logger.record("time/steps_per_sec_overall",
                           self.num_timesteps / max(now - self._t_start, 1e-9))
        self._t_last, self._n_last = now, self.num_timesteps
        if not self.reasons:
            return
        counts = Counter(self.reasons)
        for r in REASONS:
            self.logger.record(f"rollout/{r}_rate", counts.get(r, 0) / len(self.reasons))
        for k in self.terms[0]:
            self.logger.record(f"reward_terms/{k}", float(np.mean([t[k] for t in self.terms])))
        self.logger.record("rollout/path_length", float(np.mean(self.paths)))
        names = [n for n in set(self.env_names) if n is not None]
        for n in sorted(names):  # per curriculum stage, over the same rolling window
            idx = [i for i, e in enumerate(self.env_names) if e == n]
            self.logger.record(f"curriculum/{n}_episode_share", len(idx) / len(self.env_names))
            self.logger.record(f"curriculum/{n}_success_rate",
                               sum(self.reasons[i] == "success" for i in idx) / len(idx))
        self.logger.record("rollout/episodes_total", self.episodes)


class SB3PolicyFactory:
    """Picklable factory that rebuilds an SB3 policy on CPU in an eval worker.

    Reference implementation; eval uses ``OnnxPolicyFactory`` (much faster on CPU).
    """

    def __init__(self, policy: MultiInputActorCriticPolicy):
        self.obs_space = policy.observation_space
        self.act_space = policy.action_space
        self.kwargs = policy._get_constructor_parameters()
        for k in ("observation_space", "action_space", "lr_schedule"):
            self.kwargs.pop(k, None)
        self.state_dict = {k: v.detach().cpu() for k, v in policy.state_dict().items()}

    def __call__(self, env):
        policy = MultiInputActorCriticPolicy(self.obs_space, self.act_space, lambda _: 0.0, **self.kwargs)
        policy.load_state_dict(self.state_dict)
        policy.set_training_mode(False)

        def act(obs):
            with torch.no_grad():
                return policy.predict(obs, deterministic=True)[0]
        return act


class NavEvalCallback(BaseCallback):
    """Every ``freq_steps`` env steps: deterministic eval on fixed seeds, on one or more envs.

    ``envs`` is a list of ``(name, EnvConfig)``; the first is the primary env. Each
    env logs ``<name>/*`` to TensorBoard and appends a row to ``<run>/<name>.csv``
    (the primary is named ``eval``, so ``eval/*`` and ``eval.csv`` keep their meaning).
    ``<run>/best_model.zip`` follows the primary env's success rate (ties: higher mean
    return). Evals run at rollout start, i.e. right after a PPO update: the weights are
    fixed during a rollout, so this is the same policy a mid-rollout eval would see,
    and it lines evals up with checkpoints (see ResumeCheckpointCallback).
    """

    FIELDS = ("timesteps", "wall_s", "success_rate", "collision_rate", "out_of_bounds_rate",
              "timeout_rate", "mean_return", "mean_steps", "mean_path_length",
              "mean_path_length_success", "path_efficiency_success", "eval_s")

    def __init__(self, envs: list[tuple[str, EnvConfig]], seeds: list[int], freq_steps: int, n_workers: int,
                 run_dir: Path):
        super().__init__()
        self.envs, self.seeds, self.freq, self.n_workers = envs, seeds, freq_steps, n_workers
        self.run_dir = Path(run_dir)
        self.best = (-1.0, -np.inf)
        self.best_timesteps = None
        self._last_eval = -np.inf
        self._resumed = False
        self._wall_offset = 0.0
        self.pool = None

    def state_dict(self) -> dict:
        return {"best": self.best, "best_timesteps": self.best_timesteps, "last_eval": self._last_eval,
                "wall_s": time.perf_counter() - self._t0}

    def load_state_dict(self, d: dict) -> None:
        """Resume: keep the existing CSVs (no header, no step-0 eval), keep the best score."""
        self.best, self.best_timesteps, self._last_eval = tuple(d["best"]), d["best_timesteps"], d["last_eval"]
        self._wall_offset = d["wall_s"]
        self._resumed = True

    def csv_path(self, name: str) -> Path:
        return self.run_dir / f"{name}.csv"

    def _on_training_start(self) -> None:
        self._t0 = time.perf_counter() - self._wall_offset  # wall_s continues across a resume
        self.pool = make_pool(self.n_workers)
        if self._resumed:
            return
        for name, _ in self.envs:
            with self.csv_path(name).open("w", newline="") as f:
                csv.writer(f).writerow(self.FIELDS)
        self._evaluate()  # step-0 point for the learning curve

    def _on_step(self) -> bool:
        return True

    def _on_rollout_start(self) -> None:
        if self.num_timesteps - self._last_eval >= self.freq:
            self._evaluate()

    def _on_training_end(self) -> None:
        if self.num_timesteps > self._last_eval:
            self._evaluate()
        self.close()

    def close(self) -> None:
        """Shut down the eval worker pool. Idempotent; also called on interrupts so a
        stopped run does not hang at exit waiting for idle pool workers."""
        if self.pool is not None:
            procs = list((getattr(self.pool, "_processes", None) or {}).values())  # before shutdown clears it
            self.pool.shutdown(wait=False, cancel_futures=True)
            for proc in procs:
                proc.terminate()
            self.pool = None

    def _evaluate(self) -> None:
        self._last_eval = self.num_timesteps
        # workers run the exported ONNX actor on onnxruntime (53x faster than torch CPU here)
        factory = OnnxPolicyFactory.from_sb3_policy(self.model.policy)
        for i, (name, env_cfg) in enumerate(self.envs):
            t0 = time.perf_counter()
            s = summarize(evaluate(env_cfg, factory, self.seeds, pool=self.pool))
            s.update(timesteps=self.num_timesteps, wall_s=time.perf_counter() - self._t0,
                     eval_s=time.perf_counter() - t0)
            for k in ("success_rate", "collision_rate", "out_of_bounds_rate", "timeout_rate", "mean_return",
                      "mean_steps", "mean_path_length", "mean_path_length_success", "path_efficiency_success"):
                self.logger.record(f"{name}/{k}", s[k])
            self.logger.record(f"time/{name}_s", s["eval_s"])
            with self.csv_path(name).open("a", newline="") as f:
                csv.writer(f).writerow([s[k] for k in self.FIELDS])
            tag = ""
            if i == 0 and (s["success_rate"], s["mean_return"]) > self.best:
                self.best = (s["success_rate"], s["mean_return"])
                self.best_timesteps = self.num_timesteps
                save_model_atomic(self.model, self.run_dir / "best_model.zip")
                tag = "  <- new best"
            print(f"[{name}] {self.num_timesteps:>9,d} steps  success {s['success_rate']:6.1%}  "
                  f"collision {s['collision_rate']:6.1%}  oob {s['out_of_bounds_rate']:6.1%}  "
                  f"timeout {s['timeout_rate']:6.1%}  return {s['mean_return']:7.2f}  "
                  f"({s['eval_s']:.1f}s){tag}", flush=True)
        self.logger.dump(self.num_timesteps)


def save_model_atomic(model, path: Path) -> None:
    """Write to a temp file, then rename: a power cut never leaves a half-written zip,
    and hard links to the previous file (checkpoint snapshots) keep the old content."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp.zip")
    model.save(tmp)
    os.replace(tmp, path)


class CurriculumCallback(BaseCallback):
    """Moves every training worker to the stage the schedule gives for num_timesteps."""

    def __init__(self, schedule, stage: int = 0):
        super().__init__()
        self.schedule, self.stage = schedule, stage

    def _on_step(self) -> bool:
        k = self.schedule.stage_at(self.num_timesteps)
        if k != self.stage:
            self.training_env.env_method("set_curriculum_stage", k)
            print(f"[curriculum] {self.num_timesteps:>9,d} steps  stage {self.stage} -> {k} "
                  f"({self.schedule.names[k]}, {self.schedule.prev_stage_fraction:.0%} of episodes from "
                  f"{self.schedule.names[k - 1]})", flush=True)
            self.stage = k
        return True

    def _on_rollout_end(self) -> None:
        self.logger.record("curriculum/stage", self.stage)
