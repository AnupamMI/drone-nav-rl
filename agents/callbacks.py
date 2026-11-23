"""SB3 callbacks: rolling training statistics and fixed-seed deterministic eval."""
from __future__ import annotations

import csv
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
        self.episodes = 0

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
    """Every ``freq_steps`` env steps: deterministic eval on fixed seeds.

    Logs ``eval/*`` to TensorBoard, appends a row to ``<run>/eval.csv`` and saves
    ``<run>/best_model.zip`` when success rate improves (ties: higher mean return).
    """

    FIELDS = ("timesteps", "wall_s", "success_rate", "collision_rate", "out_of_bounds_rate",
              "timeout_rate", "mean_return", "mean_steps", "mean_path_length",
              "mean_path_length_success", "path_efficiency_success", "eval_s")

    def __init__(self, env_cfg: EnvConfig, seeds: list[int], freq_steps: int, n_workers: int, run_dir: Path):
        super().__init__()
        self.env_cfg, self.seeds, self.freq, self.n_workers = env_cfg, seeds, freq_steps, n_workers
        self.run_dir = Path(run_dir)
        self.csv_path = self.run_dir / "eval.csv"
        self.best = (-1.0, -np.inf)
        self._last_eval = -np.inf
        self.pool = None

    def _on_training_start(self) -> None:
        self._t0 = time.perf_counter()
        self.pool = make_pool(self.n_workers)
        with self.csv_path.open("w", newline="") as f:
            csv.writer(f).writerow(self.FIELDS)
        self._evaluate()  # step-0 point for the learning curve

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_eval >= self.freq:
            self._evaluate()
        return True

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
        t0 = time.perf_counter()
        # workers run the exported ONNX actor on onnxruntime (53x faster than torch CPU here)
        results = evaluate(self.env_cfg, OnnxPolicyFactory.from_sb3_policy(self.model.policy), self.seeds, pool=self.pool)
        s = summarize(results)
        s.update(timesteps=self.num_timesteps, wall_s=time.perf_counter() - self._t0,
                 eval_s=time.perf_counter() - t0)
        for k in ("success_rate", "collision_rate", "out_of_bounds_rate", "timeout_rate", "mean_return",
                  "mean_steps", "mean_path_length", "mean_path_length_success", "path_efficiency_success"):
            self.logger.record(f"eval/{k}", s[k])
        self.logger.record("time/eval_s", s["eval_s"])
        with self.csv_path.open("a", newline="") as f:
            csv.writer(f).writerow([s[k] for k in self.FIELDS])
        key = (s["success_rate"], s["mean_return"])
        tag = ""
        if key > self.best:
            self.best = key
            self.model.save(self.run_dir / "best_model.zip")
            tag = "  <- new best"
        print(f"[eval] {self.num_timesteps:>9,d} steps  success {s['success_rate']:6.1%}  "
              f"collision {s['collision_rate']:6.1%}  oob {s['out_of_bounds_rate']:6.1%}  "
              f"timeout {s['timeout_rate']:6.1%}  return {s['mean_return']:7.2f}  "
              f"({s['eval_s']:.1f}s){tag}", flush=True)
        self.logger.dump(self.num_timesteps)
