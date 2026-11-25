"""Train PPO on DroneNavEnv.

    python -m agents.train --config configs/train_default.yaml --run-name easy_ppo_s0

Creates ``runs/<run-name>/`` with:
    config.yaml        resolved train config + resolved env config (exact run inputs)
    git.txt            commit hash, branch and dirty flag; git_diff.patch if dirty
    tb/                TensorBoard logs
    checkpoints/       periodic checkpoints (+ VecNormalize stats)
    eval.csv           fixed-seed deterministic eval after every eval interval
    best_model.zip     best checkpoint by eval success rate
    final_model.zip    model at the end of training (+ vecnormalize.pkl)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

from agents.callbacks import CurriculumCallback, NavEvalCallback, TrainStatsCallback
from agents.config import TrainConfig, load_train_config, make_lr_schedule, resolve_path
from agents.curriculum import CurriculumWrapper
from agents.policy import count_parameters, make_policy_kwargs
from agents.wrappers import EpisodeStatsWrapper, SeededResetWrapper
from envs.config import REPO_ROOT, EnvConfig, load_env_config


def make_train_env(env_cfg: EnvConfig, tcfg: TrainConfig, rank: int,
                   stage_cfgs: list[EnvConfig] | None = None):
    def _init():
        from envs.nav_env import DroneNavEnv

        if stage_cfgs:
            env = CurriculumWrapper(DroneNavEnv(stage_cfgs[0]), stage_cfgs, tcfg.schedule())
        else:
            env = DroneNavEnv(env_cfg)
        env = SeededResetWrapper(env, base=tcfg.seed * tcfg.train_seed_block, rank=rank,
                                 n_envs=tcfg.n_envs, forbidden_from=tcfg.eval.seeds_start)
        return EpisodeStatsWrapper(env)
    return _init


def git_info() -> dict[str, str]:
    def run(*cmd):
        return subprocess.run(["git", *cmd], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    status = run("status", "--porcelain", "--untracked-files=no")
    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": str(bool(status)), "diff": run("diff", "HEAD") if status else ""}


def resolve_envs(tcfg: TrainConfig) -> tuple[EnvConfig, list[EnvConfig], list[tuple[str, EnvConfig]]]:
    """Main env config, curriculum stage configs, and the (name, config) eval list."""
    env_cfg = load_env_config(tcfg.env_config_path)
    stage_cfgs = [load_env_config(resolve_path(e)) for e in tcfg.curriculum.stage_envs]
    eval_envs = [("eval", env_cfg)] + [(f"eval_{resolve_path(e).stem}", load_env_config(resolve_path(e)))
                                       for e in tcfg.eval.extra_envs]
    if len({n for n, _ in eval_envs}) != len(eval_envs):
        raise SystemExit("eval.extra_envs: duplicate env names")
    return env_cfg, stage_cfgs, eval_envs


def write_run_metadata(run_dir: Path, tcfg: TrainConfig, env_cfg: EnvConfig, argv: list[str],
                       stage_cfgs: list[EnvConfig], eval_envs: list[tuple[str, EnvConfig]]) -> None:
    g = git_info()
    (run_dir / "git.txt").write_text(f"commit: {g['commit']}\nbranch: {g['branch']}\ndirty: {g['dirty']}\n"
                                     f"command: {' '.join(argv)}\nstarted: {datetime.now().isoformat()}\n")
    if g["diff"]:
        (run_dir / "git_diff.patch").write_text(g["diff"] + "\n")
    cfg = {"train": tcfg.to_dict(), "env": env_cfg.to_dict()}
    if stage_cfgs:
        names = tcfg.schedule().names
        cfg["curriculum_envs"] = {n: c.to_dict() for n, c in zip(names, stage_cfgs)}
    if len(eval_envs) > 1:
        cfg["extra_eval_envs"] = {n: c.to_dict() for n, c in eval_envs[1:]}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Train PPO on DroneNavEnv")
    ap.add_argument("--config", default=None, help="train YAML merged onto configs/train_default.yaml")
    ap.add_argument("--run-name", default=None, help="default: <env>_<timestamp>")
    ap.add_argument("--runs-dir", default=str(REPO_ROOT / "runs"))
    ap.add_argument("--total-timesteps", type=int, default=None, help="override total_timesteps")
    args = ap.parse_args(argv)

    overrides = {"total_timesteps": args.total_timesteps} if args.total_timesteps else None
    tcfg = load_train_config(args.config, overrides)
    env_cfg, stage_cfgs, eval_envs = resolve_envs(tcfg)
    name = args.run_name or f"{tcfg.env_config_path.stem}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir = Path(args.runs_dir) / name
    if run_dir.exists():
        sys.exit(f"run directory {run_dir} already exists; pick another --run-name")
    run_dir.mkdir(parents=True)
    write_run_metadata(run_dir, tcfg, env_cfg, sys.argv, stage_cfgs, eval_envs)

    set_random_seed(tcfg.seed)
    venv = SubprocVecEnv([make_train_env(env_cfg, tcfg, i, stage_cfgs) for i in range(tcfg.n_envs)])
    venv = VecMonitor(venv)  # raw (unnormalised) episode return/length -> rollout/ep_*
    if tcfg.normalize_reward:
        venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=tcfg.ppo.gamma)

    p = tcfg.ppo
    model = PPO(
        "MultiInputPolicy", venv,
        n_steps=p.n_steps, batch_size=p.batch_size, n_epochs=p.n_epochs, learning_rate=make_lr_schedule(p),
        gamma=p.gamma, gae_lambda=p.gae_lambda, clip_range=p.clip_range, ent_coef=p.ent_coef,
        vf_coef=p.vf_coef, max_grad_norm=p.max_grad_norm, target_kl=p.target_kl,
        policy_kwargs=make_policy_kwargs(tcfg.policy), tensorboard_log=str(run_dir / "tb"),
        device=tcfg.device, seed=tcfg.seed, verbose=1,
    )
    n_params = count_parameters(model.policy)
    print(f"run: {run_dir}\npolicy parameters: {n_params:,}  device: {model.device}  "
          f"envs: {tcfg.n_envs}  rollout: {p.n_steps * tcfg.n_envs} steps", flush=True)

    if stage_cfgs:
        sched = tcfg.schedule()
        print("curriculum: " + ", ".join(f"{n} from {st:,}" for n, st in zip(sched.names, sched.starts))
              + f"; {sched.prev_stage_fraction:.0%} of episodes from the previous stage", flush=True)
    eval_cb = NavEvalCallback(eval_envs, tcfg.eval_seeds(), tcfg.eval.freq_steps, tcfg.eval.n_workers, run_dir)
    callbacks = CallbackList([
        TrainStatsCallback(window=tcfg.stats_window),
        *([CurriculumCallback(tcfg.schedule())] if stage_cfgs else []),
        eval_cb,
        CheckpointCallback(save_freq=max(tcfg.checkpoint_freq_steps // tcfg.n_envs, 1),
                           save_path=str(run_dir / "checkpoints"), name_prefix="ppo",
                           save_vecnormalize=tcfg.normalize_reward),
    ])
    t0 = time.perf_counter()
    try:
        model.learn(total_timesteps=tcfg.total_timesteps, callback=callbacks, tb_log_name="ppo",
                    progress_bar=False)
    finally:
        eval_cb.close()
        model.save(run_dir / "final_model.zip")
        if tcfg.normalize_reward:
            venv.save(str(run_dir / "vecnormalize.pkl"))
        venv.close()
    dt = time.perf_counter() - t0
    print(f"done: {model.num_timesteps:,} steps in {dt / 60:.1f} min "
          f"({model.num_timesteps / dt:.1f} steps/s end-to-end incl. updates and eval)", flush=True)


if __name__ == "__main__":
    main()
