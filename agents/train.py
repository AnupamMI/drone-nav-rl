"""Train PPO on DroneNavEnv.

    python -m agents.train --config configs/train_default.yaml --run-name easy_ppo_s0
    python -m agents.train --run-name easy_ppo_s0 --resume   # continue from the latest checkpoint

Creates ``runs/<run-name>/`` with:
    config.yaml        resolved train config + resolved env configs (exact run inputs;
                       --resume re-uses these, not the YAML files on disk)
    git.txt            commit hash, branch and dirty flag; git_diff.patch if dirty;
                       one "resumed:" line per resume
    tb/                TensorBoard logs (a resume appends to the same event dir)
    checkpoints/       resumable checkpoints, see agents/checkpoint.py
    eval.csv           fixed-seed deterministic eval after every eval interval
    eval_<env>.csv     same seeds on each eval.extra_envs config
    best_model.zip     best checkpoint by eval success rate
    final_model.zip    model at the end of training (+ vecnormalize.pkl)
    train_done.txt     written only when training reaches total_timesteps
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

from agents.callbacks import CurriculumCallback, NavEvalCallback, TrainStatsCallback
from agents.checkpoint import ResumeCheckpointCallback, latest_checkpoint, load_state, set_rng_state
from agents.config import TrainConfig, load_train_config, make_lr_schedule, resolve_path
from agents.curriculum import CurriculumWrapper
from agents.policy import count_parameters, make_policy_kwargs
from agents.wrappers import EpisodeStatsWrapper, SeededResetWrapper
from envs.config import REPO_ROOT, EnvConfig, build_dataclass, load_env_config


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


def configs_from_run(run_dir: Path) -> tuple[TrainConfig, EnvConfig, list[EnvConfig], list[tuple[str, EnvConfig]]]:
    """Rebuild every config from ``config.yaml`` (what the run actually started with)."""
    saved = yaml.safe_load((run_dir / "config.yaml").read_text())
    tcfg = build_dataclass(TrainConfig, saved["train"])
    env_cfg = build_dataclass(EnvConfig, saved["env"])
    stages = saved.get("curriculum_envs", {})
    stage_cfgs = [build_dataclass(EnvConfig, stages[n]) for n in tcfg.schedule().names] if tcfg.has_curriculum else []
    eval_envs = [("eval", env_cfg)] + [(n, build_dataclass(EnvConfig, d))
                                       for n, d in saved.get("extra_eval_envs", {}).items()]
    try:  # warn (don't fail) if the YAML files changed since the run started
        fresh = resolve_envs(tcfg)
        as_yaml = lambda c: yaml.safe_load(yaml.safe_dump(c.to_dict()))  # noqa: E731  tuples -> lists
        if as_yaml(fresh[0]) != saved["env"] or [as_yaml(c) for c in fresh[1]] != [stages[n] for n in stages] \
                or [as_yaml(c) for _, c in fresh[2][1:]] != list(saved.get("extra_eval_envs", {}).values()):
            print("WARNING: env YAML files changed since this run started; resuming with the saved configs",
                  flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"WARNING: could not re-resolve env configs ({e}); resuming with the saved configs", flush=True)
    return tcfg, env_cfg, stage_cfgs, eval_envs


def truncate_csv(path: Path, max_timesteps: int) -> int:
    """Drop eval rows written after the checkpoint we resume from; returns how many."""
    if not path.exists():
        return 0
    with path.open() as f:
        rows = list(csv.reader(f))
    keep = [rows[0]] + [r for r in rows[1:] if int(float(r[0])) <= max_timesteps]
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="") as f:
        csv.writer(f).writerows(keep)
    os.replace(tmp, path)
    return len(rows) - len(keep)


def parse_sets(items: list[str]) -> dict:
    """``["a.b=1", "c=[1,2]"]`` -> ``{"a": {"b": 1}, "c": [1, 2]}`` (values parsed as YAML)."""
    out: dict = {}
    for item in items:
        key, sep, val = item.partition("=")
        if not sep or not key:
            sys.exit(f"--set expects KEY=VALUE, got {item!r}")
        d = out
        *parents, leaf = key.split(".")
        for k in parents:
            d = d.setdefault(k, {})
        d[leaf] = yaml.safe_load(val)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Train PPO on DroneNavEnv")
    ap.add_argument("--config", default=None, help="train YAML merged onto configs/train_default.yaml")
    ap.add_argument("--run-name", default=None, help="default: <env>_<timestamp>")
    ap.add_argument("--runs-dir", default=str(REPO_ROOT / "runs"))
    ap.add_argument("--total-timesteps", type=int, default=None, help="override total_timesteps")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override one train-config key, dotted path, YAML value "
                         "(e.g. --set curriculum.stage_starts=[0,2000,4000]); repeatable")
    ap.add_argument("--resume", action="store_true",
                    help="continue runs/<run-name> from its latest checkpoint, with its saved config")
    ap.add_argument("--debug-kill-after-step", type=int, default=None, help=argparse.SUPPRESS)  # tests only
    args = ap.parse_args(argv)

    if args.resume:
        if not args.run_name:
            sys.exit("--resume needs --run-name")
        if args.config or args.total_timesteps or args.set:
            sys.exit("--resume uses the run's saved config.yaml; --config / --total-timesteps / --set are not allowed "
                     "(changing total_timesteps would change the LR schedule)")
        run_dir = Path(args.runs_dir) / args.run_name
        if (run_dir / "train_done.txt").exists():
            sys.exit(f"{run_dir} already finished training")
        ckpt = latest_checkpoint(run_dir)
        if ckpt is None:
            sys.exit(f"no complete checkpoint in {run_dir / 'checkpoints'}")
        tcfg, env_cfg, stage_cfgs, eval_envs = configs_from_run(run_dir)
        state = load_state(ckpt)
        g = git_info()
        with (run_dir / "git.txt").open("a") as f:
            f.write(f"resumed: {datetime.now().isoformat()} from {ckpt.name}, commit {g['commit']}, "
                    f"dirty {g['dirty']}, command: {' '.join(sys.argv)}\n")
        if g["diff"]:
            (run_dir / f"git_diff_resume_{state['num_timesteps']}.patch").write_text(g["diff"] + "\n")
    else:
        overrides = parse_sets(args.set)
        if args.total_timesteps:
            overrides["total_timesteps"] = args.total_timesteps
        tcfg = load_train_config(args.config, overrides)
        env_cfg, stage_cfgs, eval_envs = resolve_envs(tcfg)
        name = args.run_name or f"{tcfg.env_config_path.stem}_{datetime.now():%Y%m%d_%H%M%S}"
        run_dir = Path(args.runs_dir) / name
        if run_dir.exists():
            sys.exit(f"run directory {run_dir} already exists; pick another --run-name (or --resume)")
        run_dir.mkdir(parents=True)
        write_run_metadata(run_dir, tcfg, env_cfg, sys.argv, stage_cfgs, eval_envs)
        state = None

    set_random_seed(tcfg.seed)
    venv = SubprocVecEnv([make_train_env(env_cfg, tcfg, i, stage_cfgs) for i in range(tcfg.n_envs)])
    venv = VecMonitor(venv)  # raw (unnormalised) episode return/length -> rollout/ep_*
    p = tcfg.ppo
    if state is None:
        if tcfg.normalize_reward:
            venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=p.gamma)
        model = PPO(
            "MultiInputPolicy", venv,
            n_steps=p.n_steps, batch_size=p.batch_size, n_epochs=p.n_epochs, learning_rate=make_lr_schedule(p),
            gamma=p.gamma, gae_lambda=p.gae_lambda, clip_range=p.clip_range, ent_coef=p.ent_coef,
            vf_coef=p.vf_coef, max_grad_norm=p.max_grad_norm, target_kl=p.target_kl,
            policy_kwargs=make_policy_kwargs(tcfg.policy), tensorboard_log=str(run_dir / "tb"),
            device=tcfg.device, seed=tcfg.seed, verbose=1,
        )
    else:
        if tcfg.normalize_reward:
            venv = VecNormalize.load(str(ckpt / "vecnormalize.pkl"), venv)
            venv.training, venv.norm_reward = True, True
        model = PPO.load(ckpt / "model.zip", env=venv, device=tcfg.device, tensorboard_log=str(run_dir / "tb"))
        if model.num_timesteps != state["num_timesteps"]:
            raise RuntimeError(f"{ckpt}: model is at {model.num_timesteps} steps, state at {state['num_timesteps']}")
        model._last_obs = None  # SB3 saves _last_obs; force a fresh reset of the new worker processes
        counters = state["episode_counters"]
        if len(counters) != tcfg.n_envs:
            raise RuntimeError(f"checkpoint has {len(counters)} workers, config has {tcfg.n_envs}")
        for i, c in enumerate(counters):
            venv.env_method("set_episode_counter", c, indices=[i])
        if stage_cfgs:
            venv.env_method("set_curriculum_stage", state["curriculum_stage"])
        if (ckpt / "best_model.zip").exists():  # undo a best_model written after this checkpoint
            shutil.copy2(ckpt / "best_model.zip", run_dir / "best_model.zip.tmp")
            os.replace(run_dir / "best_model.zip.tmp", run_dir / "best_model.zip")
        dropped = sum(truncate_csv(run_dir / f"{n}.csv", state["num_timesteps"]) for n, _ in eval_envs)
        print(f"resumed from {ckpt.name}: {model.num_timesteps:,} steps, {model._n_updates} updates, "
              f"LR {state['learning_rate']:.3g}, stage {state['curriculum_stage']}, "
              f"dropped {dropped} eval rows written after the checkpoint", flush=True)

    n_params = count_parameters(model.policy)
    print(f"run: {run_dir}\npolicy parameters: {n_params:,}  device: {model.device}  "
          f"envs: {tcfg.n_envs}  rollout: {p.n_steps * tcfg.n_envs} steps", flush=True)
    if stage_cfgs:
        sched = tcfg.schedule()
        print("curriculum: " + ", ".join(f"{n} from {st:,}" for n, st in zip(sched.names, sched.starts))
              + f"; {sched.prev_stage_fraction:.0%} of episodes from the previous stage", flush=True)

    stats_cb = TrainStatsCallback(window=tcfg.stats_window)
    eval_cb = NavEvalCallback(eval_envs, tcfg.eval_seeds(), tcfg.eval.freq_steps, tcfg.eval.n_workers, run_dir)
    cur_cb = CurriculumCallback(tcfg.schedule(), stage=state["curriculum_stage"] if state else 0) \
        if stage_cfgs else None
    if state is not None:
        stats_cb.load_state_dict(state["callbacks"]["stats"])
        eval_cb.load_state_dict(state["callbacks"]["eval"])
    ckpt_cb = ResumeCheckpointCallback(run_dir, tcfg.checkpoint_freq_steps, {"stats": stats_cb, "eval": eval_cb},
                                       curriculum=cur_cb, last_step=model.num_timesteps,
                                       kill_after_step=args.debug_kill_after_step)
    # order matters: eval before checkpoint, so a checkpoint includes the eval at its step
    callbacks = CallbackList([stats_cb, *([cur_cb] if cur_cb else []), eval_cb, ckpt_cb])
    remaining = tcfg.total_timesteps - model.num_timesteps
    if remaining <= 0:
        sys.exit(f"checkpoint is already at total_timesteps ({model.num_timesteps:,})")
    if state is not None:
        set_rng_state(state["rng"])  # last, so nothing above consumes random numbers
    t0, n0 = time.perf_counter(), model.num_timesteps
    try:
        # reset_num_timesteps=False: SB3 sets its target to num_timesteps + remaining = total_timesteps,
        # so the linear LR schedule continues over the full run instead of restarting
        model.learn(total_timesteps=remaining, callback=callbacks, tb_log_name="ppo", progress_bar=False,
                    reset_num_timesteps=state is None)
        finished = model.num_timesteps >= tcfg.total_timesteps
    finally:
        eval_cb.close()
        model.save(run_dir / "final_model.zip")
        if tcfg.normalize_reward:
            venv.save(str(run_dir / "vecnormalize.pkl"))
        venv.close()
    if finished:
        (run_dir / "train_done.txt").write_text(f"{model.num_timesteps}\n")
    dt = time.perf_counter() - t0
    print(f"done: {model.num_timesteps:,} steps ({model.num_timesteps - n0:,} this session) in {dt / 60:.1f} min "
          f"({(model.num_timesteps - n0) / dt:.1f} steps/s end-to-end incl. updates and eval)", flush=True)


if __name__ == "__main__":
    main()
