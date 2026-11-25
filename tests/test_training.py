"""Training plumbing: seed disjointness, episode stats, and a tiny end-to-end run."""
import numpy as np
import pytest
import yaml

from agents.config import ConfigError, load_train_config
from agents.wrappers import EpisodeStatsWrapper, SeededResetWrapper
from envs.config import load_env_config
from envs.nav_env import DroneNavEnv


def test_train_and_eval_seeds_disjoint():
    t = load_train_config()
    eval_seeds = set(t.eval_seeds())
    train_max = (t.seed + 1) * t.train_seed_block - 1
    assert min(eval_seeds) > train_max
    with pytest.raises(ConfigError, match="overlaps"):
        load_train_config(overrides={"seed": t.eval.seeds_start // t.train_seed_block})


def test_seeded_reset_wrapper_sequence_and_guard():
    env = DroneNavEnv(load_env_config(overrides={"obstacles": {"count_range": [0, 0]}}))
    try:
        w = SeededResetWrapper(env, base=100, rank=2, n_envs=8, forbidden_from=120)
        seeds = [w.reset(seed=999)[1]["episode_seed"] for _ in range(3)]  # incoming seed ignored
        assert seeds == [102, 110, 118]
        with pytest.raises(RuntimeError, match="eval seed range"):
            w.reset()
    finally:
        env.close()


def test_episode_stats_wrapper():
    env = EpisodeStatsWrapper(DroneNavEnv(load_env_config(overrides={"sim": {"max_episode_s": 1.0}})))
    try:
        env.reset(seed=0)
        total, done = 0.0, False
        while not done:
            _, r, term, trunc, info = env.step(np.array([0.3, 0, 0, 0], dtype=np.float32))
            total += r
            done = term or trunc
        st = info["episode_stats"]
        assert st["return"] == pytest.approx(total)
        assert sum(st["terms"].values()) == pytest.approx(total)
        assert st["reason"] == info["termination_reason"] and st["path_length"] > 0
    finally:
        env.close()


def test_tiny_training_run(tmp_path):
    """Full pipeline in miniature: workers, VecNormalize, eval pool, checkpoints, metadata."""
    from agents.train import main

    cfg = {
        "n_envs": 2, "total_timesteps": 128, "device": "cpu", "checkpoint_freq_steps": 64,
        "ppo": {"n_steps": 32, "batch_size": 32, "n_epochs": 1},
        "eval": {"freq_steps": 64, "n_episodes": 2, "n_workers": 2},
    }
    cfg_path = tmp_path / "tiny.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    main(["--config", str(cfg_path), "--run-name", "tiny", "--runs-dir", str(tmp_path / "runs")])
    run = tmp_path / "runs" / "tiny"
    for f in ("config.yaml", "git.txt", "eval.csv", "best_model.zip", "final_model.zip", "vecnormalize.pkl"):
        assert (run / f).exists(), f
    ck = sorted((run / "checkpoints").glob("step_*"))
    assert ck and all((d / f).exists() for d in ck for f in ("model.zip", "vecnormalize.pkl", "state.pt"))
    assert (run / "checkpoints" / "latest").read_text().strip() == ck[-1].name
    assert (run / "train_done.txt").exists()
    assert list((run / "tb").rglob("events.out.tfevents.*"))
    saved = yaml.safe_load((run / "config.yaml").read_text())
    assert saved["train"]["n_envs"] == 2 and saved["env"]["obstacles"]["count_range"] == [0, 3]
    assert "commit:" in (run / "git.txt").read_text()
    rows = (run / "eval.csv").read_text().strip().splitlines()
    assert len(rows) >= 3  # header + step-0 eval + at least one more


def test_legacy_config_reproduces_easy_ppo_seed0():
    """configs/train_legacy_v0.yaml must equal the train config easy_ppo_seed0 ran with
    (that run predates lr_schedule/target_kl, which then meant constant / None)."""
    from envs.config import REPO_ROOT

    legacy = load_train_config(REPO_ROOT / "configs" / "train_legacy_v0.yaml").to_dict()
    assert legacy["ppo"].pop("lr_schedule") == "constant"
    assert legacy["ppo"].pop("target_kl") is None
    # keys added after that run; these defaults mean "off" (the behaviour it ran with)
    assert legacy["eval"].pop("extra_envs") == ()
    assert legacy.pop("curriculum") == {"stage_envs": (), "stage_starts": (), "prev_stage_fraction": 0.2}
    recorded = {  # values from runs/easy_ppo_seed0/config.yaml (results/easy_ppo_seed0/run_git.txt: 82b8fe0)
        "env_config": "configs/env_easy.yaml", "seed": 0, "n_envs": 8, "total_timesteps": 500000,
        "device": "cuda", "normalize_reward": True, "train_seed_block": 1000000,
        "checkpoint_freq_steps": 50000, "stats_window": 100,
        "ppo": {"n_steps": 256, "batch_size": 512, "n_epochs": 10, "learning_rate": 3e-4, "gamma": 0.99,
                "gae_lambda": 0.95, "clip_range": 0.2, "ent_coef": 0.001, "vf_coef": 0.5, "max_grad_norm": 0.5},
        "policy": {"cnn_channels": (16, 32, 32), "cnn_kernels": (5, 3, 3), "cnn_strides": (2, 2, 2),
                   "cnn_out_dim": 128, "state_hidden": (64, 64), "pi_hidden": (128, 64), "vf_hidden": (128, 64),
                   "log_std_init": -0.5},
        "eval": {"freq_steps": 25000, "seeds_start": 1000000000, "n_episodes": 100, "n_workers": 8},
    }
    assert legacy == recorded


def test_lr_schedule_and_target_kl():
    from agents.config import LinearSchedule, make_lr_schedule

    t = load_train_config()
    assert t.ppo.lr_schedule == "linear" and t.ppo.target_kl == 0.02
    sched = make_lr_schedule(t.ppo)
    assert isinstance(sched, LinearSchedule)
    assert sched(1.0) == t.ppo.learning_rate and sched(0.5) == t.ppo.learning_rate / 2 and sched(0.0) == 0.0
    assert sched(-0.0035) == 0.0  # SB3 overshoots total_timesteps by up to one rollout
    assert load_train_config(overrides={"ppo": {"lr_schedule": "constant"}}).ppo.lr_schedule == "constant"
    with pytest.raises(ConfigError):
        load_train_config(overrides={"ppo": {"lr_schedule": "cosine"}})
    with pytest.raises(ConfigError):
        load_train_config(overrides={"ppo": {"target_kl": "0.02"}})


def test_parse_sets():
    from agents.train import parse_sets

    assert parse_sets(["curriculum.stage_starts=[0,2000,4000]", "eval.freq_steps=2000", "total_timesteps=6000"]) == \
        {"curriculum": {"stage_starts": [0, 2000, 4000]}, "eval": {"freq_steps": 2000}, "total_timesteps": 6000}
    with pytest.raises(SystemExit):
        parse_sets(["novalue"])
