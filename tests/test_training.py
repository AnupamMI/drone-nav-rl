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
    assert list((run / "checkpoints").glob("ppo_*_steps.zip"))
    assert list((run / "tb").rglob("events.out.tfevents.*"))
    saved = yaml.safe_load((run / "config.yaml").read_text())
    assert saved["train"]["n_envs"] == 2 and saved["env"]["obstacles"]["count_range"] == [0, 3]
    assert "commit:" in (run / "git.txt").read_text()
    rows = (run / "eval.csv").read_text().strip().splitlines()
    assert len(rows) >= 3  # header + step-0 eval + at least one more
