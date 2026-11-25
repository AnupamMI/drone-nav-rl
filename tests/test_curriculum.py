"""Curriculum: stage schedule, per-episode stage mix, env switching, run config."""
import numpy as np
import pytest

from agents.config import ConfigError, load_train_config
from agents.curriculum import CurriculumWrapper, StageSchedule, episode_stage
from agents.wrappers import SeededResetWrapper
from envs.config import REPO_ROOT, load_env_config
from envs.nav_env import DroneNavEnv

CURRICULUM_YAML = REPO_ROOT / "configs" / "train_curriculum.yaml"


def test_stage_boundaries():
    s = StageSchedule(("easy", "medium", "default"), (0, 300_000, 800_000), 0.2)
    expected = {0: 0, 1: 0, 299_999: 0, 300_000: 1, 300_001: 1, 799_999: 1, 800_000: 2, 2_000_000: 2, 10**9: 2}
    assert {t: s.stage_at(t) for t in expected} == expected


@pytest.mark.parametrize("starts,frac", [((100, 200), 0.2), ((0, 0), 0.2), ((0, 300, 200), 0.2),
                                         ((0, 100), 1.0), ((0, 100), -0.1)])
def test_bad_schedules_rejected(starts, frac):
    names = tuple(f"s{i}" for i in range(len(starts)))
    with pytest.raises(ValueError):
        StageSchedule(names, starts, frac)


def test_stage_mix_fraction_and_determinism():
    seeds = np.arange(20_000)
    assert all(episode_stage(0, s, 0.2) == 0 for s in seeds[:2000])  # nothing before stage 0
    for stage in (1, 2):
        picks = np.array([episode_stage(stage, s, 0.2) for s in seeds])
        assert set(picks) == {stage - 1, stage}  # only the immediately previous stage
        prev = np.mean(picks == stage - 1)
        assert abs(prev - 0.2) < 0.012, prev  # binomial sd 0.0028
    assert all(episode_stage(2, s, 0.0) == 2 for s in seeds[:2000])
    assert [episode_stage(1, s, 0.2) for s in range(500)] == [episode_stage(1, s, 0.2) for s in range(500)]
    # draws are independent of the stage index: the same seed goes "back" in every stage
    assert [episode_stage(1, s, 0.2) == 0 for s in range(500)] == [episode_stage(2, s, 0.2) == 1 for s in range(500)]


def test_wrapper_switches_env_config_per_episode():
    names = ("env_easy", "env_medium", "env_default")
    cfgs = [load_env_config(REPO_ROOT / "configs" / f"{n}.yaml") for n in names]
    sched = StageSchedule(names, (0, 10, 20), 0.5)
    env = DroneNavEnv(cfgs[0])
    try:
        w = SeededResetWrapper(CurriculumWrapper(env, cfgs, sched), base=0, rank=0, n_envs=1, forbidden_from=10**6)
        seen = {}
        for stage in (0, 1, 2):
            w.env.set_curriculum_stage(stage)
            for _ in range(12):
                _, info = w.reset()
                k = names.index(info["episode_env"])
                assert info["curriculum_stage"] == stage
                assert k == episode_stage(stage, info["episode_seed"], 0.5)
                lo, hi = cfgs[k].obstacles.count_range
                assert lo <= env.layout.requested_obstacles <= hi
                assert len(env.layout.obstacles) <= env.layout.requested_obstacles  # may drop, never add
                d = np.linalg.norm(env.layout.goal[:2] - env.layout.start[:2])
                assert d >= cfgs[k].task.min_start_goal_dist - 1e-9
                assert env.max_steps == round(cfgs[k].sim.max_episode_s * cfgs[k].sim.policy_freq)
                seen.setdefault(stage, set()).add(k)
        assert seen[0] == {0} and seen[1] <= {0, 1} and seen[2] <= {1, 2}
        assert 2 in seen[2] and 1 in seen[1]
    finally:
        env.close()


def test_set_episode_config_rejects_fixed_sections():
    env = DroneNavEnv(load_env_config())
    try:
        env.set_episode_config(load_env_config(overrides={"obstacles": {"count_range": [1, 2]},
                                                          "sim": {"max_episode_s": 5.0}}))
        assert env.max_steps == 100
        with pytest.raises(ValueError, match="camera"):
            env.set_episode_config(load_env_config(overrides={"camera": {"max_range": 4.0}}))
        with pytest.raises(ValueError, match="reward"):
            env.set_episode_config(load_env_config(overrides={"reward": {"success": 5.0}}))
    finally:
        env.close()


def test_medium_stage_config():
    m = load_env_config(REPO_ROOT / "configs" / "env_medium.yaml")
    assert m.obstacles.count_range == (4, 8) and m.task.min_start_goal_dist == 4.5


def test_curriculum_run_config():
    t = load_train_config(CURRICULUM_YAML)
    assert t.curriculum.stage_envs == ("configs/env_easy.yaml", "configs/env_medium.yaml", "configs/env_default.yaml")
    assert t.curriculum.stage_starts == (0, 300_000, 800_000) and t.curriculum.prev_stage_fraction == 0.2
    assert t.schedule().names == ("env_easy", "env_medium", "env_default")
    assert t.env_config == "configs/env_default.yaml" and t.eval.extra_envs == ("configs/env_easy.yaml",)
    assert t.total_timesteps == 2_000_000 and t.eval.freq_steps == 50_000 and t.n_envs == 8
    p = t.ppo
    assert (p.lr_schedule, p.target_kl, p.learning_rate, p.n_steps, p.batch_size, p.n_epochs) == \
        ("linear", 0.02, 3e-4, 256, 512, 10)


def test_curriculum_config_validation():
    base = {"stage_envs": ["configs/env_easy.yaml", "configs/env_default.yaml"]}
    with pytest.raises(ConfigError, match="begin at 0"):
        load_train_config(overrides={"curriculum": {**base, "stage_starts": [10, 20]}})
    with pytest.raises(ConfigError, match="one start step"):
        load_train_config(overrides={"curriculum": {**base, "stage_starts": [0]}})
    with pytest.raises(ConfigError, match="before total_timesteps"):
        load_train_config(overrides={"curriculum": {**base, "stage_starts": [0, 10**7]}})
    assert not load_train_config().has_curriculum


def test_tiny_curriculum_run(tmp_path, capsys):
    """Stages switch during training, both eval envs are logged on the same steps."""
    import csv

    import yaml

    from agents.train import main

    cfg = {
        "env_config": "configs/env_default.yaml", "n_envs": 2, "total_timesteps": 320, "device": "cpu",
        "checkpoint_freq_steps": 128, "ppo": {"n_steps": 32, "batch_size": 32, "n_epochs": 1},
        "eval": {"freq_steps": 128, "n_episodes": 2, "n_workers": 2, "extra_envs": ["configs/env_easy.yaml"]},
        "curriculum": {"stage_envs": ["configs/env_easy.yaml", "configs/env_medium.yaml",
                                      "configs/env_default.yaml"],
                       "stage_starts": [0, 100, 200], "prev_stage_fraction": 0.2},
    }
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    main(["--config", str(tmp_path / "c.yaml"), "--run-name", "cur", "--runs-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert "stage 0 -> 1 (env_medium" in out and "stage 1 -> 2 (env_default" in out
    run = tmp_path / "cur"
    steps = {}
    for name in ("eval", "eval_env_easy"):
        with (run / f"{name}.csv").open() as f:
            steps[name] = [int(r["timesteps"]) for r in csv.DictReader(f)]
    assert steps["eval"] == steps["eval_env_easy"] and steps["eval"][0] == 0 and len(steps["eval"]) >= 3
    saved = yaml.safe_load((run / "config.yaml").read_text())
    assert list(saved["curriculum_envs"]) == ["env_easy", "env_medium", "env_default"]
    assert saved["curriculum_envs"]["env_medium"]["obstacles"]["count_range"] == [4, 8]
    assert saved["extra_eval_envs"]["eval_env_easy"]["obstacles"]["count_range"] == [0, 3]
