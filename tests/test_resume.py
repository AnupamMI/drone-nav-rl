"""Resume after a hard kill: a tiny curriculum run is SIGKILLed right after a
checkpoint (like a power cut), resumed with --resume, and every checkpoint is
checked against what an uninterrupted run must have at that step."""
import csv
import os
import pickle
import signal
import subprocess
import sys

import pytest
import yaml
from pathlib import Path

from agents.checkpoint import latest_checkpoint, load_state
from agents.curriculum import StageSchedule
from envs.config import REPO_ROOT

N_ENVS, N_STEPS, BATCH = 2, 32, 32
ROLLOUT = N_ENVS * N_STEPS  # 64
TOTAL, KILL_AT, LR0 = 640, 256, 3e-4
STARTS = (0, 128, 320)
CFG = {
    "env_config": "configs/env_default.yaml", "n_envs": N_ENVS, "total_timesteps": TOTAL, "device": "cpu",
    "checkpoint_freq_steps": ROLLOUT,  # every rollout, so the LR is checked at every update
    "ppo": {"n_steps": N_STEPS, "batch_size": BATCH, "n_epochs": 1},
    "eval": {"freq_steps": 192, "n_episodes": 2, "n_workers": 2, "extra_envs": ["configs/env_easy.yaml"]},
    "curriculum": {"stage_envs": ["configs/env_easy.yaml", "configs/env_medium.yaml", "configs/env_default.yaml"],
                   "stage_starts": list(STARTS), "prev_stage_fraction": 0.2},
}


def run_train(args, log):
    """Run training in its own session; output goes to a file, because orphaned workers
    of a SIGKILLed run keep a stdout pipe open (communicate() would never see EOF)."""
    env = {**os.environ, "PYTHONNOUSERSITE": "1"}
    with open(log, "w") as f:
        proc = subprocess.Popen([sys.executable, "-u", "-m", "agents.train", *args], cwd=REPO_ROOT, env=env,
                                stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = proc.wait(timeout=900)
        finally:
            try:  # reap orphaned env / eval workers of a killed run
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    return code, Path(log).read_text()


def ckpt_states(run):
    return {int(d.name[5:]): (d, load_state(d)) for d in sorted((run / "checkpoints").glob("step_*"))
            if not d.name.endswith(".tmp")}


@pytest.fixture(scope="module")
def resumed_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("resume")
    (tmp / "c.yaml").write_text(yaml.safe_dump(CFG))
    common = ["--run-name", "r", "--runs-dir", str(tmp)]
    code, out1 = run_train(["--config", str(tmp / "c.yaml"), *common, "--debug-kill-after-step", str(KILL_AT)],
                          tmp / "killed.log")
    run = tmp / "r"
    killed = {"code": code, "out": out1, "steps": sorted(ckpt_states(run)),
              "final_existed": (run / "final_model.zip").exists(),
              "eval_rows": (run / "eval.csv").read_text()}
    # a half-written checkpoint from the "power cut" must be ignored
    (run / "checkpoints" / "step_000000320.tmp").mkdir()
    code2, out2 = run_train(["--resume", *common], tmp / "resumed.log")
    assert code2 == 0, out2[-3000:]
    return run, killed, out2


def test_killed_run_left_checkpoints(resumed_run):
    _, killed, _ = resumed_run
    assert killed["code"] == -signal.SIGKILL, killed["out"][-2000:]
    assert killed["steps"] == [64, 128, 192, 256] and not killed["final_existed"]


def test_resume_continues_step_count(resumed_run):
    run, _, out = resumed_run
    assert "resumed from step_000000256: 256 steps" in out
    states = ckpt_states(run)
    assert sorted(states) == list(range(ROLLOUT, TOTAL, ROLLOUT))  # 64 .. 576, nothing restarted at 64
    from stable_baselines3 import PPO
    assert PPO.load(run / "final_model.zip", device="cpu").num_timesteps == TOTAL
    assert (run / "train_done.txt").exists()
    assert latest_checkpoint(run).name == "step_000000576"


def test_lr_schedule_continues_over_full_run(resumed_run):
    """At rollout start the optimizer holds the LR of the update just done, which SB3
    computes from progress 1 - n / total_timesteps. Must hold before AND after the resume."""
    run, _, _ = resumed_run
    for n, (_, s) in ckpt_states(run).items():
        assert s["learning_rate"] == pytest.approx(LR0 * (1 - n / TOTAL), rel=1e-9), n
        assert s["n_updates"] == n // ROLLOUT  # 1 epoch per update


def test_optimizer_vecnormalize_seeds_and_stage_restored(resumed_run):
    import torch
    from stable_baselines3 import PPO

    run, _, _ = resumed_run
    states = ckpt_states(run)
    sched = StageSchedule(("a", "b", "c"), STARTS, 0.2)
    prev_counters = None
    for n, (d, s) in states.items():
        # Adam steps once per minibatch: 2 per update over the whole run, not since the resume
        opt = PPO.load(d / "model.zip", device="cpu").policy.optimizer.state_dict()
        steps = {int(v["step"]) for v in opt["state"].values()}
        assert steps == {n // ROLLOUT * (ROLLOUT // BATCH)}, (n, steps)
        # reward-normalisation statistics: one update of N_ENVS values per vec step
        with (d / "vecnormalize.pkl").open("rb") as f:
            assert pickle.load(f).ret_rms.count == pytest.approx(n, abs=1e-3), n
        assert s["curriculum_stage"] == sched.stage_at(n) and set(s["worker_stages"]) == {sched.stage_at(n)}
        c = s["episode_counters"]
        if prev_counters is not None:
            assert all(b >= a for a, b in zip(prev_counters, c)), n  # seeds never reused
        prev_counters = c
        assert set(s["rng"]) == {"torch", "cuda", "numpy", "random"}
        assert isinstance(s["rng"]["torch"], torch.Tensor)
    # each worker resets at least once on resume, so its counter must strictly increase
    assert all(b > a for a, b in zip(states[256][1]["episode_counters"], states[320][1]["episode_counters"]))


def test_eval_csvs_continue_without_restart(resumed_run):
    run, killed, _ = resumed_run
    expected = [0, 192, 384, 576, 640]  # no step-0 eval or header after the resume
    for name in ("eval", "eval_env_easy"):
        with (run / f"{name}.csv").open() as f:
            rows = list(csv.reader(f))
        assert rows[0][0] == "timesteps" and sum(r[0] == "timesteps" for r in rows) == 1
        assert [int(float(r[0])) for r in rows[1:]] == expected, name
    assert (run / "eval.csv").read_text().startswith(killed["eval_rows"])
    wall = [float(r["wall_s"]) for r in csv.DictReader((run / "eval.csv").open())]
    assert wall == sorted(wall)  # wall clock carried over
    git = (run / "git.txt").read_text()
    assert git.count("resumed:") == 1 and "from step_000000256" in git


def test_resume_refusals(tmp_path, resumed_run):
    from agents.train import main

    run, _, _ = resumed_run
    with pytest.raises(SystemExit, match="already finished"):
        main(["--resume", "--run-name", run.name, "--runs-dir", str(run.parent)])
    with pytest.raises(SystemExit, match="not allowed"):
        main(["--resume", "--run-name", run.name, "--runs-dir", str(run.parent), "--total-timesteps", "10"])
    (tmp_path / "empty" / "checkpoints").mkdir(parents=True)
    with pytest.raises(SystemExit, match="no complete checkpoint"):
        main(["--resume", "--run-name", "empty", "--runs-dir", str(tmp_path)])
