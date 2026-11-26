# drone-nav-rl

Depth-based obstacle-avoidance navigation for a quadrotor with deep reinforcement
learning. A PPO policy is trained in simulation and compared against a classical
planner. The policy is exported to ONNX / TensorRT and benchmarked on an NVIDIA Jetson
AGX Orin. A policy server and a simulator client close the loop over TCP: observations
go in and actions come out. This has run on a single machine over loopback. It has
also run as hardware-in-the-loop, measured on 2026-11-26 (IST): the simulator client
ran on a Windows 11 laptop and the policy server on the Orin, over home Wi-Fi, in
lockstep on 500 held-out seeds and in realtime on 100.

> **Status:** done: training, evaluation, the TensorRT benchmark, the single-machine
> client/server demo and the laptop + Orin hardware-in-the-loop runs. Still open: a
> demo video, a Hugging Face model release and a write-up. Every number in this
> README comes from a real run, and nothing unmeasured is claimed.

**Hardware:** Jetson AGX Orin, JetPack 6, L4T R36.4.7, CUDA 12.6, TensorRT 10.3
(power mode MAXN).

## Overview

- **Task:** fly from a start pose to a goal through randomly placed box and cylinder
  obstacles.
- **Observation:** a small depth image (e.g. 64×64) from a forward-facing simulated
  camera, plus the goal position relative to the drone.
- **Action:** continuous velocity commands.
- **Reward:** progress toward the goal, a small time penalty, a collision penalty
  and a success bonus.
- **Learning:** PPO (stable-baselines3) with a small CNN feature extractor and a
  curriculum over obstacle density.
- **Baseline:** a classical planner (artificial potential field on the depth
  image) that uses the same observation as the policy.
- **Deployment:** PyTorch → ONNX → TensorRT (FP32/FP16/INT8) on the Orin, measured
  for latency, power, action agreement and held-out task performance
  ([Benchmarks](#benchmarks)). FP16 keeps task performance; post-training INT8 does
  not. The closed loop runs as a client/server deployment, protocol in
  [hil/SPEC.md](hil/SPEC.md):
  - on a single machine over loopback ([Live demo](#live-demo-clientserver))
  - with the simulator client on a laptop and the policy server on the Orin, over
    home Wi-Fi ([Real hardware-in-the-loop](#real-hardware-in-the-loop-laptop--orin))

Simulation is built on
[gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones) (PyBullet).

## Results

All numbers below come from `scripts/final_eval.py`. Every policy runs
deterministically, one episode per seed, on two disjoint seed sets that never
overlap the training seeds:

- **selection** (100 seeds, `10⁹ … 10⁹+99`): used during training to pick the best
  checkpoint, and to tune the planner.
- **held-out** (500 seeds, `10⁹+1000 … 10⁹+1499`): never used for any choice. These
  are the numbers to quote.

Success is shown with a 95% Wilson interval. *Blocked path* = an obstacle footprint
(+0.3 m) intersects the straight start→goal segment. Path efficiency = shortest
possible path (to the success sphere) / flown path length, over successful
episodes. All PPO policies were trained with a single seed (0), on the easy stage only.

**Easy stage** ([configs/env_easy.yaml](configs/env_easy.yaml): 0–3 obstacles,
start and goal at least 3 m apart). Held-out seeds; 129 of the 500 layouts have a
blocked straight path.

| Method | Success [95% CI] | Collision | Out of bounds | Timeout | Mean steps | Path eff. | Blocked-path success (n=129) |
|---|---|---|---|---|---|---|---|
| Random actions | 0.0% [0, 1] | 48.4% | 8.0% | 43.6% | 333 | – | 0.0% [0, 3] |
| Fly straight at goal (ignores depth) | 84.6% [81, 87] | 15.4% | 0% | 0% | 102 | 0.99 | 40.3% [32, 49] |
| Potential field, untuned gains | 97.8% [96, 99] | 0% | 0% | 2.2% | 122 | 0.98 | 91.5% [85, 95] |
| Potential field, tuned gains | 97.8% [96, 99] | 0.2% | 0% | 2.0% | 127 | 0.99 | 91.5% [85, 95] |
| PPO v0, best checkpoint (225k) | 98.4% [97, 99] | 1.4% | 0.2% | 0% | 111 | 0.94 | 93.8% [88, 97] |
| PPO v0, final (500k) | 78.8% [75, 82] | 13.2% | 7.2% | 0.8% | 132 | 0.86 | 43.4% [35, 52] |
| **PPO stable, best checkpoint (425k)** | **97.4% [96, 98]** | 2.4% | 0.2% | 0% | 105 | 0.94 | 91.5% [85, 95] |
| **PPO stable, final (500k)** | **97.2% [95, 98]** | 2.6% | 0.2% | 0% | 105 | 0.94 | 90.7% [84, 95] |

On the easy stage the tuned planner and the stable PPO policy are statistically
tied. They fail differently: the planner times out (it stalls in local minima),
while PPO collides. Selection bias is visible: both PPO best checkpoints scored 100%
on the 100 seeds used to pick them, and 97.4–98.4% on held-out seeds.

**Default env, out of distribution for PPO** ([configs/env_default.yaml](configs/env_default.yaml):
8–16 obstacles, start and goal at least 6 m apart, 30 s limit). The PPO policies
never saw this density in training. Held-out seeds; 471 of the 500 layouts have a
blocked straight path.

| Method | Success [95% CI] | Collision | Out of bounds | Timeout | Mean steps | Path eff. | Blocked-path success (n=471) |
|---|---|---|---|---|---|---|---|
| Random actions | 0.0% [0, 1] | 78.2% | 14.6% | 7.2% | 376 | – | 0.0% [0, 1] |
| Fly straight at goal (ignores depth) | 23.2% [20, 27] | 76.8% | 0% | 0% | 81 | 0.99 | 18.5% [15, 22] |
| Potential field, untuned gains | 69.4% [65, 73] | 6.4% | 0% | 24.2% | 304 | 0.96 | 67.7% [63, 72] |
| Potential field, tuned gains | 85.6% [82, 88] | 2.2% | 0% | 12.2% | 282 | 0.97 | 84.7% [81, 88] |
| PPO v0, best checkpoint (225k) | 75.0% [71, 79] | 18.0% | 6.0% | 1.0% | 150 | 0.86 | 73.7% [70, 77] |
| PPO v0, final (500k) | 10.6% [8, 14] | 71.2% | 18.2% | 0% | 163 | 0.50 | 9.8% [7, 13] |
| **PPO stable, best checkpoint (425k)** | **88.6% [86, 91]** | 8.4% | 2.6% | 0.4% | 170 | 0.85 | 88.3% [85, 91] |
| **PPO stable, final (500k)** | **89.2% [86, 92]** | 8.2% | 2.6% | 0% | 165 | 0.85 | 89.0% [86, 91] |

Trained only on 0–3 obstacles, the stable PPO policy still reaches 89% at 8–16
obstacles. That is level with the tuned planner (the intervals overlap), and it
needs ~40% fewer steps. Its failures are collisions (8%) and leaving the arena (3%),
which is what training on denser scenes has to fix. The unstable v0 final policy
collapses to 11%.

### Curriculum run: success target (fixed before training)

Next run: `configs/train_curriculum.yaml`, a single seed (0), 2M steps. Stages: easy
for 0–300k steps, then medium ([configs/env_medium.yaml](configs/env_medium.yaml): 4–8
obstacles, start and goal at least 4.5 m apart) for 300k–800k, then default for
800k–2M. In each later stage, 20% of episodes are drawn from the previous stage.
PPO settings are the stable run's: target_kl 0.02, and the LR decays linearly to 0
over the full 2M steps. This target was written and committed before the run
started, and it will be reported whether it is met or not:

- **Judged on the final checkpoint** (`final_model.zip`), not the best one, using
  the **500 held-out seeds of env_default**:
  - success **≥ 93%**
  - collisions **≤ 4%**
- **Versus the tuned planner** (85.6%, 95% Wilson interval [82.2%, 88.4%] on the
  same seeds): the run is reported as beating it only if the two 95% intervals do
  not overlap. With 500 seeds that needs about 91.2% success (456/500) or more, so
  meeting the 93% target implies it. A result between 85.6% and 91.2% is reported
  as "not distinguishable", not as a win.
- Also reported, with no pass/fail threshold: the best checkpoint, held-out results
  on env_easy (to check for forgetting), and the default and easy eval curves over
  training.

### Curriculum run: result

`curriculum_s0` ran to 2,000,896 steps in 200 min (167 steps/s end-to-end) from
commit `5817163`. Nothing was changed during the run. Held-out seeds (500 each);
the tuned planner was re-run in the same evaluation and reproduced its earlier
numbers exactly.

**env_default** (471 of 500 layouts have a blocked straight path):

| Method | Success [95% CI] | Collision | Out of bounds | Timeout | Mean steps | Path eff. | Blocked-path success |
|---|---|---|---|---|---|---|---|
| Potential field, tuned gains | 85.6% [82.2, 88.4] | 2.2% | 0% | 12.2% | 282 | 0.97 | 84.7% [81, 88] |
| PPO curriculum, best checkpoint (1.69M), *reference only* | 95.6% [93.4, 97.1] | 2.2% | 2.2% | 0% | 146 | 0.88 | 95.3% [93, 97] |
| **PPO curriculum, final (2.0M)** | **93.6% [91.1, 95.4]** | **6.2%** | 0.2% | 0% | 142 | 0.88 | 93.2% [91, 95] |
| PPO curriculum, seed 1, final (2.0M) | 94.8% [92.5, 96.4] | 4.8% | 0.2% | 0.2% | 137 | 0.90 | 94.5% [92, 96] |

**env_easy** (forgetting check; 129 of 500 layouts blocked):

| Method | Success [95% CI] | Collision | Out of bounds | Timeout | Mean steps | Path eff. |
|---|---|---|---|---|---|---|
| Potential field, tuned gains | 97.8% [96.1, 98.8] | 0.2% | 0% | 2.0% | 127 | 0.99 |
| PPO curriculum, best checkpoint (1.69M), *reference only* | 99.6% [98.6, 99.9] | 0.2% | 0.2% | 0% | 103 | 0.94 |
| PPO curriculum, final (2.0M) | 99.0% [97.7, 99.6] | 0.6% | 0.2% | 0.2% | 103 | 0.94 |
| PPO curriculum, seed 1, final (2.0M) | 99.6% [98.6, 99.9] | 0.4% | 0% | 0% | 101 | 0.91 |

**Success target met, collision target missed.** The pre-registered target as a
whole is therefore **not met**. Judged on the final checkpoint, held-out env_default:

| Criterion | Target | Final checkpoint | Result |
|---|---|---|---|
| Success | ≥ 93% | 93.6% [91.1, 95.4] | met |
| Collisions | ≤ 4% | 6.2% (31 of 500) | **missed** |
| Beats the tuned planner (non-overlapping 95% CIs) | report | 91.1% lower bound vs 88.4% upper bound | yes, on success |

The final checkpoint beats the planner on success, but it collides about 2.8× as
often (6.2% vs the planner's 2.2%). Most of its failures are collisions; the
planner's are timeouts (12.2%).

The best checkpoint row is a **reference only**. It was chosen on the 100 selection
seeds, and the target was fixed on the final checkpoint before the run, so its
2.2% collision rate does not count towards the target. From 1.13M steps to the end, the
selection-seed eval stayed at 92–97%, so the final-vs-best gap is mostly
which point of a noisy plateau each one is, not a late decline. There is no
forgetting on the easy stage (99.0% final). Full tables:
[results/final_eval/curriculum_s0/](results/final_eval/curriculum_s0/).

**Finding: a full collapse at the medium → default switch, then recovery.**
The policy collapsed on every env within about 20k steps of the switch to the
default stage at 800k, and recovered without intervention by about 970k. Per-update
TensorBoard values are in
[results/curriculum_s0/collapse_780k_970k.csv](results/curriculum_s0/collapse_780k_970k.csv):

| Window (steps) | approx_kl mean / max | Updates stopped after epoch 1 | Value loss mean / max | Rollout OOB at window end | Rollout success at window end |
|---|---|---|---|---|---|
| 780k–798k (medium) | 0.028 / 0.031 | 1 of 9 | 0.43 / 1.18 | 5% | 91% |
| 798k–820k (switch) | 0.031 / 0.055 | **11 of 11** | **1.84 / 2.85** | **84%** | **0%** |
| 820k–870k | 0.021 / 0.035 | 3 of 23 | 0.20 / 0.43 | 89% | 0% |
| 870k–922k | 0.022 / 0.036 | 0 of 25 | 0.26 / 0.50 | 66% | 0% |
| 922k–970k (recovery) | 0.027 / 0.048 | 1 of 22 | 0.81 / 1.64 | 14% | 80% |

- The onset is within a rollout or two of the switch. Value loss quadrupled as
  default-stage episodes entered, and every update from 798k to 820k hit the KL
  limit in its first epoch. The policy drifted to flying out of the arena: rollout
  out-of-bounds 5% → 84%, success 91% → 0%.
- Evals at 819k: 0% on default and 0% on easy (it had been 99% on easy at 768k).
  At 870k: 0% / 1%. At 921.6k: 15% / 63%. At 972.8k: 90% / 98%.
- `target_kl` limited each individual update (KL ≤ 0.055), but it did not stop a
  sustained drift over about 10 consecutive updates. The learning rate was still
  1.8e-4 at the switch.
- The same failure mode appeared earlier, in milder form: during the medium stage,
  the default-env eval slid from 89% (512k) to 47% (717k), with out-of-bounds rising
  from 5% to 50%, while the medium and easy stages stayed at 94% and 98–100%.
- **The cause is not established.** One plausible but untested explanation is that
  the value function, fitted to medium-stage returns, gave badly scaled advantages
  on default episodes, and the policy followed them. Over the whole run, 157 of the
  937 logged updates had approx_kl > 0.03.

![Collapse at the medium -> default switch](results/curriculum_s0/collapse_780k_970k.png)

### Second seed (`curriculum_s1`) and two-seed summary

`curriculum_s1` used the identical config with only `seed=1` changed (training seeds
1,000,000 + worker + 8k, disjoint from the selection and held-out seeds). It ran
to 2,000,896 steps in 198.6 min from commit `370dce9`. Its best checkpoint is
the final one (the last eval was a new best, at the same step and with identical
weights), so no checkpoint choice was involved. The tuned planner was re-run in
the same evaluation and matched the seed 0 evaluation episode for episode
(600 of 600 rows identical, on both envs).

Each seed is reported separately, with its own 500-seed interval. The two runs
are **not pooled**: they are two training runs evaluated on the same 500 layouts,
not 1,000 independent samples.

| Held-out env_default (500 seeds) | Success [95% CI] | Collision [95% CI] | Success ≥ 93% | Collisions ≤ 4% | CI separates from planner |
|---|---|---|---|---|---|
| Potential field, tuned gains | 85.6% [82.2, 88.4] | 2.2% [1.2, 3.9] (11) | – | – | – |
| PPO curriculum, seed 0, final | 93.6% [91.1, 95.4] | 6.2% [4.4, 8.7] (31) | met | **missed** | yes (91.1 > 88.4) |
| PPO curriculum, seed 1, final | 94.8% [92.5, 96.4] | 4.8% [3.2, 7.0] (24) | met | **missed** | yes (92.5 > 88.4) |

**Both seeds: success target met, collision target missed.** The pre-registered
target is not met for either seed. Both final checkpoints beat the planner on
success with non-overlapping intervals, and both collide more often than it does
(2.2× and 2.8×). The planner's failures are mostly timeouts (12.2%). On env_easy
both seeds stay at 99.0–99.6%, so neither shows forgetting.

**Training dynamics differed between the seeds** (selection-seed evals, 100 seeds
each):

- **Seed 0** collapsed fully at the medium → default switch (0% on every env at
  819k) and recovered by about 970k (see the finding above).
- **Seed 1** did not collapse at the default switch: 76% at 768k and 819k, then 94%
  at 870k. It dipped instead right after the **easy → medium** switch:
  - default eval 83% (256k) → **43%** (307k), with collisions 13% → 56%, not out
    of bounds
  - easy eval 98% → 92%
  - recovered to 85% / 99% at 358k and 95% / 100% at 410k
  - during the medium stage, its default eval drifted from 95% (410k) to 76%
    (768k), mostly through collisions
- **One of two seeds collapsed at the default switch (seed 0).** The cause is not
  established. Two seeds are too few to estimate how often this happens, or
  whether the seed 1 dip is a milder form of the same mechanism.
- **Selection evals are noisy.** Seed 1's last two default evals were 94% / 6%
  collisions (1,996,800 steps) and 98% / 2% (2,000,896 steps). That is 4,096 steps
  apart, at a learning rate of about 5e-7.

Full tables: [results/final_eval/curriculum_s1/](results/final_eval/curriculum_s1/).

Full tables, including the selection seeds and the clear-path subset:
[results/final_eval/env_easy/summary.md](results/final_eval/env_easy/summary.md),
[results/final_eval/env_default/summary.md](results/final_eval/env_default/summary.md)
(per-episode rows in `episodes.csv`).

### Planner tuning

`scripts/tune_planner.py` runs a 30-config grid on the planner gains: repulsion
gain {0.1, 0.25, 0.5, 1.5, 4}, influence distance {1.5, 2, 2.5} m, lateral gain
{0.3, 0.6}. It runs on the **selection seeds only**, separately for each env. Both
envs picked the same config (gain 0.5, influence 2.5 m, lateral gain 0.6), which is
now in [configs/planner_pf.yaml](configs/planner_pf.yaml). The untuned defaults are
kept in `planner_pf_untuned.yaml`.

| Env | Untuned (selection) | Tuned (selection) | Untuned (held-out) | Tuned (held-out) | Grid range (selection) |
|---|---|---|---|---|---|
| easy | 95% | 97% | 97.8% | 97.8% | 83–97% |
| default | 73% | 86% | 69.4% | 85.6% | 30–86% |

Tuning matters only in clutter, and the gain carries over to held-out seeds. The
first grid stopped at gain 0.5, so gains 0.1 and 0.25 were added. Both are clearly
worse: on default, the best gain-0.25 config reaches 61% and the best gain-0.1 config
41%, because they time out (weak repulsion leaves the planner stuck against obstacles).
The gain optimum therefore lies between the grid values, and the winner did not
change, so the held-out rows above did not need a rerun. Influence distance 2.5 m is
still the largest value tried. The widened grid reused the 18 earlier results
(`--reuse`), after re-running the untuned and the previous winning config and checking
that they matched exactly. Full tables: `results/final_eval/planner_tuning_env_{easy,default}.csv`.

### Training stability: KL early stop and learning-rate decay

The first run (`easy_ppo_seed0`: constant LR 3e-4, no KL limit) peaked at 100%
eval success at 225k steps, then slid to 74% by 500k. The only change in
`easy_ppo_s0_stable` was `target_kl: 0.02` and a learning rate decaying linearly
to 0 (same seed, env, steps, n_envs, rollout and batch size). Numbers from
TensorBoard, over updates after 225k steps:

| | v0 (constant LR) | stable (target_kl 0.02, linear LR) |
|---|---|---|
| approx_kl max / mean | 0.169 / 0.082 | 0.030 / 0.012 |
| Updates with approx_kl > 0.03 | 135 of 137 | 2 of 137 (max 0.0304) |
| clip_fraction max / mean | 0.452 / 0.322 | 0.227 / 0.095 |
| Action std at 500k | 0.340 | 0.462 |
| Eval success (selection seeds), best → final | 100% → 74% | 100% → 96% |
| Held-out success, best / final checkpoint | 98.4% / 78.8% | 97.4% / 97.2% |

The success criteria set beforehand were approx_kl below ~0.03, eval success at
or above 95% from ~225k through 500k, and the final checkpoint close to the best.
Two were met (maximum KL 0.0304). The third missed by one eval point: 93% at 250k;
every eval from 275k on was at least 95%. Early stopping fired in 13 of the 244
updates, all before 350k steps. After that the decayed learning rate alone kept the
KL low.

SB3 trains in whole rollouts, so the run overshoots `total_timesteps` slightly. The
linear schedule then went negative, and the last update used LR −1.06e-6. The
schedule is now clamped at 0.

![PPO diagnostics: v0 vs stable](results/easy_ppo_s0_stable/ppo_diagnostics.png)

## Setup

Tested on the hardware listed above. Everything is installed into a dedicated conda
env (`dronenav`, Python 3.10); no sudo and no system-wide installs are needed.

```bash
git clone <this repo> ~/drone-nav-rl && cd ~/drone-nav-rl
scripts/setup_jetson.sh --dry-run   # print every step without running it
scripts/setup_jetson.sh             # create / update the env (re-runnable)
conda activate dronenav
python scripts/check_env.py         # versions, CUDA, TensorRT, power mode, 20-step sim
```

`setup_jetson.sh` does the following, skipping any step that is already done:

1. Creates conda env `dronenav` with Python 3.10. JetPack 6 PyTorch wheels are built
   for 3.10, so a newer base Python cannot be used.
2. Sets `PYTHONNOUSERSITE=1` as an env variable (see known issues).
3. Installs `torch==2.11.0` and `torchvision==0.26.0` from the Jetson index
   `https://pypi.jetson-ai-lab.io/jp6/cu126`.
4. Installs `requirements.txt` with torch/torchvision held fixed by a pip
   constraints file, so no other package can replace the CUDA wheels.
5. Clones **gym-pybullet-drones at commit
   `781e4340fd1a83d643ae8f874b9ec0172d0a99d3`** into `~/src/gym-pybullet-drones`
   and installs it with `pip install --no-deps --ignore-requires-python -e`.
6. Symlinks JetPack's TensorRT 10.3 Python bindings into the env.
7. Installs this repo in editable mode (`pip install --no-deps -e .`).
8. Runs `scripts/check_env.py`.

`requirements-lock.txt` holds the exact frozen package set of the reference env.

### Setup notes / known issues

- **User site-packages leak.** The Jetson already had packages, including a torch
  build, in `~/.local/lib/python3.10/site-packages`. Python puts user site-packages
  on `sys.path` for every 3.10 interpreter, so the new conda env silently imported
  that torch, and `pip install` reported "already satisfied" without installing
  anything into the env. The fix is to set `PYTHONNOUSERSITE=1` only for this env:
  `conda env config vars set PYTHONNOUSERSITE=1 -n dronenav`, which applies on
  `conda activate`. `check_env.py` fails if any package loads from `~/.local`.
- **gym-pybullet-drones version constraints.** At the pinned commit, its
  `pyproject.toml` declares `python ^3.12`, `torch ^2.13`, `numpy ^2.5`, `scipy ^1.18`
  and similar. None of those can be met with JetPack 6 PyTorch (Python 3.10,
  torch 2.11). The code itself compiles and runs on 3.10, so it is installed with
  `--no-deps` (its runtime dependencies `scipy`, `transforms3d`, `control` and
  `pettingzoo` are listed in `requirements.txt` instead) and
  `--ignore-requires-python`. As a result, **`pip check` prints warnings about
  gym-pybullet-drones' version requirements. They are expected and harmless**, and
  the headless sim in `check_env.py` confirms that it works. The commit is pinned
  because upstream `main` moves quickly.
- **TensorRT symlinks.** TensorRT is part of JetPack (`/usr/lib/python3.10/dist-packages`)
  and is not on PyPI for aarch64/JP6. Because the env also uses Python 3.10, the
  system `tensorrt`, `tensorrt_dispatch` and `tensorrt_lean` packages (and their
  `.dist-info`) are symlinked into the env's site-packages. If JetPack is upgraded,
  rerun the setup script.
- **onnxruntime is CPU-only.** The PyPI `onnxruntime` wheel for aarch64 only has the
  CPU execution provider. It is used to check that the ONNX export is correct; GPU
  inference on the Orin uses TensorRT (a CUDA/TensorRT onnxruntime build from the
  Jetson index is an option for later). The warning
  `GPU device discovery failed ... /sys/class/drm/card1/device/vendor` that
  onnxruntime prints on import is harmless on Jetson.
- **`conda` inside scripts.** `conda` is normally a shell function defined in
  `.bashrc`, so `setup_jetson.sh` looks up the conda executable itself
  (`$CONDA_EXE`, or `~/miniconda3/bin/conda`, etc.).
- **Power mode.** Benchmarks are run in MAXN (`nvpmodel -q`). The scripts never
  change the power mode.
- **pybullet is built without numpy support** (`pybullet.isNumpyEnabled() == 0`):
  pip compiles it in an isolated build environment where numpy is not present.
  Camera images therefore come back as Python sequences. This was measured as a
  minor cost next to rendering and control; see Benchmarks.

## Environment

`envs/nav_env.py`, `DroneNavEnv`: a Gymnasium env built on gym-pybullet-drones'
`BaseAviary`. Every parameter is set in [configs/env_default.yaml](configs/env_default.yaml),
and the code has no built-in defaults.

- **Arena:** 10×10×3 m. Start and goal are at least 6 m apart horizontally, and
  the drone starts hovering, facing the goal (±30°).
- **Obstacles:** 8–16 floor-standing boxes and cylinders. Half of them are placed
  near the start-goal line. Each layout keeps 1 m clear around the start and the
  goal, keeps 0.6 m between obstacles, and stays inside the arena.
- **Observation (`Dict`):**
  - `depth`: `(k, 64, 64)` float32 in [0, 1], metric depth divided by the 5 m
    maximum range, from a forward-facing camera rigidly mounted on the drone.
    Gaussian noise and pixel dropout are optional, and `k` is the frame stack.
  - `state`: `(7,)`, made of the goal vector and the velocity in the yaw-aligned
    body frame, plus the yaw rate.
- **Action:** `[-1, 1]^4`, scaled to forward/lateral/vertical velocity and yaw rate
  (1.0 / 0.5 / 0.5 m/s, 1 rad/s). The policy acts at 20 Hz. gym-pybullet-drones'
  `DSLPIDControl` tracks the commands at 120 Hz, and physics runs at 240 Hz.
- **Reward:** progress (the reduction in distance to the goal), a time penalty, an
  action-smoothness penalty, and collision / out-of-bounds penalties plus a success
  bonus. Each term is reported separately in `info["reward_terms"]`.
- **Episode end:** `success`, `collision` (contact with an obstacle or the ground),
  `out_of_bounds`, or `timeout` (30 s). The reason is in `info["termination_reason"]`.
- **Depth:** rendered with PyBullet's CPU TINY renderer. The non-linear OpenGL depth
  buffer is converted to metric depth with `z = far·near / (far − (far − near)·d)`,
  and tests check this against rendered walls at known distances.

## Training

`agents/train.py`, configured by [configs/train_default.yaml](configs/train_default.yaml)
(one-line rationale per hyperparameter):

- **PPO (stable-baselines3):** 8 `SubprocVecEnv` CPU workers. The network and the
  PPO updates run on the Orin's GPU. Rollouts are 2048 steps, with batch 512,
  10 epochs, learning rate 3e-4 decaying linearly to 0, `target_kl` 0.02 (SB3 stops an
  update's epochs early once KL exceeds 1.5 × 0.02), γ = 0.99, λ = 0.95, clip 0.2,
  entropy coefficient 0.001. [configs/train_legacy_v0.yaml](configs/train_legacy_v0.yaml)
  reproduces the first run (constant LR, no KL limit).
- **Policy ([agents/policy.py](agents/policy.py), 233k parameters):**
  - Depth: 3× (Conv → ReLU) → Linear(128).
  - State: MLP(64, 64).
  - The two are concatenated and feed separate Tanh MLP heads for the policy and
    the value (128, 64).
  - Only Conv, ReLU, Gemm, Flatten, Concat and Tanh are used, and the tests check
    this on the exported graph. The deterministic actor exports to ONNX and matches
    PyTorch within 1e-4.
- **Reward-only normalisation:** `VecNormalize(norm_obs=False, norm_reward=True)`.
  - The depth image and the state vector are never normalised. Depth is already in
    [0, 1] with a physical meaning, and the deployed network sees exactly what the
    env produces, so no running statistics have to be shipped with the model.
  - Rewards are scaled by a running estimate of the return's standard deviation.
    This keeps value targets at roughly unit scale when the reward weights or the
    curriculum stage change. It affects training only: inference never sees rewards,
    and `vecnormalize.pkl` is needed only to resume a run.
- **Curriculum (optional, `curriculum:` keys):** each stage has an env YAML and a
  start step ([agents/curriculum.py](agents/curriculum.py)). While stage k ≥ 1 is
  active, each new episode comes from stage k−1 with probability
  `prev_stage_fraction` (default 0.2), so training on earlier stages does not stop
  abruptly. The draw is a function of the episode seed, so the mix is reproducible.
  A stage change applies to episodes that start after it. Rolling success and the
  episode share per stage are logged under `curriculum/*`.
- **Seeds:** each training episode is reset with an explicit seed
  `seed·10⁶ + worker + 8k`. Eval uses the fixed seeds `10⁹ … 10⁹+99`, and a check
  raises an error if the two ranges could ever overlap.
- **Logging (TensorBoard):**
  - Episode return and length.
  - Rolling (100-episode) success, collision, out-of-bounds and timeout rates.
  - Each reward term separately, plus path length.
  - Steps/s, rollout time and update time.
  - `eval/*` from the fixed-seed deterministic eval (every 25k steps by default).
    Each env listed in `eval.extra_envs` is evaluated on the same seeds and logged
    as `eval_<env>/*` and `eval_<env>.csv`. `best_model.zip` is always chosen on
    the primary env.
- **Eval workers:** 8 CPU processes running the exported ONNX actor on onnxruntime.
  PyTorch's CPU convolutions take 13 ms per call on this Jetson build, against
  0.25 ms for onnxruntime with identical outputs.
- **Run directory** `runs/<name>/`:
  - Resolved train and env configs, git commit (plus a diff if the tree was dirty).
  - TensorBoard logs, `eval.csv`, and resumable checkpoints every 50k steps
    (`checkpoints/step_*/`).
  - `best_model.zip` (best eval success rate) and `final_model.zip`.

- **Resume (`--resume`):** the Jetson can lose power, so each checkpoint holds
  everything needed to continue ([agents/checkpoint.py](agents/checkpoint.py)):
  - model weights and Adam state
  - VecNormalize statistics
  - the curriculum stage
  - each worker's episode-seed counter
  - torch, CUDA, numpy and Python RNG states
  - the eval state (best score, last eval step)
  - a hard link to the best model as of that step

  Checkpoints are taken right after a PPO update. Each one is written to a `.tmp`
  directory and then renamed, so the newest complete checkpoint is always valid.
  `--resume` rebuilds the run from its saved `config.yaml` and continues the LR
  schedule over the original `total_timesteps`. It drops any eval rows and best
  model written after that checkpoint, and logs the resume in `git.txt`. Episodes
  that were running at the checkpoint are lost and their seeds are skipped, so a
  resume continues the run but is not bit-identical to one that never stopped.
  `tests/test_resume.py` SIGKILLs a tiny run after a checkpoint, resumes it, and
  checks at every later checkpoint that the step count, LR, Adam step count,
  VecNormalize count, stage, seed counters and eval CSVs all match what an
  uninterrupted run would have.

## Usage

```bash
pytest                                                         # unit tests (incl. two tiny kill/resume trainings)
python scripts/smoke_env.py --episodes 8                       # random-action episodes, frames + plot -> results/smoke/
python scripts/bench_vecenv.py                                 # env throughput vs number of workers
python scripts/eval_baselines.py                               # random + go-to-goal on the eval seeds

# PPO training, detached so it survives a dropped SSH/IDE session
nohup setsid python -u -m agents.train --run-name easy_ppo_seed0 \
    > runs/easy_ppo_seed0.log 2>&1 < /dev/null &
grep '^\[eval\]' runs/easy_ppo_seed0.log                       # one line per eval
tensorboard --logdir runs/ --bind_all                          # then open http://<orin-ip>:6006
python scripts/plot_run.py runs/easy_ppo_seed0                 # learning curve + eval trajectories -> results/

# curriculum run (2M steps); after a power cut, the same command with --resume continues it
nohup setsid python -u -m agents.train --config configs/train_curriculum.yaml --run-name curriculum_s0 \
    > runs/curriculum_s0.log 2>&1 < /dev/null &
nohup setsid python -u -m agents.train --run-name curriculum_s0 --resume \
    >> runs/curriculum_s0.log 2>&1 < /dev/null &

python scripts/tune_planner.py --env configs/env_easy.yaml      # planner gain grid on selection seeds
python scripts/final_eval.py --env configs/env_easy.yaml       # all policies, selection + held-out seeds
python scripts/final_eval.py --env configs/env_default.yaml    #   -> results/final_eval/<env>/summary.md
python scripts/plot_ppo_diagnostics.py runs/easy_ppo_s0_stable runs/easy_ppo_seed0 \
    --out results/easy_ppo_s0_stable/ppo_diagnostics.png       # KL / clip / std / LR panels
# deployment (settings and pass criteria in configs/deploy.yaml; run only when no training is running)
python -m deploy.export_onnx                                   # actor -> ONNX, checked vs PyTorch
python -m deploy.record_obs                                    # calibration + agreement observations (own seeds)
python -m deploy.build_trt                                     # TensorRT FP32 / FP16 / INT8 engines
python -m deploy.benchmark                                     # latency, FPS, power, action agreement, held-out task
python -m deploy.benchmark --config configs/deploy_s0.yaml --skip-latency   # seed 0: agreement + task only
DRONENAV_TRT_TESTS=1 pytest tests/test_deploy.py               # GPU engine-build tests (skipped by default)
```

## Repository layout

```
envs/        Gymnasium env on gym-pybullet-drones, random obstacle generator, depth sensor
agents/      PPO training, policy network (CNN feature extractor), curriculum, resumable checkpoints
baselines/   go-to-goal, random, depth potential-field planner
eval/        success / collision rate, path length, plots
deploy/      ONNX export, TensorRT engine build, Jetson inference
hil/         policy server + simulator client over TCP (protocol, server, client); spec in hil/SPEC.md
configs/     YAML configs for env, training and evaluation
docs/        laptop_setup.md: Windows simulator client for hardware-in-the-loop
results/     tables, curves and benchmark numbers (committed; videos are not)
docker/      Dockerfiles (planned, empty)
demo/        GIFs of held-out replays (MP4s in demo/videos/ are git-ignored)
scripts/     setup_jetson.sh, check_env.py, smoke_env.py, bench_vecenv.py
tests/       pytest suite (config, depth conversion, layouts, env behaviour)
```

## Benchmarks

Measured with `deploy/benchmark.py` on the Orin. Setup:
- **Board:** MAXN power mode, clocks locked with `jetson_clocks`, checked from
  sysfs before and after the run. All 12 CPU cores ran at min = max = 2201.6 MHz and
  the GPU at min = max = 1300.5 MHz. EMC is not readable without root, so it was not
  checked. The desktop session (Xorg, gnome-shell) was running.
- **Software:** TensorRT 10.3, torch 2.11, onnxruntime 1.23.
- **Pass criteria:** the tolerances and pass criteria in
  [configs/deploy.yaml](configs/deploy.yaml) were fixed before any engine was built.

**Model:** the seed 1 final checkpoint, **chosen after seeing both seeds' held-out
results** (94.8% vs 93.6% success). Both seeds have the same architecture, so
latency and power apply to both. Seed 0 got the accuracy checks only (agreement and
task). Full reports:
[results/deploy/curriculum_s1/benchmark.md](results/deploy/curriculum_s1/benchmark.md)
and [results/deploy/curriculum_s0/benchmark.md](results/deploy/curriculum_s0/benchmark.md).

**Engines.** Built at batch 1, with a profile allowing up to batch 8.
- **FP32:** TF32 is cleared, so it is true FP32.
- **FP16:** the FP16 flag is set.
- **INT8:** post-training calibration (entropy calibrator) on **2,176
  observations**, recorded with the FP32 actor on 64 of the run's own **training**
  seeds. These were episodes from the default stage, recorded on env_default. No
  held-out or selection seed was used.
- **Per-layer check:** reading the kernel names confirms that all 9 conv/GEMM
  layers run in the engine's precision.

Two settings were changed after the first build, before any number was measured:
- TensorRT's default TF32 had turned the "FP32" engine into TF32.
- With INT8 merely *permitted*, TensorRT picked no INT8 kernel at all at batch 1.
  The conv and GEMM layers are now requested in INT8.

**Latency, power, agreement** (batch 1, seed 1):
- **What is timed:** one control-loop decision per timed iteration, on recorded
  observations: 300 warm-up runs, then 3,000 timed runs.
- **Loop:** preprocess (obs dict → float32 batch), inference (host→device copy,
  network, device→host copy, synchronised), and clip.
- **Power:** the sum of the VDD_GPU_SOC, VDD_CPU_CV and VIN_SYS_5V0 rails from
  tegrastats (100 ms sampling), over 20 s of back-to-back decisions per backend.
  Idle was 17.46 W.
- **Agreement:** max |action − PyTorch FP32 (CPU)| over 2,218 recorded
  observations from seeds used nowhere else. Actions are in [−1, 1].

| Backend | Precision | Loop mean / p50 / p95 / p99 (ms) | FPS | Power (W) | Above idle (W) | mJ / decision (above idle) | Max action diff | Agreement (tol) |
|---|---|---|---|---|---|---|---|---|
| PyTorch (CUDA) | FP32 | 3.07 / 2.72 / 5.45 / 6.56 | 325 | 19.11 | 1.65 | 5.16 | 6.6e-7 | reference GPU |
| ONNX Runtime (CPU, 1 thread) | FP32 | 0.27 / 0.26 / 0.29 / 0.31 | 3,734 | 19.13 | 1.68 | 0.45 | 7.8e-7 | pass (1e-4) |
| TensorRT | FP32 | 1.18 / 0.43 / 5.70 / 5.92 | 850 | 19.48 | 2.02 | 2.48 | 5.4e-7 | pass (1e-3) |
| TensorRT | FP16 | 1.25 / 0.44 / 6.14 / 6.33 | 801 | 18.88 | 1.42 | 1.83 | 5.6e-3 | pass (2e-2) |
| TensorRT | INT8 | 1.23 / 0.48 / 6.14 / 6.41 | 815 | 18.39 | 0.93 | 0.93 | **1.43** | **FAIL** (1e-1) |

- **Fastest backend:** for this small network at batch 1, **ONNX Runtime on one
  CPU core is the fastest and most predictable**. TensorRT's median (0.43 ms) is
  dominated by launch and copy overhead, and INT8 and FP16 bring no speed-up.
- **GPU tails:** every GPU backend shows a bimodal tail. About 15–26% of calls take
  about 6 ms, so the mean is far above the median.
  - The tail is still there with tegrastats off, so the sampling thread is not the
    cause.
  - The cause is not established. Sharing the GPU with the desktop compositor is
    one untested candidate.
  - Even the p99 of 6.6 ms is far inside the 50 ms control period (20 Hz).
- **Preprocess + postprocess:** 0.02–0.03 ms on every backend.
- **Power differences are small:** 1–2 W above a 17.5 W idle, from one 20 s window
  each. Treat them as rough. Temperatures at the end: tj 53.3 °C, GPU 49.0 °C.

**Held-out task performance** (500 env_default seeds, engine in the loop, batch 1,
4 workers). FP16 and INT8 pass if success drops ≤ 1 pp and collisions rise ≤ 1 pp
versus TensorRT FP32:

| Seed | Engine | Success [95% CI] | Collision [95% CI] | OOB | Timeout | vs TRT FP32 | Same outcome as TRT FP32 |
|---|---|---|---|---|---|---|---|
| 1 | ONNX Runtime FP32 (final_eval) | 94.8% [92.5, 96.4] | 4.8% [3.2, 7.0] | 0.2% | 0.2% | – | 497 / 500 |
| 1 | TensorRT FP32 | 94.6% [92.3, 96.3] | 5.0% [3.4, 7.3] | 0.2% | 0.2% | reference | – |
| 1 | TensorRT FP16 | 94.8% [92.5, 96.4] | 5.2% [3.6, 7.5] | 0% | 0% | +0.2 / +0.2 pp: pass | 484 / 500 |
| 1 | TensorRT INT8 | **75.0% [71.0, 78.6]** | **10.6% [8.2, 13.6]** | 8.6% | 5.8% | **−19.6 / +5.6 pp: FAIL** | 366 / 500 |
| 0 | ONNX Runtime FP32 (final_eval) | 93.6% [91.1, 95.4] | 6.2% [4.4, 8.7] | 0.2% | 0% | – | 486 / 500 |
| 0 | TensorRT FP32 | 93.6% [91.1, 95.4] | 6.2% [4.4, 8.7] | 0.2% | 0% | reference | – |
| 0 | TensorRT FP16 | 95.8% [93.7, 97.2] | 4.0% [2.6, 6.1] | 0.2% | 0% | +2.2 / −2.2 pp: pass | 467 / 500 |
| 0 | TensorRT INT8 | **82.2% [78.6, 85.3]** | 6.6% [4.7, 9.1] | 11.0% | 0.2% | **−11.4 / +0.4 pp: FAIL** | 386 / 500 |

- **FP16 keeps task performance on both seeds.** Seed 0's FP16 row (95.8% / 4.0%)
  is *not* an improvement.
  - The closed loop is chaotic: TensorRT FP32 and ONNX Runtime FP32 differ by
    under 1e-6 in their actions, yet still end differently on 3 (seed 1) and 14
    (seed 0) of the 500 seeds.
  - FP16 changes 33 outcomes for seed 0, in both directions. Its +2.2 pp is within
    that noise. It is not a reason to prefer FP16.
- **Post-training INT8 hurts flying, on both seeds.** Success drops by 19.6 pp
  (seed 1) and 11.4 pp (seed 0), mostly through out-of-bounds flights and, on seed
  1, more collisions and timeouts.
  - The action agreement fails by a wide margin: max 1.43 (seed 1) and 2.00
    (seed 0) against a tolerance of 0.1. Mean error is 0.15 and 0.28.
  - The cause is not established. Plausible, untested candidates: per-tensor
    quantization of the 7-dim state input and of the tanh head.
  - Neither mixed precision (e.g. INT8 CNN, FP16 heads), another calibrator, nor
    quantization-aware training was tried.
  - INT8 gives no latency gain at batch 1 here, so there is no reason to deploy it.

### Simulation throughput

Random actions, 64×64 depth rendered every step, MAXN, measured with
`scripts/bench_vecenv.py` (20 s per setting).

| Setting | Env steps/s | Speed-up |
|---|---|---|
| 1 env, in-process | 147 | 1.0× |
| SubprocVecEnv, 4 workers | 466 | 3.2× |
| SubprocVecEnv, 8 workers | 764 | 5.2× |
| SubprocVecEnv, 10 workers | 802 | 5.4× |
| SubprocVecEnv, 12 workers | 715 | 4.9× |

Per env step (single process, after the optimisations below): physics + PID
4.6 ms, depth rendering 2.2 ms, everything else 0.3 ms. The first version ran at
66.5 steps/s, and profiling found two avoidable costs:

1. **The TINY renderer rasterised the drone's own `cf2.dae` mesh** (~4 ms of a
   5.7 ms frame), even though the forward camera can never see it. In headless mode
   the drone's visuals are made fully transparent. A test checks that the depth
   image is bit-for-bit identical.
2. **`DSLPIDControl` is Python/numpy** (about 0.57 ms per call, mostly overhead
   from small `np.cross` calls). Running it at 120 Hz instead of 240 Hz halves the
   cost with the same velocity-tracking error. At 60 Hz, yaw tracking gets 5× worse.

Setting BLAS/OpenMP to one thread per worker made no difference, and the board was
at 51–55 °C (no throttling). The per-worker slowdown at high worker counts comes
from shared CPU and memory resources.

### Training throughput (PPO, 8 workers, MAXN)

| | Steps/s |
|---|---|
| Env only (8 workers, random actions) | 764 |
| PPO iteration (rollout + update) | 205–215 |
| End-to-end over 500k steps (including 21 fixed-seed evals), v0 run | 169 (49.5 min) |
| End-to-end over 500k steps (including 21 fixed-seed evals), stable run | 160 (52.3 min) |

Each 2048-step iteration takes about 7.3 s for the rollout and 2.3 s for the PPO
update. The rollout is dominated by the per-step GPU policy forward pass:
**12.2 ms for a batch of 8**, almost all of it fixed per-call overhead (kernel
launches and host↔device synchronisation) rather than compute. This overhead does
not grow with the batch size, so more envs per forward pass is the main lever.
At the measured rate, **5M steps take about 8.2 h**, or about 6.6 h with evals
spaced further apart.

## Live demo (client/server)

**Client/server deployment on a single machine**, over loopback. The run with the
client on another machine (a laptop, over Wi-Fi) is in
[Real hardware-in-the-loop](#real-hardware-in-the-loop-laptop--orin).
- **Server:** a policy server process (`hil/server.py`: seed 1 final, TensorRT FP16)
  sees only observations and returns actions.
- **Client:** a simulator client process (`hil/client.py`: `DroneNavEnv`, seeds,
  metrics, latency log) connects to it over TCP. The address is configurable, and all
  runs used 127.0.0.1.
- **Protocol:** [hil/SPEC.md](hil/SPEC.md). Each step sends one OBS (64×64 depth +
  7-dim state) and gets one ACT back, with `TCP_NODELAY` and at most one request in
  flight.
- **Data:** [results/hil/](results/hil/) holds summaries, per-episode rows and
  per-step latency logs.

**Held-out results** (500 env_default seeds, deterministic). "Same as local" means
the same (outcome, step count) as running the same engine in-process without
sockets (the TensorRT FP16 row in [Benchmarks](#benchmarks)):

| Run | Success [95% CI] | Collision [95% CI] | Same as local | Deadline misses |
|---|---|---|---|---|
| Local TensorRT FP16, no socket (reference) | 94.8% [92.5, 96.4] | 5.2% [3.6, 7.5] | – | – |
| Lockstep, float32 depth on the wire | 94.8% [92.5, 96.4] | 5.2% [3.6, 7.5] | 500 / 500 | – |
| Lockstep, float16 depth on the wire | 94.8% [92.5, 96.4] | 5.2% [3.6, 7.5] | 500 / 500 | – |
| Realtime 20 Hz (wall clock, 40 ms deadline) | 94.8% [92.5, 96.4] | 5.2% [3.6, 7.5] | 500 / 500 | 2 of 68,941 steps |

**The network layer changes no result.**
- Every episode ends the same way, at the same step, as without sockets.
- The actions received over the socket are bit-identical to the local engine's on
  the same observations (tested on 20 held-out seeds for the FP32 and FP16 engines,
  `tests/test_hil.py`).
- Float16 depth on the wire also changed no outcome. The client still defaults to
  float32.
- The two realtime misses are consecutive steps (77–78) of seed 1000001257: one
  stall of about 130 ms, cause unknown. The drone held its previous action for
  those two steps, and the episode still ended as in the local run.

**Round-trip latency** (client clock: OBS write → ACT fully read, 68,941 steps per
run):

| Run | RTT mean / p50 / p95 / p99 (ms) | Server inference mean / p50 / p99 (ms) | Network + serialisation mean (ms) | Sim step mean (ms) | Share of the 50 ms period: RTT mean / p99 | RTT + sim step mean / p99 |
|---|---|---|---|---|---|---|
| Lockstep | 1.70 / 1.52 / 2.92 / 5.53 | 1.36 / 1.16 / 5.10 | 0.26 | 6.84 | 3.4% / 11.1% | 17.1% / 25.9% |
| Realtime 20 Hz | 3.49 / 3.32 / 6.44 / 7.01 | 2.91 / 2.74 / 6.40 | 0.44 | 7.49 | 7.0% / 14.0% | 22.0% / 29.8% |

- **Where the time goes:** most of the round trip is TensorRT inference, including
  the host↔device copies. Loopback TCP plus serialisation on both ends adds about
  0.25–0.45 ms. This is loopback, not Ethernet.
- **Realtime vs lockstep:** in realtime mode the GPU idles for about 40 ms between
  requests, and inference takes about twice as long (median 2.7 vs 1.2 ms). This
  wasn't investigated further.
- **Worst case:** the slowest round trip in any run was 13.5 ms (27% of the
  period).
- **Power:** tegrastats on the server side, over each whole session, gave 18.8 W
  (lockstep) and 17.5 W (realtime). This is the sum of three rails and includes the
  simulator client on the same board, so it is not the policy's own power.

**Replays** (top-down, 2× real time). PPO flies through the live server; the
tuned planner and go-to-goal fly the same layout locally. PPO's depth input is shown
next to its panel. Seeds are the first held-out seed meeting each fixed rule in
`scripts/render_demo.py`.

| Rule | Held-out seed | PPO (over socket) | Tuned planner | Go-to-goal |
|---|---|---|---|---|
| Straight line clear, all succeed | 1000001031 | success, 108 steps | success, 117 steps | success, 118 steps |
| Straight line blocked | 1000001001 | success, 120 steps | success, 194 steps | collision, 64 steps |
| Planner stalls | 1000001005 | success, 136 steps | timeout, 600 steps | collision, 51 steps |
| PPO collides | 1000001034 | collision, 147 steps | success, 269 steps | collision, 154 steps |

Steps are at 20 Hz (600 steps = the 30 s limit). The outcomes match the 500-seed
runs above (PPO) and `results/final_eval/env_default` (planner, go-to-goal).

![Clear path](demo/clear_path_seed1000001031.gif)
![Blocked straight path](demo/blocked_path_seed1000001001.gif)
![Planner stalls](demo/planner_stalls_seed1000001005.gif)
![PPO collides](demo/ppo_collides_seed1000001034.gif)

**Reproduce** (one command, about 1.5 h, of which the realtime run is about 1 h; it
needs the seed-1 engines from `python -m deploy.build_trt`):

```bash
scripts/run_live_demo.sh                    # 3 held-out runs + GIFs -> results/hil/, demo/
REALTIME=0 scripts/run_live_demo.sh         # skip the 1 h realtime run
```

Running the two processes by hand on one machine (for another machine, see the next
section):

```bash
python -m hil.server --backend trt_fp16          # default bind 127.0.0.1:5555; --backend ort_cpu for ONNX Runtime
python -m hil.client --server 127.0.0.1:5555 --mode lockstep --seeds heldout --out results/hil/<run>
python -m hil.client --server 127.0.0.1:5555 --mode realtime --deadline-ms 40 --seeds heldout --out results/hil/<run>
python scripts/render_demo.py --server 127.0.0.1:5555   # demo GIFs (needs results/hil/lockstep_fp16)
```

## Real hardware-in-the-loop (laptop + Orin)

**Measured on 2026-11-26 (IST), all runs within about 80 minutes**, on my home
Wi-Fi. Per the Orin server log, the echo test ran at about 17:20 and the realtime
run ended at 18:35, all against one continuous `hil.server` process. The simulator
client (`hil.client`) runs on a Windows 11 laptop (Python 3.10) and the policy server
(`hil.server`, TensorRT FP16, seed 1 final, commit `7622fe8`) on the Orin. Raw
results: [results/hil_laptop/](results/hil_laptop/).
- **Laptop:** needs no PyTorch, ONNX Runtime or TensorRT. Its setup (conda env
  `dronenav_client`, PyBullet, gym-pybullet-drones at the same pinned commit) is in
  [docs/laptop_setup.md](docs/laptop_setup.md).
- **Env check:** `python scripts/check_client_env.py` (any OS) runs a 20-step
  headless sim and renders one depth frame.

**Safety.**
- The server has a shared token but **no encryption**. Use it only on your home
  network or your own phone hotspot, **never on public Wi-Fi**, and stop the server
  (Ctrl+C) when done.
- The default bind is loopback. Binding to a LAN address must be explicit, and the
  server refuses it without a token (`--token` or `DRONENAV_HIL_TOKEN`). A missing
  or wrong token is refused with an error.
- The token travels in clear text: it keeps other devices from using the server by
  accident, but it does not protect against an attacker on the same network.
- A client that doesn't finish the handshake within 10 s is dropped.

**How results are compared across machines.** PyBullet physics floats can differ by
platform (CPU, OS, compiler, PyBullet build). On Windows, conda-forge's PyBullet
"3.25" stands in for pip's 3.2.7, which has no Windows wheels.
- An episode can therefore end differently on the laptop even with identical
  actions, so the comparison is by **success and collision rates with 95% Wilson
  intervals, not by per-episode identity**.
- On the same machine (Orin client + Orin server) all runs above matched the local
  engine run on **500 / 500** episodes, outcome and step count.
- With 100 seeds the intervals are wide (about ±5 to 6 pp), so only large differences
  would show.

**Commands.** On the Orin:

```bash
hostname -I                                        # LAN IP (ignore 172.17.x, docker)
python -c "import secrets; print(secrets.token_urlsafe(16))"
export DRONENAV_HIL_TOKEN=<token>
python -m hil.net_echo server --bind <ORIN_IP>:5555   # 1. echo (no inference); Ctrl+C when the laptop's echo test is done
python -m hil.server --bind <ORIN_IP>:5555            # 2-4. policy server; Ctrl+C when done
sudo ufw status                                    # only if "active": the port must be allowed (your decision)
```

On the laptop (Anaconda Prompt, repo root, `set DRONENAV_HIL_TOKEN=<token>`).
Windows Firewall needs no change, because the laptop only connects out.

```bat
python -m hil.net_echo client --server <ORIN_IP>:5555 --out results\hil\laptop_echo.json
python -m hil.client --server <ORIN_IP>:5555 --mode lockstep --seeds 1000001000:20 --out results\hil\laptop_lockstep_20 --reference results\deploy\curriculum_s1\task_episodes.csv --reference-policy trt_fp16
python -m hil.client --server <ORIN_IP>:5555 --mode lockstep --seeds 1000001000:100 --out results\hil\laptop_lockstep_100 --reference results\deploy\curriculum_s1\task_episodes.csv --reference-policy trt_fp16
python -m hil.client --server <ORIN_IP>:5555 --mode realtime --deadline-ms 40 --seeds 1000001000:100 --out results\hil\laptop_realtime_100 --reference results\deploy\curriculum_s1\task_episodes.csv --reference-policy trt_fp16
```

`scripts\run_client.bat check|echo|lockstep20|lockstep100|realtime100 <ORIN_IP>:5555`
runs the same commands.

*As run:* the 100-seed lockstep run was replaced by all 500 held-out seeds
(`--mode lockstep --seeds heldout`, same reference arguments). The other runs used
the commands above. Each `summary.json` records the exact arguments.

**Network only** (`hil.net_echo`: same framing, no inference), round trip in ms,
mean / p50 / p95 / p99 / max. Sample counts are in parentheses. The loopback column was
measured on the Orin, with client and server on the same machine
([results/hil/orin_loopback_echo.json](results/hil/orin_loopback_echo.json)). The
Wi-Fi column is laptop → Orin
([results/hil_laptop/laptop_echo.json](results/hil_laptop/laptop_echo.json)):

| Payload | Pacing (n) | Orin loopback | Laptop → Orin, home Wi-Fi |
|---|---|---|---|
| 64 B | back to back (500) | 0.07 / 0.07 / 0.08 / 0.09 / 0.13 | 5.0 / 3.9 / 6.7 / 11.0 / 215.1 |
| 64 B | 20 Hz (200) | 0.32 / 0.34 / 0.37 / 0.39 / 0.43 | 8.0 / 4.3 / 13.4 / 70.7 / 322.5 |
| OBS float16 depth (8,220 B) | back to back (500) | 0.08 / 0.08 / 0.09 / 0.11 / 0.17 | 19.6 / 22.8 / 26.7 / 212.2 / 253.0 |
| OBS float16 depth (8,220 B) | 20 Hz (200) | 0.34 / 0.36 / 0.41 / 0.46 / 0.48 | 15.6 / 6.0 / 28.5 / 91.8 / 335.1 |
| OBS float32 depth (16,412 B) | back to back (500) | 0.08 / 0.08 / 0.08 / 0.09 / 0.14 | 19.6 / 14.5 / 26.9 / 232.7 / 465.1 |
| OBS float32 depth (16,412 B) | 20 Hz (200) | 0.30 / 0.32 / 0.39 / 0.41 / 0.46 | 21.4 / 23.5 / 27.2 / 30.4 / 33.0 |

- **The network is the main source of latency.** On loopback every round trip is
  under 0.5 ms. Over Wi-Fi the means are 5 to 21 ms.
- In the HIL runs, server queue plus inference averaged about 1 ms of a roughly
  25 ms round trip (latency table below).
- The Wi-Fi tail (max 215 to 465 ms per configuration) was measured on my home
  Wi-Fi only, and another network can behave differently.
- Orin loopback shows no such tail. Which part of the Wi-Fi path causes it
  (laptop, router or the Orin's network interface) was not measured.
- At n = 200, the p99 falls between the third- and second-largest samples.

**Held-out results**, env_default held-out seeds. The reference is the local
TensorRT FP16 evaluation of the same engine on the Orin
([results/deploy/curriculum_s1/task_episodes.csv](results/deploy/curriculum_s1/task_episodes.csv),
`trt_fp16`). All three single-machine runs (Orin client + Orin server: lockstep,
lockstep with float16 depth, and realtime; see
[results/hil/](results/hil/)) matched it on 500 / 500 episodes, outcome and step
count.
"Same outcome" compares the end reason seed by seed.

| Run | Seeds | Success [95% CI] | Collision [95% CI] | Same outcome as reference | Deadline misses |
|---|---|---|---|---|---|
| Reference (Orin, local TensorRT FP16) | first 20 | 100% [83.9, 100] | 0% [0, 16.1] | – | – |
| Laptop client + Orin server, lockstep | first 20 | 100% [83.9, 100] | 0% [0, 16.1] | 20 / 20 | – |
| Reference (Orin, local TensorRT FP16) | all 500 | 94.8% [92.5, 96.4] | 5.2% [3.6, 7.5] | – | – |
| Laptop client + Orin server, lockstep | all 500 | 95.2% [93.0, 96.8] | 4.8% [3.2, 7.0] | 488 / 500 | – |
| Reference (Orin, local TensorRT FP16) | first 100 | 93.0% [86.3, 96.6] | 7.0% [3.4, 13.7] | – | – |
| Laptop client + Orin server, lockstep (subset of the 500 run) | first 100 | 95.0% [88.8, 97.8] | 5.0% [2.2, 11.2] | – | – |
| Laptop client + Orin server, realtime 20 Hz, deadline 40 ms | first 100 | 89.0% [81.4, 93.7] | 11.0% [6.3, 18.6] | 88 / 100 | 2222 / 13831 steps (16.1%) |

- **Lockstep, 20 seeds:** all 20 outcomes match the reference, but 3 of the 20
  episodes end at a different step. The trajectories are therefore not identical
  to the reference, even where the outcome is the same.
- **Lockstep, 500 seeds:** the success and collision rates are close to the
  reference (95.2% vs 94.8%, 4.8% vs 5.2%), and the intervals overlap.
- **12 of the 500 seeds end differently from the reference.** They split both
  ways, 7 collision → success and 5 success → collision:
  - collision → success: 1000001034, 1000001041, 1000001067, 1000001127,
    1000001185, 1000001238, 1000001302.
  - success → collision: 1000001070, 1000001112, 1000001168, 1000001193,
    1000001374.
- **Untested hypothesis** for those differences: the two machines run different
  PyBullet builds. The laptop has PyBullet 3.2.5 from conda-forge on x86 Windows
  (package version "3.25"); the Orin has pip PyBullet 3.2.7 on ARM (aarch64). No
  run has isolated this.
- **Realtime, 100 seeds:** 89.0% success vs 93.0% for the reference on the same
  seeds. The **intervals overlap at 100 seeds, no degradation claim is made.**
- 3 of the 12 seeds that change in realtime (1000001034, 1000001041, 1000001067)
  also change in lockstep, where no deadline is involved.
- **"Deadline misses" in lockstep is not meaningful.** Lockstep has no deadline (the
  client waits for every ACT), so the miss counter is always 0. The `deadline_ms`
  value that `summary.json` records for these runs is unused.

**Latency over the LAN** (laptop client clock; per-step stats from `steps.csv.gz`):

| Run | Steps with an RTT | RTT mean / p50 / p95 / p99 / max (ms) | Server queue + inference mean (ms) | Network + serialisation mean (ms) | Laptop sim step mean (ms) | RTT as share of the 50 ms period (mean / p99) |
|---|---|---|---|---|---|---|
| Laptop lockstep, 500 seeds | 68183 / 68183 | 24.6 / 24.0 / 29.9 / 236.4 / 1199.2 | 0.10 + 1.13 | 23.4 | 5.7 | 49% / 473% |
| Laptop realtime 20 Hz, 100 seeds | 11609 / 13831 (on-time ACTs only) | 24.7 / 24.5 / 29.7 / 38.1 / 51.3 | 0.08 + 0.95 | 23.7 | 5.8 | 49% / 76% |

**What the realtime deadline measures**, from `hil/client.py`:
- **Where the clock starts:** the 40 ms deadline counts from the *scheduled* start of
  each 50 ms period, not from when the OBS is sent. The schedule is a fixed 50 ms
  grid that starts after `env.reset` and does not reset when a step runs late.
- **Where it stops:** when `select` first reports the socket readable.
- **What it covers:** how late the period started (overrun of the previous step's
  round trip and `env.step`, which includes the depth render); draining the previous
  step's late ACT, if any; serialising and sending the OBS; the network both ways;
  and the server's queue and inference.
- **What it does not cover:** this step's own `env.step`, which runs after the
  action is chosen.

**Why the RTT stats and the miss count look inconsistent.** The realtime RTT stats
(mean 24.7, p99 38.1 ms) and the 16.1% miss rate do not contradict each other:
- **The RTT stats cover only on-time steps.** A missed step logs no RTT, so 2222
  steps are absent from the RTT stats, exactly the number of misses. Those stats
  describe the round trips that made the deadline, not the round trips overall.
- **The unpaced lockstep run shows the full distribution on the same link:**
  2.66% of RTTs exceed 40 ms, 1.34% exceed 100 ms, and the maximum is 1199 ms.
- **Every step that starts 40 ms or more late is a certain miss.** By then the
  deadline has already passed when the OBS is sent. In the log, 1347 of the 2222
  misses are such steps (100% of the steps that started that late).
- 446 more misses started 1 to 40 ms late, with a shortened budget. 429 started less
  than 1 ms late. 108 of those 429 also had to drain the previous step's late ACT first.
- **Misses come in runs:** 86.3% of the steps after a miss also miss, against 2.8%
  after an on-time step. There are 324 runs; 88 are a single step and the longest
  is 52 steps.
- *Hypothesis, not tested:* each Wi-Fi stall of the kind shown in the echo tail
  pushes the client behind the fixed schedule, and it misses deadlines until it
  catches up. The data fit this, but no run has isolated it.
- *Not explained:* 84 steps were counted on time although their RTT exceeded 40 ms
  (max 51.3 ms). One possibility is that the `select` timeout overshoots on
  Windows; this is not confirmed.

## Limitations

- **Simulation only:** there is no physical drone, and results are sim-to-sim.
  Real flight is not done.
- **Hardware-in-the-loop was measured once, on one network.** A simulator client on
  a Windows laptop (conda-forge PyBullet) ran against the Orin policy server over
  my home Wi-Fi: lockstep on all 500 held-out seeds and realtime (20 Hz, 40 ms
  deadline) on the first 100. See "Real hardware-in-the-loop (laptop + Orin)".
  Limits of that measurement:
  - **One network:** a single home Wi-Fi network, with all runs within about 80
    minutes on 2026-11-26 (IST). Its latency tail
    (echo max 215 to 465 ms) may not carry over to other networks.
  - **Realtime ran only 100 seeds.** The 95% intervals are 10 to 12 pp wide in
    total, so only large changes in success or collision would show.
  - **The cause of the deadline misses is a hypothesis.** The proposed mechanism
    (Wi-Fi stalls put the client behind its fixed 50 ms schedule) has not been
    isolated in a dedicated test.
  - **84 realtime steps are unexplained:** they were counted as on time although
    their RTT exceeded 40 ms (max 51.3 ms).
  - **`late_by_ms` is logged one row off on missed steps:** the value on a missed
    step is the lateness of the previous step's ACT. The code is unchanged.
  - **The 12 lockstep seeds that end differently** have no confirmed cause. An
    untested hypothesis is the different PyBullet build: 3.2.5 from conda-forge
    on x86 Windows vs pip 3.2.7 on the Orin (ARM).
  - **The injected-delay sweep (`--extra-delay-ms`) has not been run.**
- Depth comes from a perfect simulated camera. Real depth sensors add noise, holes
  and latency, which will be only partly modeled (if at all).
- Obstacles are static boxes and cylinders in a bounded arena, with no moving
  obstacles, wind or complex geometry.
- The low-level controller is gym-pybullet-drones' built-in PID velocity control,
  not a flight stack such as PX4.

## License

MIT, see [LICENSE](LICENSE).
