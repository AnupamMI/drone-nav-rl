# drone-nav-rl

Depth-based obstacle-avoidance navigation for a quadrotor with deep reinforcement
learning. A PPO policy is trained in simulation, compared against a classical
planner, then exported to ONNX / TensorRT and benchmarked on an NVIDIA Jetson AGX
Orin, including a hardware-in-the-loop setup where the simulator streams sensor data
to the Jetson and the Jetson returns control commands.

> **Status:** work in progress. Environment setup is done; the simulator
> environment, training and deployment are being built step by step. Every number
> in this README comes from a real run, and cells still marked *TBD* have not been
> measured yet.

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
- **Baseline:** a classical planner (artificial potential field or DWA) that uses
  the same depth observation.
- **Deployment:** PyTorch → ONNX → TensorRT (FP32/FP16) on the Orin, measured for
  latency and throughput, then run in a closed sim ↔ Jetson loop.

Simulation is built on
[gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones) (PyBullet).

## Results

**Easy stage** ([configs/env_easy.yaml](configs/env_easy.yaml): 0–3 obstacles,
start and goal at least 3 m apart). The eval set is 100 fixed seeds, disjoint from
the training seeds, and the policy is evaluated deterministically. Single training
seed so far.

| Method | Success | Collision | Out of bounds | Timeout | Mean steps | Path efficiency (successful) |
|---|---|---|---|---|---|---|
| Random actions | 0% | 46% | 5% | 49% | 327 | – |
| Fly straight at goal (ignores depth) | 82% | 18% | 0% | 0% | 99 | 0.99 |
| **PPO, best checkpoint (225k steps)** | **100%** | **0%** | 0% | 0% | 110 | 0.94 |
| PPO, final checkpoint (500k steps) | 74% | 13% | 12% | 1% | 142 | 0.83 |
| Potential field / DWA | TBD | TBD | TBD | TBD | TBD | TBD |

Path efficiency = shortest possible path (to the success sphere) / flown path length.
31 of the 100 eval layouts have an obstacle within 0.3 m of the straight start-goal
line. The best PPO checkpoint succeeds on all 31, and the straight-line baseline
fails 18 of them, so the policy does use the depth image to avoid obstacles.

**Known issue: the policy degrades after its peak.** Eval success went from 100% at
225k steps down to ~70–75% by 500k, with collisions rising. Over the same period
PPO's `approx_kl` grew from ~0.02 to ~0.08 and `clip_fraction` from ~0.15 to
0.3–0.39. See [results/easy_ppo_seed0/](results/easy_ppo_seed0/) for the learning
curve and trajectories. Training is being stabilised before the harder stages.

![learning curve](results/easy_ppo_seed0/learning_curve.png)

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
  10 epochs, learning rate 3e-4, γ = 0.99, λ = 0.95, clip 0.2, entropy coefficient 0.001.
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
- **Seeds:** each training episode is reset with an explicit seed
  `seed·10⁶ + worker + 8k`. Eval uses the fixed seeds `10⁹ … 10⁹+99`, and a check
  raises an error if the two ranges could ever overlap.
- **Logging (TensorBoard):**
  - Episode return and length.
  - Rolling (100-episode) success, collision, out-of-bounds and timeout rates.
  - Each reward term separately, plus path length.
  - Steps/s, rollout time and update time.
  - `eval/*` from the fixed-seed deterministic eval every 25k steps.
- **Eval workers:** 8 CPU processes running the exported ONNX actor on onnxruntime.
  PyTorch's CPU convolutions take 13 ms per call on this Jetson build, against
  0.25 ms for onnxruntime with identical outputs.
- **Run directory** `runs/<name>/`:
  - Resolved train and env configs, git commit (plus a diff if the tree was dirty).
  - TensorBoard logs, checkpoints every 50k steps, `eval.csv`.
  - `best_model.zip` (best eval success rate) and `final_model.zip`.

## Usage

```bash
pytest                                                         # unit tests (~45 s)
python scripts/smoke_env.py --episodes 8                       # random-action episodes, frames + plot -> results/smoke/
python scripts/bench_vecenv.py                                 # env throughput vs number of workers
python scripts/eval_baselines.py                               # random + go-to-goal on the eval seeds

# PPO training, detached so it survives a dropped SSH/IDE session
nohup setsid python -u -m agents.train --run-name easy_ppo_seed0 \
    > runs/easy_ppo_seed0.log 2>&1 < /dev/null &
grep '^\[eval\]' runs/easy_ppo_seed0.log                       # one line per eval
tensorboard --logdir runs/ --bind_all                          # then open http://<orin-ip>:6006
python scripts/plot_run.py runs/easy_ppo_seed0                 # learning curve + eval trajectories -> results/

python -m eval.evaluate --config configs/eval.yaml             # PPO vs classical baseline (step 4)
python -m deploy.export_onnx  && python -m deploy.build_trt    # export + TensorRT engine
python -m deploy.benchmark                                     # latency on the Orin
```

## Repository layout

```
envs/        Gymnasium env on gym-pybullet-drones, random obstacle generator, depth sensor
agents/      PPO training, policy network (CNN feature extractor), curriculum
baselines/   classical planner (potential field / DWA)
eval/        success / collision rate, path length, plots
deploy/      ONNX export, TensorRT engine build, Jetson inference
hil/         simulator <-> Jetson client/server (hardware-in-the-loop)
configs/     YAML configs for env, training and evaluation
results/     tables, curves and benchmark numbers (committed; videos are not)
docker/      Dockerfiles
demo/        GIFs / short videos
scripts/     setup_jetson.sh, check_env.py, smoke_env.py, bench_vecenv.py
tests/       pytest suite (config, depth conversion, layouts, env behaviour)
```

## Benchmarks

*To be measured on the Orin in MAXN with batch size 1.*

| Backend | Precision | Mean latency (ms) | p99 latency (ms) | Throughput (inf/s) |
|---|---|---|---|---|
| PyTorch (CUDA) | FP32 | TBD | TBD | TBD |
| ONNX Runtime (CPU) | FP32 | TBD | TBD | TBD |
| TensorRT | FP32 | TBD | TBD | TBD |
| TensorRT | FP16 | TBD | TBD | TBD |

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
| End-to-end over 500k steps (including 21 fixed-seed evals) | 169 (49.5 min) |

Each 2048-step iteration takes about 7.3 s for the rollout and 2.3 s for the PPO
update. The rollout is dominated by the per-step GPU policy forward pass:
**12.2 ms for a batch of 8**, almost all of it fixed per-call overhead (kernel
launches and host↔device synchronisation) rather than compute. This overhead does
not grow with the batch size, so more envs per forward pass is the main lever.
At the measured rate, **5M steps take about 8.2 h**, or about 6.6 h with evals
spaced further apart.

## Limitations

- Simulation only: there is no physical drone. Results are sim-to-sim, and the
  Jetson is evaluated through hardware-in-the-loop, not real flight.
- Depth comes from a perfect simulated camera. Real depth sensors add noise, holes
  and latency, which will be only partly modeled (if at all).
- Obstacles are static boxes and cylinders in a bounded arena, with no moving
  obstacles, wind or complex geometry.
- The low-level controller is gym-pybullet-drones' built-in PID velocity control,
  not a flight stack such as PX4.

## License

MIT, see [LICENSE](LICENSE).
