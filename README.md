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

*Placeholders until the corresponding experiments have been run.*

| Method | Success rate | Collision rate | Timeout rate | Mean path length | Mean time to goal |
|---|---|---|---|---|---|
| PPO (depth CNN) | TBD | TBD | TBD | TBD | TBD |
| Potential field / DWA | TBD | TBD | TBD | TBD | TBD |

Training curves, per-difficulty breakdowns and demo GIFs will go in `results/` and
`demo/`.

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

## Usage

*Commands will be filled in as each stage is implemented.*

```bash
pytest                                                         # unit tests (~20 s)
python scripts/smoke_env.py --episodes 8                       # random-action episodes, frames + plot -> results/smoke/
python scripts/bench_vecenv.py                                 # env throughput vs number of workers
python -m agents.train_ppo --config configs/train_ppo.yaml     # PPO training (step 3)
tensorboard --logdir runs/
python -m eval.evaluate --config configs/eval.yaml             # PPO vs classical baseline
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

Training throughput (PPO steps/s on the Orin): TBD.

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
