# Laptop setup (Windows): simulator client for real hardware-in-the-loop

The laptop runs the **simulator client** (`hil.client`: PyBullet physics, depth
rendering, episode bookkeeping). The **policy server** (`hil.server`: TensorRT on the
GPU) runs on the Jetson AGX Orin. They talk over the home network:

```
laptop (Windows)                              Orin (Ubuntu, JetPack 6)
python -m hil.client  ── observations ──►    python -m hil.server --bind <ORIN_IP>:5555
   (PyBullet, no PyTorch) ◄──── actions ───      (TensorRT FP16, seed 1 final)
```

The laptop needs **no PyTorch, ONNX Runtime or TensorRT**: all inference runs on the
Orin. Nothing here touches Anaconda's `base` env or other envs: everything goes into
a new env called `dronenav_client`.

> **Safety.** The server has a shared token but no encryption. Use it only on your
> home network or your own phone hotspot, **never on public Wi-Fi**, and stop the
> server (Ctrl+C on the Orin) when you are done.

Commands are for the **Anaconda Prompt** (cmd). The PowerShell form is shown where it
differs. To use `conda activate` in plain PowerShell, run `conda init powershell` once,
or just use the Anaconda Prompt.

## 0. Before you start

- **Push the repo first.** The laptop clones from GitHub, so it only gets code that
  has been pushed. The client code must match the Orin's (`git log -1` on both).
- Git: check with `git --version`. If it is missing, either install Git for Windows,
  or put git into the new env only (step 1: `conda install -n dronenav_client -c
  conda-forge git -y`), or use the ZIP downloads in step 3.
- Both machines on the same network. Guest networks and some hotspots block
  device-to-device traffic ("AP / client isolation"); then nothing in step 5 will
  connect.

## 1. Create the env with PyBullet (conda-forge first)

```bat
conda create -n dronenav_client -c conda-forge --override-channels python=3.10 numpy=2.2.6 pybullet=3.25 -y
conda activate dronenav_client
python -c "import pybullet, numpy; print('pybullet OK, numpy', numpy.__version__)"
```

- **Python 3.10 and numpy 2.2.6** match the Orin's env.
- **No exact PyBullet match on Windows.** PyBullet is `3.25` on conda-forge, which
  uses bullet3's version numbering. On the Orin it is `pip` pybullet 3.2.7.
  - PyPI has **no Windows wheels** for pybullet 3.2.5–3.2.7 (checked 2026-11-26), so
    an exact match is not available on Windows.
  - conda-forge's Windows Python 3.10 builds 4 and 5 of `3.25` support numpy 2.
  - Physics floats can therefore differ slightly from the Orin. That is expected,
    and it is why cross-machine results are compared by success and collision
    rates, not episode by episode (README).
- **If `conda create` fails** (e.g. `PackagesNotFoundError` or an unsolvable
  conflict), nothing has been created. Use the pip fallback below.

### Fallback: pip (only if conda-forge failed)

```bat
conda create -n dronenav_client python=3.10 -y
conda activate dronenav_client
python -m pip install numpy==2.2.6
python -m pip install pybullet==3.2.7
```

pip has no Windows wheel for this version, so it **compiles PyBullet from source**.
You will see `Building wheel for pybullet (setup.py) ...` for a long time.

**The last-resort case: Microsoft C++ Build Tools.** You need them only if that
build fails with:

```
error: Microsoft Visual C++ 14.0 or greater is required. Get it with "Microsoft C++ Build Tools"
```

1. Install "Build Tools for Visual Studio" from
   <https://visualstudio.microsoft.com/visual-cpp-build-tools/>, with the workload
   **"Desktop development with C++"** (MSVC v143 and a Windows 10/11 SDK).
2. Close and reopen the Anaconda Prompt.
3. Run `conda activate dronenav_client` and `python -m pip install pybullet==3.2.7`
   again. The build can take a long time.

To start over at any point: `conda env remove -n dronenav_client`.

## 2. The other dependencies (same versions as the Orin)

```bat
python -m pip install numpy==2.2.6 scipy==1.15.3 pillow==12.3.0 pyyaml==6.0.4 gymnasium==1.4.0 transforms3d==0.4.2 matplotlib==3.10.9
```

- `numpy==2.2.6` is repeated so pip keeps the version already installed.
- scipy, pillow and transforms3d are needed because gym-pybullet-drones imports them.
- matplotlib is needed only for `scripts/render_demo.py`. The client does not use
  it.
- All of these have Windows Python 3.10 wheels, so nothing is compiled here.

## 3. gym-pybullet-drones (pinned commit) and this repo

Anaconda Prompt (cmd):

```bat
mkdir %USERPROFILE%\src
cd /d %USERPROFILE%\src
git clone https://github.com/utiasDSL/gym-pybullet-drones.git
cd gym-pybullet-drones
git checkout 781e4340fd1a83d643ae8f874b9ec0172d0a99d3
python -m pip install --no-deps --ignore-requires-python -e .
cd /d %USERPROFILE%\src
git clone https://github.com/AnupamMI/drone-nav-rl.git
cd drone-nav-rl
python -m pip install --no-deps -e .
```

PowerShell: replace the first two lines with
`New-Item -ItemType Directory -Force "$HOME\src"; cd "$HOME\src"`, and use
`cd "$HOME\src"` instead of `cd /d %USERPROFILE%\src`.

- **`--no-deps --ignore-requires-python` is the same install as on the Orin.**
  gym-pybullet-drones' metadata asks for Python ≥ 3.12, torch, stable-baselines3 and
  more, but the code runs on 3.10, and the client needs none of those.
  - The editable install downloads `poetry-core` (its build backend) from PyPI, so
    it needs internet.
  - `pip check` will then complain about gym-pybullet-drones; that is expected.
- **`pip install -e .`** makes `envs`, `hil`, ... importable from anywhere. The
  alternative is to run everything from the repo root, since `python -m ...` puts the
  current folder on the path. A third option is to set `PYTHONPATH`:
  `set PYTHONPATH=%USERPROFILE%\src\drone-nav-rl` (PowerShell:
  `$env:PYTHONPATH = "$HOME\src\drone-nav-rl"`).
- **Without git**, download and unzip, then run the same `pip install` lines inside
  each folder:
  - <https://github.com/utiasDSL/gym-pybullet-drones/archive/781e4340fd1a83d643ae8f874b9ec0172d0a99d3.zip>
  - <https://github.com/AnupamMI/drone-nav-rl/archive/refs/heads/main.zip>

  The env check then cannot read the commit and only warns.

## 4. Check the env

From the repo root (`cd /d %USERPROFILE%\src\drone-nav-rl`):

```bat
python scripts\check_client_env.py --save-depth results\hil\laptop_depth.png
```

or `scripts\run_client.bat check`. It prints versions, runs a 20-step headless sim,
renders one depth frame (saved as a PNG, bright = near), and ends with
`RESULT: OK`. A non-zero exit and `RESULT: FAILED` mean something is missing or
the depth shape is wrong. Expected warnings: `pybullet 3.25 differs from the
Orin's 3.2.7`, and a commit warning if you used ZIPs.

## 5. Run (Orin first, then laptop)

### On the Orin

```bash
cd ~/drone-nav-rl && conda activate dronenav
hostname -I                                     # the Orin's LAN IP(s), e.g. 192.168.1.x; ignore 172.17.x (docker)
python -c "import secrets; print(secrets.token_urlsafe(16))"   # make a token; type it on the laptop, don't commit it
export DRONENAV_HIL_TOKEN=<token>
# step 1: network-only echo server (no inference); Ctrl+C after the laptop's echo test
python -m hil.net_echo server --bind <ORIN_IP>:5555
# steps 2-4: the policy server (TensorRT FP16, seed 1 final); serves the runs one after another
python -m hil.server --bind <ORIN_IP>:5555
```

Both servers refuse to listen on a LAN address without a token. Stop them with
Ctrl+C when you are done.

**Orin firewall.** Check with `sudo ufw status`:
- `command not found` or `inactive`: nothing to do.
- `active`: the port has to be allowed with `sudo ufw allow from <LAPTOP_IP> to any
  port 5555 proto tcp`. Decide and do that yourself.

**Windows Firewall:** nothing to change. The laptop only makes *outgoing*
connections. If Windows ever asks to allow `python.exe`, that is about listening for
incoming connections, which the client does not need.

### On the laptop

Anaconda Prompt, from the repo root, `dronenav_client` active. Set the token first:
`set DRONENAV_HIL_TOKEN=<token>` (PowerShell: `$env:DRONENAV_HIL_TOKEN = "<token>"`).

```bat
rem 1. network-only round trip (Wi-Fi cost without inference), ~1 min
python -m hil.net_echo client --server <ORIN_IP>:5555 --out results\hil\laptop_echo.json

rem (on the Orin: Ctrl+C the echo server, start: python -m hil.server --bind <ORIN_IP>:5555)

rem 2. lockstep, 20 held-out seeds (~1 min)
python -m hil.client --server <ORIN_IP>:5555 --mode lockstep --seeds 1000001000:20 --out results\hil\laptop_lockstep_20 --reference results\deploy\curriculum_s1\task_episodes.csv --reference-policy trt_fp16

rem 3. lockstep, 100 held-out seeds (~3-5 min, depends on the laptop's sim speed)
python -m hil.client --server <ORIN_IP>:5555 --mode lockstep --seeds 1000001000:100 --out results\hil\laptop_lockstep_100 --reference results\deploy\curriculum_s1\task_episodes.csv --reference-policy trt_fp16

rem 4. realtime 20 Hz wall clock, 40 ms deadline, 100 held-out seeds (~12 min)
python -m hil.client --server <ORIN_IP>:5555 --mode realtime --deadline-ms 40 --seeds 1000001000:100 --out results\hil\laptop_realtime_100 --reference results\deploy\curriculum_s1\task_episodes.csv --reference-policy trt_fp16
```

Or the same with the helper:

```bat
scripts\run_client.bat echo <ORIN_IP>:5555
scripts\run_client.bat lockstep20 <ORIN_IP>:5555
```

and likewise `lockstep100` and `realtime100`.

Each client run prints:
- success and collision with 95% intervals;
- round-trip latency (mean / p50 / p95 / p99);
- deadline misses;
- the Orin-local reference run's rates on the **same seeds**.

Its output folder holds `summary.json`, `episodes.csv` and `steps.csv.gz` (per-step
`rtt_ms`, server `infer_ms`, `network_ms`, `sim_ms`, and in realtime mode
`start_late_ms`).

**Before realtime runs:** plug the laptop in and choose the "Best performance" power
mode. Wi-Fi power saving and CPU throttling add latency.

### Copy the results back to the Orin

Windows 10/11 has an `scp` client built in, and the Orin runs an SSH server:

```bat
scp -r results\hil\laptop_echo.json results\hil\laptop_lockstep_20 results\hil\laptop_lockstep_100 results\hil\laptop_realtime_100 <ORIN_USER>@<ORIN_IP>:~/drone-nav-rl/results/hil/
```

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `cannot connect ... timed out` | Wrong IP, different network, AP/client isolation (guest Wi-Fi, some hotspots), or the Orin's firewall. Try `ping <ORIN_IP>`. |
| `cannot connect ... refused` | No server running on that IP and port, or the server is bound to 127.0.0.1 (the default). |
| `refused the connection: ... wrong token` / `requires a token` | `DRONENAV_HIL_TOKEN` is unset or different on the laptop. |
| `server ... obs_spec disagrees` | The laptop's and the Orin's code differ: `git pull` on both. |
| `conda activate` does nothing in PowerShell | Run `conda init powershell` once and reopen, or use the Anaconda Prompt. |
| `ImportError: DLL load failed` importing pybullet | Mixed numpy builds; recreate the env (`conda env remove -n dronenav_client`) and follow step 1 exactly. |
| First import of pybullet takes long | Antivirus scanning the new DLLs; it is faster from the second run. |
| Many deadline misses in realtime mode | Wi-Fi latency spikes or a slow laptop. Check `laptop_echo.json` (20 Hz rows) and `start_late_ms` / `sim_ms` in the run's `summary.json`. |
