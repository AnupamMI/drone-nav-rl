#!/usr/bin/env python3
"""Sanity-check the drone-nav-rl environment on a Jetson (or any Linux box).

Prints package versions, CUDA / TensorRT status and the Jetson power mode, then
runs a short headless gym-pybullet-drones simulation.

Usage:
    conda activate dronenav
    python scripts/check_env.py [--sim-steps 20]

Exit code is 0 if every required check passes and 1 otherwise. TensorRT and
nvpmodel are optional (reported, not required) so the script also works off-Jetson.
"""
from __future__ import annotations

import argparse
import importlib
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

REQUIRED = [
    "torch", "torchvision", "stable_baselines3", "gymnasium", "pybullet", "numpy",
    "scipy", "matplotlib", "tensorboard", "onnx", "onnxruntime", "yaml",
    "gym_pybullet_drones",
]

failures: list[str] = []


def section(title: str) -> None:
    print(f"\n== {title} " + "=" * max(0, 60 - len(title)))


def fail(msg: str) -> None:
    failures.append(msg)
    print(f"  FAIL: {msg}")


def pkg_version(name: str) -> str:
    """Version from the module, falling back to installed distribution metadata."""
    from importlib import metadata

    mod = importlib.import_module(name)
    ver = getattr(mod, "__version__", None)
    if ver:
        return str(ver)
    dist = {"yaml": "pyyaml", "gym_pybullet_drones": "gym-pybullet-drones"}.get(name, name)
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return "unknown"


def check_system() -> None:
    section("System")
    print(f"  python       {sys.version.split()[0]}  ({sys.executable})")
    print(f"  platform     {platform.platform()}")
    print(f"  PYTHONNOUSERSITE={os.environ.get('PYTHONNOUSERSITE', '<unset>')}")
    import site
    if site.ENABLE_USER_SITE:
        fail("user site-packages is enabled; ~/.local packages may shadow the env "
             "(run: conda env config vars set PYTHONNOUSERSITE=1 -n dronenav)")
    release = Path("/etc/nv_tegra_release")
    if release.exists():
        print(f"  L4T          {release.read_text().splitlines()[0].lstrip('# ')}")


def check_packages() -> None:
    section("Packages")
    user_site = (Path.home() / ".local").resolve()
    for name in REQUIRED:
        try:
            ver = pkg_version(name)
            path = Path(importlib.import_module(name).__file__).resolve()
            if user_site in path.parents:
                fail(f"{name} is loaded from user site-packages: {path}")
            print(f"  {name:20s} {ver}")
        except Exception as exc:  # noqa: BLE001 - report any import problem
            fail(f"import {name}: {exc}")


def check_cuda() -> None:
    section("CUDA / PyTorch")
    try:
        import torch
    except ImportError:
        fail("torch not importable")
        return
    ok = torch.cuda.is_available()
    print(f"  torch.cuda.is_available()  {ok}")
    if not ok:
        fail("torch.cuda.is_available() is False")
        return
    print(f"  device       {torch.cuda.get_device_name(0)}")
    print(f"  CUDA         {torch.version.cuda}   cuDNN {torch.backends.cudnn.version()}")
    x = torch.randn(1024, 1024, device="cuda")
    torch.cuda.synchronize()
    print(f"  GPU matmul   ok (sum={float((x @ x).sum()):.1f})")


def check_tensorrt() -> None:
    section("TensorRT / ONNX Runtime (optional)")
    try:
        import tensorrt as trt

        builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
        print(f"  tensorrt     {trt.__version__}  (fast fp16={builder.platform_has_fast_fp16}, "
              f"fast int8={builder.platform_has_fast_int8})")
    except Exception as exc:  # noqa: BLE001
        print(f"  tensorrt     not available ({exc})")
    try:
        import onnxruntime as ort

        print(f"  onnxruntime providers  {ort.get_available_providers()}")
    except Exception as exc:  # noqa: BLE001
        print(f"  onnxruntime  not available ({exc})")


def check_power_mode() -> None:
    section("Jetson power mode (optional)")
    exe = shutil.which("nvpmodel")
    if exe is None:
        print("  nvpmodel not found (not a Jetson?)")
        return
    try:
        out = subprocess.run([exe, "-q"], capture_output=True, text=True, timeout=10)
        lines = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
        print(f"  {' | mode id '.join(lines) if lines else out.stderr.strip()}")
    except Exception as exc:  # noqa: BLE001
        print(f"  nvpmodel -q failed: {exc}")


def check_sim(steps: int) -> None:
    section(f"Headless sim ({steps} steps)")
    try:
        import numpy as np
        from gym_pybullet_drones.envs.VelocityAviary import VelocityAviary

        env = VelocityAviary(num_drones=1, gui=False)
        obs, _ = env.reset(seed=0)
        z0 = float(obs[0][2])
        for _ in range(steps):
            # VelocityAviary action: [vx, vy, vz direction, speed fraction]
            obs, *_ = env.step(np.array([[0.0, 0.0, 1.0, 0.5]]))
        z1 = float(obs[0][2])
        env.close()
        print(f"  VelocityAviary ok, ctrl freq {env.CTRL_FREQ} Hz, z: {z0:.3f} -> {z1:.3f} m")
        if not z1 > z0:
            fail("drone did not climb under an upward velocity command")
    except Exception as exc:  # noqa: BLE001
        fail(f"simulation: {exc!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sim-steps", type=int, default=20)
    args = parser.parse_args()

    check_system()
    check_packages()
    check_cuda()
    check_tensorrt()
    check_power_mode()
    check_sim(args.sim_steps)

    section("Summary")
    if failures:
        print(f"  {len(failures)} check(s) FAILED:")
        for f in failures:
            print(f"   - {f}")
        return 1
    print("  all required checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
