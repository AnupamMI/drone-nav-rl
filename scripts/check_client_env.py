"""Check a simulator-client environment (laptop or Orin): versions, a 20-step headless sim
and one depth frame. Exits non-zero if anything is missing or wrong.

    python scripts/check_client_env.py [--save-depth depth.png]

Works on Windows, Linux and macOS. Needs only what the client needs (numpy, scipy,
pillow, pyyaml, gymnasium, transforms3d, pybullet, gym-pybullet-drones and this repo);
PyTorch is NOT needed: all inference runs on the policy server. Versions that differ
from the Orin's env are reported as warnings, not errors (PyBullet in particular may
differ by platform; see docs/laptop_setup.md).
"""
from __future__ import annotations

import argparse
import importlib
import platform
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# The Orin's dronenav env (requirements-lock.txt); the client only warns on differences.
ORIN_VERSIONS = {"numpy": "2.2.6", "scipy": "1.15.3", "pillow": "12.3.0", "pyyaml": "6.0.4", "gymnasium": "1.4.0",
                 "transforms3d": "0.4.2", "pybullet": "3.2.7", "gym-pybullet-drones": "2.2.0", "matplotlib": "3.10.9"}
MODULES = {"numpy": "numpy", "scipy": "scipy", "pillow": "PIL", "pyyaml": "yaml", "gymnasium": "gymnasium",
           "transforms3d": "transforms3d", "pybullet": "pybullet", "gym-pybullet-drones": "gym_pybullet_drones"}
OPTIONAL = {"matplotlib": "matplotlib"}  # only for scripts/render_demo.py
GPD_COMMIT = "781e4340fd1a83d643ae8f874b9ec0172d0a99d3"


def dist_version(name: str) -> str | None:
    from importlib import metadata
    for n in (name, name.replace("-", "_")):
        try:
            return metadata.version(n)
        except metadata.PackageNotFoundError:
            continue
    return None


def git_head(repo: Path) -> str | None:
    """Commit hash of a checkout without needing git installed (.git/HEAD, refs, packed-refs)."""
    git = repo / ".git"
    try:
        head = (git / "HEAD").read_text().strip()
    except OSError:
        return None
    if not head.startswith("ref: "):
        return head
    ref = head[5:]
    if (git / ref).exists():
        return (git / ref).read_text().strip()
    packed = git / "packed-refs"
    if packed.exists():
        for line in packed.read_text().splitlines():
            if line.endswith(" " + ref):
                return line.split()[0]
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--save-depth", default=None, help="also save the depth frame as a PNG")
    ap.add_argument("--env", default="configs/env_default.yaml")
    args = ap.parse_args(argv)
    errors, warnings = [], []

    print(f"python   {platform.python_version()} ({sys.executable})")
    print(f"platform {platform.system()} {platform.release()} {platform.machine()}")
    if sys.version_info[:2] != (3, 10):
        warnings.append(f"Python {platform.python_version()}; the Orin uses 3.10")

    for dist, mod in {**MODULES, **OPTIONAL}.items():
        try:
            importlib.import_module(mod)
        except Exception as e:  # noqa: BLE001 - report any import failure
            (warnings if dist in OPTIONAL else errors).append(f"cannot import {mod} ({dist}): {e}")
            print(f"  {dist:<20} MISSING{' (optional)' if dist in OPTIONAL else ''}")
            continue
        v = dist_version(dist)
        note = "" if v == ORIN_VERSIONS[dist] else f"  (Orin: {ORIN_VERSIONS[dist]})"
        if v != ORIN_VERSIONS[dist]:
            warnings.append(f"{dist} {v} differs from the Orin's {ORIN_VERSIONS[dist]}")
        print(f"  {dist:<20} {v}{note}")
    try:
        import torch  # noqa: F401
        print("  torch                installed (not needed by the client)")
    except ImportError:
        print("  torch                not installed (fine: not needed by the client)")

    gpd = sys.modules.get("gym_pybullet_drones")
    if gpd is not None:
        gpd_dir = Path(gpd.__file__).resolve().parents[1]
        sha = git_head(gpd_dir)
        print(f"  gym-pybullet-drones at {gpd_dir}, commit {sha[:12] if sha else 'unknown (not a git checkout)'}")
        if sha != GPD_COMMIT:
            warnings.append(f"gym-pybullet-drones commit {sha[:12] if sha else 'unknown'} is not the pinned "
                            f"{GPD_COMMIT[:12]}")
    if errors:
        return report(errors, warnings)

    sys.path.insert(0, str(REPO))
    try:
        from envs.config import REPO_ROOT, load_env_config
        from envs.nav_env import DroneNavEnv
        import hil.client  # noqa: F401  (the client and protocol import without torch)
        import hil.protocol  # noqa: F401
    except Exception as e:  # noqa: BLE001
        errors.append(f"cannot import this repo (envs / hil): {e}. Run from the repo root or pip install -e .")
        return report(errors, warnings)
    if Path(REPO_ROOT).resolve() != REPO:
        warnings.append(f"envs is imported from {REPO_ROOT}, not from this checkout {REPO}")

    import numpy as np

    cfg = load_env_config(REPO / args.env)
    expected = (cfg.camera.frame_stack, cfg.camera.height, cfg.camera.width)
    env = DroneNavEnv(cfg)
    try:
        obs, info = env.reset(seed=1_000_001_000)
        t0 = time.perf_counter()
        for _ in range(20):
            obs, _, term, trunc, info = env.step(np.zeros(4, dtype=np.float32))
            if term or trunc:
                errors.append(f"episode ended during the 20-step check ({info.get('termination_reason')})")
                break
        step_ms = (time.perf_counter() - t0) / 20 * 1e3
    finally:
        env.close()
    depth, state = obs["depth"], obs["state"]
    print(f"sim      20 steps headless, {step_ms:.1f} ms per step (physics + depth render)")
    print(f"depth    shape {depth.shape} dtype {depth.dtype} range [{depth.min():.3f}, {depth.max():.3f}]  "
          f"state shape {state.shape}")
    if tuple(depth.shape) != expected:
        errors.append(f"depth shape {depth.shape} != expected {expected}")
    if depth.dtype != np.float32 or not np.isfinite(depth).all() or depth.min() < 0 or depth.max() > 1:
        errors.append("depth must be finite float32 in [0, 1]")
    if depth.max() - depth.min() < 1e-3:
        errors.append("depth frame is constant: the renderer produced no image")
    if state.shape != (7,):
        errors.append(f"state shape {state.shape} != (7,)")
    if args.save_depth:
        from PIL import Image
        Image.fromarray((255 * (1 - depth[-1])).astype(np.uint8)).resize((256, 256), Image.NEAREST).save(
            args.save_depth)
        print(f"saved {args.save_depth} (bright = near)")
    return report(errors, warnings)


def report(errors: list[str], warnings: list[str]) -> int:
    for w in warnings:
        print(f"WARNING: {w}")
    for e in errors:
        print(f"ERROR: {e}")
    print("RESULT: " + ("FAILED" if errors else "OK" + (" (with warnings)" if warnings else "")))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
