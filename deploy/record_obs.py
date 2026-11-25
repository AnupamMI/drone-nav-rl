"""Record real observations for INT8 calibration and for the action-agreement check.

    python -m deploy.record_obs [--config configs/deploy.yaml]

Runs the FP32 ONNX actor deterministically on the ``record.calibration`` and
``record.agreement`` seed sets (disjoint from training, selection and held-out
seeds; checked in deploy/config.py), keeps every k-th observation and writes
``<out_dir>/obs_calibration.npz`` and ``<out_dir>/obs_agreement.npz`` with arrays
``depth`` (N, k, 64, 64) float32, ``state`` (N, 7) float32 and ``seed`` (N,).
"""
from __future__ import annotations

import argparse

import numpy as np

from deploy.config import load_deploy_config, resolve, seed_range


def subsample(n_steps: int, every_k: int) -> list[int]:
    """Indices of the observations kept from an episode of ``n_steps`` observations."""
    return list(range(0, n_steps, every_k))


def cap(arrays: dict[str, np.ndarray], max_samples: int, seed: int = 0) -> dict[str, np.ndarray]:
    """Evenly spread random subset of at most ``max_samples`` rows (same rows in every array)."""
    n = len(next(iter(arrays.values())))
    if n <= max_samples:
        return arrays
    idx = np.sort(np.random.default_rng(seed).choice(n, max_samples, replace=False))
    return {k: v[idx] for k, v in arrays.items()}


def record(env_cfg, factory, seeds, every_k: int) -> dict[str, np.ndarray]:
    from envs.nav_env import DroneNavEnv

    env = DroneNavEnv(env_cfg)
    depth, state, seed_col = [], [], []
    try:
        act = factory(env)
        for s in seeds:
            obs, _ = env.reset(seed=s)
            ep = [obs]
            while True:
                obs, _, term, trunc, _ = env.step(act(obs))
                if term or trunc:
                    break
                ep.append(obs)
            for i in subsample(len(ep), every_k):
                depth.append(ep[i]["depth"])
                state.append(ep[i]["state"])
                seed_col.append(s)
    finally:
        env.close()
    return {"depth": np.stack(depth).astype(np.float32), "state": np.stack(state).astype(np.float32),
            "seed": np.array(seed_col, dtype=np.int64)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = load_deploy_config(args.config)
    rec = cfg["record"]
    out = resolve(cfg["out_dir"])
    onnx_path = out / "actor.onnx"
    if not onnx_path.exists():
        raise SystemExit(f"{onnx_path} missing; run python -m deploy.export_onnx first")

    from envs.config import load_env_config
    from eval.onnx_policy import OnnxPolicyFactory

    env_cfg = load_env_config(resolve(rec["env_config"]))
    factory = OnnxPolicyFactory(onnx_path.read_bytes())
    for name in ("calibration", "agreement"):
        arrays = cap(record(env_cfg, factory, seed_range(rec[name]), rec["every_k_steps"]), rec["max_samples"])
        np.savez_compressed(out / f"obs_{name}.npz", **arrays)
        print(f"{name}: {len(arrays['state'])} observations from {len(set(arrays['seed']))} episodes "
              f"-> {out / f'obs_{name}.npz'}", flush=True)


if __name__ == "__main__":
    main()
