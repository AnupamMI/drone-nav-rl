"""Export the deterministic actor of an SB3 checkpoint to ONNX and check it.

    python -m deploy.export_onnx [--config configs/deploy.yaml] [--model runs/<run>/final_model.zip]

Writes ``<out_dir>/actor.onnx`` and ``<out_dir>/actor_onnx.json`` (shapes, opset,
max |onnxruntime - PyTorch| on random observations). The graph is the same one
eval workers already run (agents/policy.py:export_actor_onnx).
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from agents.policy import ONNX_INPUT_NAMES, export_actor_onnx
from deploy.config import load_deploy_config, resolve


def load_policy(model_path):
    from stable_baselines3 import PPO

    return PPO.load(resolve(model_path), device="cpu").policy


def random_obs(policy, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    d = policy.observation_space["depth"].shape
    s = policy.observation_space["state"].shape
    return (rng.random((n, *d), dtype=np.float32),
            rng.normal(0, 0.5, (n, *s)).astype(np.float32))


def torch_actions(policy, depth: np.ndarray, state: np.ndarray) -> np.ndarray:
    """Reference: PyTorch FP32 deterministic actor on CPU, clipped like the env does."""
    import torch

    from agents.policy import DeterministicActor

    actor = DeterministicActor(policy).to("cpu").eval()
    with torch.no_grad():
        out = actor(torch.from_numpy(depth), torch.from_numpy(state)).numpy()
    return np.clip(out, -1.0, 1.0)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default=None, help="override config model")
    args = ap.parse_args(argv)
    cfg = load_deploy_config(args.config)
    model = args.model or cfg["model"]
    out = resolve(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)

    policy = load_policy(model)
    onnx_path = out / "actor.onnx"
    export_actor_onnx(policy, onnx_path)

    import onnxruntime as ort

    ort.set_default_logger_severity(3)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    depth, state = random_obs(policy, 64)
    ort_out = np.clip(sess.run(None, dict(zip(ONNX_INPUT_NAMES, (depth, state))))[0], -1, 1)
    err = float(np.abs(ort_out - torch_actions(policy, depth, state)).max())
    info = {"model": str(model), "onnx": str(onnx_path), "inputs": {
        n: list(policy.observation_space[k].shape) for n, k in zip(ONNX_INPUT_NAMES, ("depth", "state"))},
        "max_abs_err_ort_vs_torch_random_obs": err}
    (out / "actor_onnx.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
    if err > 1e-4:
        raise SystemExit(f"ONNX export mismatch: {err:.2e} > 1e-4")


if __name__ == "__main__":
    main()
