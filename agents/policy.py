"""Policy network for the Dict(depth, state) observation, built to be deployable.

Architecture (all sizes from ``configs/train_default.yaml``):

    depth (k, 64, 64) -> 3 x [Conv2d -> ReLU] -> Flatten -> Linear -> ReLU --+
                                                                              +-> concat -> features
    state (7,)        -> MLP [Linear -> ReLU] x n ----------------------------+

    features -> policy MLP (Tanh) -> action_net (Linear) -> action mean
    features -> value  MLP (Tanh) -> value_net  (Linear) -> V(s)

Deployment constraints: only Conv, ReLU, Linear (Gemm/MatMul+Add), Flatten,
Concat and Tanh, no normalisation layers and no data-dependent Python control flow
in ``forward``, so the deterministic actor exports to a static ONNX graph that
TensorRT can build. ``DeterministicActor`` is that export graph.
"""
from __future__ import annotations

import copy
import io
from pathlib import Path
from typing import Sequence

import gymnasium as gym
import torch
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

ONNX_INPUT_NAMES = ("depth", "state")
ONNX_OUTPUT_NAMES = ("action",)


class DepthStateExtractor(BaseFeaturesExtractor):
    """Small CNN on the depth stack + MLP on the state vector, concatenated."""

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        cnn_channels: Sequence[int],
        cnn_kernels: Sequence[int],
        cnn_strides: Sequence[int],
        cnn_out_dim: int,
        state_hidden: Sequence[int],
    ):
        depth_shape = observation_space["depth"].shape          # (k, H, W)
        state_dim = observation_space["state"].shape[0]
        super().__init__(observation_space, features_dim=cnn_out_dim + state_hidden[-1])

        layers: list[nn.Module] = []
        c_in = depth_shape[0]
        for c_out, k, s in zip(cnn_channels, cnn_kernels, cnn_strides, strict=True):
            layers += [nn.Conv2d(c_in, c_out, kernel_size=k, stride=s), nn.ReLU()]
            c_in = c_out
        layers.append(nn.Flatten())
        conv = nn.Sequential(*layers)
        with torch.no_grad():
            n_flat = conv(torch.zeros(1, *depth_shape)).shape[1]
        self.cnn = nn.Sequential(conv, nn.Linear(n_flat, cnn_out_dim), nn.ReLU())

        mlp: list[nn.Module] = []
        d_in = state_dim
        for h in state_hidden:
            mlp += [nn.Linear(d_in, h), nn.ReLU()]
            d_in = h
        self.state_mlp = nn.Sequential(*mlp)

    def forward_tensors(self, depth: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.cnn(depth), self.state_mlp(state)], dim=1)

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.forward_tensors(observations["depth"], observations["state"])


def make_policy_kwargs(pcfg) -> dict:
    """SB3 ``policy_kwargs`` from a ``PolicyConfig`` (see agents/config.py)."""
    return {
        "features_extractor_class": DepthStateExtractor,
        "features_extractor_kwargs": {
            "cnn_channels": list(pcfg.cnn_channels),
            "cnn_kernels": list(pcfg.cnn_kernels),
            "cnn_strides": list(pcfg.cnn_strides),
            "cnn_out_dim": pcfg.cnn_out_dim,
            "state_hidden": list(pcfg.state_hidden),
        },
        "net_arch": {"pi": list(pcfg.pi_hidden), "vf": list(pcfg.vf_hidden)},
        "activation_fn": nn.Tanh,
        "log_std_init": pcfg.log_std_init,
        "share_features_extractor": True,
    }


class DeterministicActor(nn.Module):
    """obs -> deterministic action mean; the graph that is exported to ONNX / TensorRT.

    The output is the unclipped Gaussian mean. Callers clip to [-1, 1] (the env does
    this too); SB3's ``policy.predict(deterministic=True)`` is ``clip(actor(obs))``.
    """

    def __init__(self, policy: ActorCriticPolicy):
        super().__init__()
        self.features = policy.pi_features_extractor
        self.pi_mlp = policy.mlp_extractor.policy_net
        self.action_net = policy.action_net

    def forward(self, depth: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return self.action_net(self.pi_mlp(self.features.forward_tensors(depth, state)))


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def export_actor_onnx(policy: ActorCriticPolicy, path: str | Path | io.BytesIO, opset: int = 17):
    """Export the deterministic actor to ONNX with a dynamic batch dimension.

    Works on a deep copy, so exporting during training never moves the live
    (GPU) policy to the CPU. ``path`` may be a file path or a BytesIO buffer.
    """
    import warnings

    if not isinstance(path, io.BytesIO):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
    actor = copy.deepcopy(DeterministicActor(policy)).to("cpu").eval()
    obs_space = policy.observation_space
    dummy = (
        torch.zeros(1, *obs_space["depth"].shape),
        torch.zeros(1, *obs_space["state"].shape),
    )
    with warnings.catch_warnings():
        # torch>=2.9 deprecates the TorchScript exporter in favour of dynamo, which
        # needs onnxscript; the legacy exporter is reliable for this static graph.
        warnings.simplefilter("ignore", category=DeprecationWarning)
        warnings.simplefilter("ignore", category=FutureWarning)
        torch.onnx.export(
            actor,
            dummy,
            path if isinstance(path, io.BytesIO) else str(path),
            input_names=list(ONNX_INPUT_NAMES),
            output_names=list(ONNX_OUTPUT_NAMES),
            dynamic_axes={n: {0: "batch"} for n in (*ONNX_INPUT_NAMES, *ONNX_OUTPUT_NAMES)},
            opset_version=opset,
            dynamo=False,
        )
    return path


def actor_onnx_bytes(policy: ActorCriticPolicy) -> bytes:
    """Serialised ONNX model of the deterministic actor (for shipping to workers)."""
    buf = io.BytesIO()
    export_actor_onnx(policy, buf)
    return buf.getvalue()
