"""Run the exported deterministic actor with onnxruntime (CPU) as a policy factory.

On the Orin, PyTorch's CPU convolutions are slow (this Jetson wheel has no oneDNN
backend): ~13 ms per actor call vs ~0.25 ms with onnxruntime on one thread, with
outputs identical to ~1e-8. CPU eval workers therefore run the ONNX graph, which
is also exactly the graph that gets deployed.
"""
from __future__ import annotations

import numpy as np

from agents.policy import ONNX_INPUT_NAMES, actor_onnx_bytes


class OnnxPolicyFactory:
    """Picklable factory: ``factory(env) -> act(obs) -> clip(actor(obs), -1, 1)``."""

    def __init__(self, onnx_model: bytes, num_threads: int = 1):
        self.onnx_model = onnx_model
        self.num_threads = num_threads

    @classmethod
    def from_sb3_policy(cls, policy, num_threads: int = 1) -> "OnnxPolicyFactory":
        return cls(actor_onnx_bytes(policy), num_threads)

    def __call__(self, env):
        import onnxruntime as ort

        ort.set_default_logger_severity(3)  # hide the harmless Jetson GPU-discovery warning
        so = ort.SessionOptions()
        so.intra_op_num_threads = self.num_threads
        so.inter_op_num_threads = 1
        so.log_severity_level = 3  # hide the harmless Jetson GPU-discovery warning
        sess = ort.InferenceSession(self.onnx_model, so, providers=["CPUExecutionProvider"])
        depth_name, state_name = ONNX_INPUT_NAMES

        def act(obs):
            out = sess.run(None, {depth_name: obs["depth"][None], state_name: obs["state"][None]})[0][0]
            return np.clip(out, -1.0, 1.0)
        return act
