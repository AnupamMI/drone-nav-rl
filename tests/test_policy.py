"""Policy network: shapes, size, and deployability (ONNX parity + TensorRT-friendly ops)."""
import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from stable_baselines3.common.policies import MultiInputActorCriticPolicy

from agents.callbacks import SB3PolicyFactory
from agents.config import load_train_config
from agents.policy import DeterministicActor, DepthStateExtractor, count_parameters, export_actor_onnx, make_policy_kwargs
from envs.config import load_env_config
from envs.nav_env import DroneNavEnv

# Ops TensorRT handles natively; anything else in the graph fails the test.
ALLOWED_OPS = {"Conv", "Relu", "Flatten", "Reshape", "Gemm", "MatMul", "Add", "Concat", "Tanh"}


def _spaces(frame_stack=1):
    env = DroneNavEnv(load_env_config(overrides={"camera": {"frame_stack": frame_stack}}))
    spaces = env.observation_space, env.action_space
    env.close()
    return spaces


def _policy(frame_stack=1, seed=0):
    torch.manual_seed(seed)
    obs_space, act_space = _spaces(frame_stack)
    kwargs = make_policy_kwargs(load_train_config().policy)
    return MultiInputActorCriticPolicy(obs_space, act_space, lambda _: 3e-4, **kwargs).eval()


def _random_obs(space, batch, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "depth": rng.uniform(0, 1, (batch, *space["depth"].shape)).astype(np.float32),
        "state": rng.normal(0, 0.5, (batch, *space["state"].shape)).astype(np.float32),
    }


@pytest.mark.parametrize("k", [1, 3])
def test_extractor_shapes(k):
    obs_space, _ = _spaces(k)
    pcfg = load_train_config().policy
    ext = DepthStateExtractor(obs_space, pcfg.cnn_channels, pcfg.cnn_kernels, pcfg.cnn_strides,
                              pcfg.cnn_out_dim, pcfg.state_hidden)
    obs = {key: torch.as_tensor(v) for key, v in _random_obs(obs_space, 5).items()}
    out = ext(obs)
    assert out.shape == (5, pcfg.cnn_out_dim + pcfg.state_hidden[-1]) == (5, ext.features_dim)
    assert not any(isinstance(m, (torch.nn.BatchNorm2d, torch.nn.BatchNorm1d)) for m in ext.modules())


def test_policy_is_small():
    n = count_parameters(_policy())
    assert n < 1_000_000, n


def test_actor_matches_sb3_predict():
    policy = _policy()
    obs = _random_obs(policy.observation_space, 4)
    sb3_action, _ = policy.predict(obs, deterministic=True)
    with torch.no_grad():
        mean = DeterministicActor(policy)(torch.as_tensor(obs["depth"]), torch.as_tensor(obs["state"])).numpy()
    np.testing.assert_allclose(np.clip(mean, -1, 1), sb3_action, atol=1e-6)


@pytest.mark.parametrize("k", [1, 3])
def test_onnx_export_matches_pytorch(tmp_path, k):
    policy = _policy(frame_stack=k, seed=1)
    path = export_actor_onnx(policy, tmp_path / "actor.onnx")
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    initializers = {i.name for i in model.graph.initializer}
    compute_nodes = []
    for n in model.graph.node:
        if n.op_type == "Identity":
            # the exporter de-duplicates identical constant tensors (e.g. the all-zero
            # biases of a freshly initialised net) and aliases them with Identity;
            # allowed only on weights, never on activations
            assert n.input[0] in initializers, f"Identity on a computed tensor: {n.input}"
        else:
            compute_nodes.append(n)
    ops = {n.op_type for n in compute_nodes}
    assert ops <= ALLOWED_OPS, f"non-whitelisted ops: {ops - ALLOWED_OPS}"
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    actor = DeterministicActor(policy).eval()
    for batch in (1, 7):  # dynamic batch axis
        obs = _random_obs(policy.observation_space, batch, seed=batch)
        (onnx_out,) = sess.run(None, obs)
        with torch.no_grad():
            torch_out = actor(torch.as_tensor(obs["depth"]), torch.as_tensor(obs["state"])).numpy()
        assert onnx_out.shape == (batch, 4)
        np.testing.assert_allclose(onnx_out, torch_out, atol=1e-4, rtol=0)


def test_policy_factory_reproduces_policy():
    """Eval workers rebuild the policy from a pickled factory; actions must match."""
    import pickle

    policy = _policy(seed=2)
    factory = pickle.loads(pickle.dumps(SB3PolicyFactory(policy)))
    env = DroneNavEnv(load_env_config())
    try:
        act = factory(env)
        obs = _random_obs(policy.observation_space, 1)
        single = {k: v[0] for k, v in obs.items()}
        np.testing.assert_allclose(act(single), policy.predict(single, deterministic=True)[0], atol=1e-6)
    finally:
        env.close()


def test_onnx_policy_factory_matches_sb3_predict():
    """Eval workers use the ONNX actor; its actions must match SB3's deterministic predict."""
    import pickle

    from eval.onnx_policy import OnnxPolicyFactory

    policy = _policy(seed=3)
    factory = pickle.loads(pickle.dumps(OnnxPolicyFactory.from_sb3_policy(policy)))
    env = DroneNavEnv(load_env_config())
    try:
        act = factory(env)
        for b in range(5):
            obs = {k: v[0] for k, v in _random_obs(policy.observation_space, 1, seed=10 + b).items()}
            np.testing.assert_allclose(act(obs), policy.predict(obs, deterministic=True)[0], atol=1e-4)
    finally:
        env.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_export_does_not_move_live_policy():
    """Exporting mid-training must not move the (GPU) training policy to the CPU."""
    from agents.policy import actor_onnx_bytes

    policy = _policy().to("cuda")
    actor_onnx_bytes(policy)
    assert all(p.device.type == "cuda" for p in policy.parameters())
