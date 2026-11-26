"""Client/server loop (hil/): protocol unit tests and end-to-end loopback tests (hil/SPEC.md).

The ONNX Runtime end-to-end tests run on the CPU with a small random policy. The
TensorRT ones use the real seed-1 engines in deploy/artifacts/curriculum_s1 and run
only with DRONENAV_TRT_TESTS=1 (and when those git-ignored engines exist).
"""
import json
import os
import socket
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from envs.config import REPO_ROOT
from hil import protocol as P

ARTIFACTS = REPO_ROOT / "deploy" / "artifacts" / "curriculum_s1"
RUN_TRT = os.environ.get("DRONENAV_TRT_TESTS") == "1"


# ----------------------------------------------------------------- protocol
def test_header_round_trip():
    h = P.Header(P.OBS, seq=2**32 - 1, episode=1_000_001_234, payload_len=16412, t_send_ns=123456789012345)
    raw = P.pack_header(h)
    assert len(raw) == 32 and raw[:4] == (0x444E4831).to_bytes(4, "little")
    assert P.unpack_header(raw) == h


def test_bad_magic_and_oversized_length_are_rejected():
    raw = bytearray(P.pack_header(P.Header(P.OBS, 1, 0, 10, 0)))
    raw[0] ^= 0xFF
    with pytest.raises(P.ProtocolError, match="bad magic"):
        P.unpack_header(bytes(raw))
    with pytest.raises(P.ProtocolError, match="exceeds"):
        P.unpack_header(P.pack_header(P.Header(P.OBS, 1, 0, P.MAX_PAYLOAD + 1, 0)))
    with pytest.raises(P.ProtocolError, match="unknown message type"):
        P.unpack_header(P.pack_header(P.Header(99, 1, 0, 0, 0)))


def test_seq_mismatch_and_remote_error_raise():
    h = P.Header(P.ACT, seq=7, episode=0, payload_len=0, t_send_ns=0)
    P.expect(h, b"", P.ACT, seq=7)
    with pytest.raises(P.ProtocolError, match="seq 7 does not match the request seq 8"):
        P.expect(h, b"", P.ACT, seq=8)
    with pytest.raises(P.ProtocolError, match="expected HELLO_ACK"):
        P.expect(h, b"", P.HELLO_ACK)
    with pytest.raises(P.RemoteError):
        P.expect(P.Header(P.ERROR, 0, 0, 2, 0), b"{}", P.ACT)


def test_partial_reads_reassemble():
    a, b = socket.socketpair()
    depth, state = np.random.default_rng(0).random((1, 64, 64), dtype=np.float32), np.arange(7, dtype=np.float32)
    msg = P.pack_header(P.Header(P.OBS, 5, 9, P.obs_nbytes((1, 64, 64), 7, "float32"), 1)) \
        + P.encode_obs(depth, state, "float32")

    def dribble():  # header split mid-field, payload in uneven chunks
        for i, j in zip([0, 3, 17, 32, 33, 1000, 9000], [3, 17, 32, 33, 1000, 9000, len(msg)]):
            a.sendall(msg[i:j])
            time.sleep(0.01)
    t = threading.Thread(target=dribble)
    t.start()
    try:
        h, payload = P.recv_message(b)
    finally:
        t.join()
        a.close()
        b.close()
    assert (h.type, h.seq, h.episode) == (P.OBS, 5, 9)
    d, s = P.decode_obs(payload, (1, 64, 64), 7, "float32")
    assert np.array_equal(d, depth) and np.array_equal(s, state)


def test_payload_codecs():
    rng = np.random.default_rng(1)
    depth, state = rng.random((1, 64, 64), dtype=np.float32), rng.normal(size=7).astype(np.float32)
    assert len(P.encode_obs(depth, state, "float16")) == 8192 + 28  # 8 KiB depth, as in the spec
    d16, s16 = P.decode_obs(P.encode_obs(depth, state, "float16"), (1, 64, 64), 7, "float16")
    assert np.abs(d16 - depth).max() <= 2**-11 and np.array_equal(s16, state) and d16.dtype == np.float32
    with pytest.raises(P.ProtocolError, match="expected"):
        P.decode_obs(b"\0" * 100, (1, 64, 64), 7, "float32")
    a = np.array([0.5, -1.0, 0.123456789, 1.0], np.float32)
    got, *ts = P.decode_act(P.encode_act(a, 1, 2, 3))
    assert np.array_equal(got, a) and ts == [1, 2, 3]
    assert P.parse_address("10.0.0.7:6000") == ("10.0.0.7", 6000)
    assert P.parse_address("orin.local") == ("orin.local", 5555)
    assert P.parse_address("[::1]:7000") == ("::1", 7000)


# ----------------------------------------------------------------- end to end
def server_env():
    env = {**os.environ, "PYTHONNOUSERSITE": "1"}
    env.pop("DRONENAV_HIL_TOKEN", None)  # tests pass tokens explicitly
    return env


def start_server(*args):
    proc = subprocess.Popen([sys.executable, "-u", "-m", "hil.server", "--bind", "127.0.0.1:0", *args],
                            cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            start_new_session=True, env=server_env())
    t0 = time.time()
    for line in proc.stdout:
        if line.startswith("listening on"):
            threading.Thread(target=lambda: [None for _ in proc.stdout], daemon=True).start()  # keep pipe drained
            return proc, line.split()[2]
        if time.time() - t0 > 120:
            break
    proc.kill()
    raise RuntimeError("server did not start")


def stop_server(proc):
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


@pytest.fixture(scope="module")
def tiny_artifacts(tmp_path_factory):
    from agents.config import load_train_config
    from agents.policy import export_actor_onnx, make_policy_kwargs
    from envs.nav_env import DroneNavEnv
    from stable_baselines3 import PPO

    d = tmp_path_factory.mktemp("artifacts")
    env = DroneNavEnv()
    try:
        policy = PPO("MultiInputPolicy", env, device="cpu", seed=3,
                     policy_kwargs=make_policy_kwargs(load_train_config().policy)).policy
        export_actor_onnx(policy, d / "actor.onnx")
        (d / "actor_onnx.json").write_text(json.dumps({"model": "tiny-random", "inputs": {
            "depth": list(env.observation_space["depth"].shape), "state": list(env.observation_space["state"].shape)}}))
    finally:
        env.close()
    return d


@pytest.fixture(scope="module")
def ort_server(tiny_artifacts):
    proc, addr = start_server("--artifacts", str(tiny_artifacts), "--backend", "ort_cpu")
    yield addr
    stop_server(proc)


def remote_episodes(addr, seeds, wire="float32", env_cfg=None):
    from envs.nav_env import DroneNavEnv
    from hil.client import PolicyClient, obs_spec_for, run_episode

    env = DroneNavEnv(env_cfg)
    client = PolicyClient(addr, obs_spec_for(env, wire))
    try:
        out = []
        for s in seeds:
            rec = {}
            res = run_episode(env, client, s, record=rec)
            out.append((res, rec))
        return out, client.server_info
    finally:
        client.close()
        env.close()


def test_server_refuses_mismatched_obs_spec(ort_server):
    from hil.client import PolicyClient

    with pytest.raises(P.RemoteError, match="obs_spec"):
        PolicyClient(ort_server, {"depth_shape": [2, 64, 64], "state_dim": 7, "dtype": "float32"})
    with pytest.raises(P.RemoteError, match="dtype"):
        PolicyClient(ort_server, {"depth_shape": [1, 64, 64], "state_dim": 7, "dtype": "int8"})


def test_ort_loop_matches_local_run(ort_server, tiny_artifacts):
    """Socket actions == the same ONNX graph run locally on the same observations, and
    every episode's (reason, steps) == eval.rollout with the local ONNX policy."""
    from envs.nav_env import DroneNavEnv
    from eval.onnx_policy import OnnxPolicyFactory
    from eval.rollout import evaluate

    seeds = [1_000_001_000, 1_000_001_001, 1_000_001_002]
    remote, info = remote_episodes(ort_server, seeds)
    assert info["backend"] == "ort_cpu" and info["model"] == "tiny-random"
    factory = OnnxPolicyFactory((tiny_artifacts / "actor.onnx").read_bytes())
    env = DroneNavEnv()
    try:
        act = factory(env)
        for _, rec in remote:
            local = np.stack([act({"depth": d, "state": s}) for d, s in zip(rec["depth"], rec["state"])])
            assert np.array_equal(local, rec["action"])
    finally:
        env.close()
    local_eps = evaluate(env.cfg, factory, seeds)
    assert [(r.reason, r.steps) for r, _ in remote] == [(r.reason, r.steps) for r in local_eps]


# ----------------------------------------------------------------- safety: token, timeout, bind
def test_is_loopback_and_check_token():
    from hil.server import check_token, is_loopback

    assert is_loopback("127.0.0.1") and is_loopback("::1") and is_loopback("localhost")
    assert not is_loopback("0.0.0.0") and not is_loopback("192.168.1.50") and not is_loopback("10.0.0.2")
    assert check_token({}, None) is None and check_token({"token": "x"}, None) is None
    assert check_token({"token": "s3cret"}, "s3cret") is None
    assert "wrong token" in check_token({"token": "s3cret!"}, "s3cret")
    assert "requires a token" in check_token({}, "s3cret")
    assert "requires a token" in check_token({"token": ""}, "s3cret")


@pytest.fixture(scope="module")
def token_server(tiny_artifacts):
    proc, addr = start_server("--artifacts", str(tiny_artifacts), "--backend", "ort_cpu", "--token", "s3cret",
                              "--handshake-timeout", "1")
    yield addr
    stop_server(proc)


def test_token_is_required_and_checked(token_server):
    from hil.client import PolicyClient

    spec = {"depth_shape": [1, 64, 64], "state_dim": 7, "dtype": "float32"}
    with pytest.raises(P.RemoteError, match="requires a token"):
        PolicyClient(token_server, spec)
    with pytest.raises(P.RemoteError, match="wrong token"):
        PolicyClient(token_server, spec, token="guess")
    c = PolicyClient(token_server, spec, token="s3cret")  # still serving after the refusals
    a, tm = c.request(np.zeros((1, 64, 64), np.float32), np.zeros(7, np.float32), episode=1)
    assert a.shape == (4,) and tm["rtt_ms"] > 0
    c.close()


def test_token_via_environment_and_client_cli_refusal(token_server, tmp_path):
    env = {**server_env(), "DRONENAV_HIL_TOKEN": "nope"}
    r = subprocess.run([sys.executable, "-m", "hil.client", "--server", token_server, "--seeds", "1000001000:1",
                        "--out", str(tmp_path / "run")], cwd=REPO_ROOT, env=env, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode != 0 and "refused the connection" in r.stderr and "wrong token" in r.stderr
    env["DRONENAV_HIL_TOKEN"] = "s3cret"
    r = subprocess.run([sys.executable, "-m", "hil.client", "--server", token_server, "--seeds", "1000001000:1",
                        "--out", str(tmp_path / "run")], cwd=REPO_ROOT, env=env, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr
    assert json.loads((tmp_path / "run" / "summary.json").read_text())["n_episodes"] == 1


def test_idle_connection_is_dropped_after_handshake_timeout(token_server):
    from hil.client import PolicyClient

    host, port = P.parse_address(token_server)
    idle = socket.create_connection((host, port))
    idle.settimeout(5)
    t0 = time.time()
    assert idle.recv(1) == b""  # server closed it after --handshake-timeout 1
    assert time.time() - t0 < 4
    idle.close()
    c = PolicyClient(token_server, {"depth_shape": [1, 64, 64], "state_dim": 7, "dtype": "float32"}, token="s3cret")
    c.close()


def test_server_refuses_lan_bind_without_token(tiny_artifacts):
    r = subprocess.run([sys.executable, "-m", "hil.server", "--artifacts", str(tiny_artifacts), "--backend",
                        "ort_cpu", "--bind", "0.0.0.0:0"], cwd=REPO_ROOT, env=server_env(), capture_output=True,
                       text=True, timeout=60)
    assert r.returncode != 0 and "refusing to listen on 0.0.0.0" in r.stderr and "listening" not in r.stdout


def test_sleep_until_is_accurate():
    from hil.client import sleep_until

    errs = []
    for _ in range(20):
        target = time.perf_counter() + 0.01
        sleep_until(target)
        errs.append(time.perf_counter() - target)
    assert min(errs) >= 0 and max(errs) < 0.002


# ----------------------------------------------------------------- TensorRT (GPU)
needs_trt = pytest.mark.skipif(not (RUN_TRT and (ARTIFACTS / "actor_fp16.engine").exists()),
                               reason="needs DRONENAV_TRT_TESTS=1 and the seed-1 engines (python -m deploy.build_trt)")
HELD_OUT_20 = list(range(1_000_001_000, 1_000_001_020))


@needs_trt
@pytest.mark.parametrize("precision", ["fp32", "fp16"])
def test_trt_loop_matches_local_engine(precision):
    """Spec acceptance (FP32) + the default FP16 server: 20 held-out seeds in lockstep.
    Every (reason, steps) equals local TrtPolicyFactory evaluation of the same engine, and
    the actions received over the socket equal the local engine's actions on the same
    observations."""
    from deploy.trt_engine import TrtActor, TrtPolicyFactory
    from envs.config import load_env_config
    from eval.rollout import evaluate

    env_cfg = load_env_config(REPO_ROOT / "configs" / "env_default.yaml")
    engine = (ARTIFACTS / f"actor_{precision}.engine").read_bytes()
    proc, addr = start_server("--artifacts", str(ARTIFACTS), "--backend", f"trt_{precision}")
    try:
        remote, info = remote_episodes(addr, HELD_OUT_20, env_cfg=env_cfg)
    finally:
        stop_server(proc)
    assert info["engine_precision"] == precision
    actor = TrtActor(engine, max_batch=1)
    for _, rec in remote:
        local = np.concatenate([actor(d[None], s[None]) for d, s in zip(rec["depth"], rec["state"])])
        assert np.abs(local - rec["action"]).max() <= 1e-6
        assert np.array_equal(local, rec["action"])
    local_eps = evaluate(env_cfg, TrtPolicyFactory(engine), HELD_OUT_20)
    assert [(r.reason, r.steps) for r, _ in remote] == [(r.reason, r.steps) for r in local_eps]


@needs_trt
def test_trt_fp32_float16_depth_within_agreement_tolerance():
    """Float16 depth on the wire: actions within the FP32 agreement tolerance of the
    local engine run on the float32 observations (configs/deploy.yaml)."""
    from deploy.config import load_deploy_config
    from deploy.trt_engine import TrtActor
    from envs.config import load_env_config

    tol = load_deploy_config()["agreement_tolerance"]["trt_fp32"]
    proc, addr = start_server("--artifacts", str(ARTIFACTS), "--backend", "trt_fp32")
    try:
        remote, _ = remote_episodes(addr, HELD_OUT_20[:5], wire="float16",
                                    env_cfg=load_env_config(REPO_ROOT / "configs" / "env_default.yaml"))
    finally:
        stop_server(proc)
    actor = TrtActor((ARTIFACTS / "actor_fp32.engine").read_bytes(), max_batch=1)
    for _, rec in remote:
        local = np.concatenate([actor(d[None], s[None]) for d, s in zip(rec["depth"], rec["state"])])
        assert np.abs(local - rec["action"]).max() <= tol


# ----------------------------------------------------------------- network echo
def test_net_echo_round_trip_and_token(tmp_path):
    proc = subprocess.Popen([sys.executable, "-u", "-m", "hil.net_echo", "server", "--bind", "127.0.0.1:0",
                             "--token", "s3cret"], cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, start_new_session=True, env=server_env())
    try:
        addr = proc.stdout.readline().split()[2]
        threading.Thread(target=lambda: [None for _ in proc.stdout], daemon=True).start()
        from hil.net_echo import SIZES, run_client
        with pytest.raises(P.RemoteError, match="wrong token"):
            run_client(addr, "nope", 5, 2)
        res = run_client(addr, "s3cret", 30, 3)
        assert len(res) == 2 * len(SIZES)
        assert all(r["n"] in (30, 3) and 0 < r["p50_ms"] <= r["p99_ms"] <= r["max_ms"] for r in res.values())
        assert sorted(r["payload_bytes"] for r in res.values())[-1] == 16412
        r = subprocess.run([sys.executable, "-m", "hil.net_echo", "client", "--server", addr, "--token", "s3cret",
                            "--count", "10", "--paced-count", "2", "--out", str(tmp_path / "echo.json")],
                           cwd=REPO_ROOT, env=server_env(), capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stderr
        assert len(json.loads((tmp_path / "echo.json").read_text())["results"]) == 6
    finally:
        stop_server(proc)


def test_net_echo_refuses_lan_bind_without_token():
    r = subprocess.run([sys.executable, "-m", "hil.net_echo", "server", "--bind", "0.0.0.0:0"], cwd=REPO_ROOT,
                       env=server_env(), capture_output=True, text=True, timeout=60)
    assert r.returncode != 0 and "refusing to listen" in r.stderr
