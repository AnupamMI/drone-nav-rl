"""Policy server: observation in, action out, over TCP (hil/SPEC.md).

    python -m hil.server [--artifacts deploy/artifacts/curriculum_s1] [--backend trt_fp16]
                         [--bind 127.0.0.1:5555] [--once] [--power-out FILE]

Holds one actor (TensorRT engine, or onnxruntime on the CPU) and no simulator or env
code: it only sees what a flight computer would. Serves one client at a time; with
``--once`` it exits after the first client says BYE. Prints ``listening on HOST:PORT``
once ready (``--bind HOST:0`` picks a free port).

Safety (the server has no encryption; use it only on a trusted home network or your
own phone hotspot, and stop it when done):
- the default bind is loopback (127.0.0.1); a LAN address must be given explicitly;
- ``--token`` (or the DRONENAV_HIL_TOKEN environment variable) sets a shared token the
  client must send in HELLO; a missing or wrong token is refused with an ERROR. The
  server refuses to listen on a non-loopback address without a token unless
  ``--insecure-no-token`` is given. The token is sent in clear text: it keeps other
  devices from driving the server by accident, it is not protection against an
  attacker on the same network;
- a client that does not complete the handshake within ``--handshake-timeout`` s is
  dropped, so an idle connection cannot block the single-client server.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import ipaddress
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from hil import protocol as P

BACKENDS = ("trt_fp16", "trt_fp32", "trt_int8", "ort_cpu")
DEFAULT_ARTIFACTS = "deploy/artifacts/curriculum_s1"
TOKEN_ENV = "DRONENAV_HIL_TOKEN"


def is_loopback(host: str) -> bool:
    """True if every address ``host`` resolves to is a loopback address."""
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    return bool(infos) and all(ipaddress.ip_address(i[4][0].split("%")[0]).is_loopback for i in infos)


def check_token(hello: dict, expected: str | None) -> str | None:
    """Reason to refuse (missing / wrong token), or None. Constant-time comparison."""
    if not expected:
        return None
    got = hello.get("token")
    if not isinstance(got, str) or not got:
        return "this server requires a token; none was sent (client: --token or %s)" % TOKEN_ENV
    if not hmac.compare_digest(got.encode(), expected.encode()):
        return "wrong token"
    return None


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "--short",
                               "HEAD"], capture_output=True, text=True, timeout=5).stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        return None


class Actor:
    """``actor(depth (k,64,64) f32, state (7,) f32) -> clipped action (4,) f32`` at batch 1."""

    def __init__(self, artifacts: Path, backend: str, ort_threads: int = 1):
        if backend not in BACKENDS:
            raise ValueError(f"unknown backend {backend!r}; expected one of {BACKENDS}")
        meta = json.loads((artifacts / "actor_onnx.json").read_text())
        self.depth_shape, (self.state_dim,) = (tuple(v) for v in meta["inputs"].values())
        self.backend = backend
        onnx_path = artifacts / "actor.onnx"
        self.info = {"backend": backend, "onnx_sha256": _sha256(onnx_path), "model": meta.get("model"),
                     "git_commit": git_commit()}
        if backend == "ort_cpu":
            import onnxruntime as ort

            from agents.policy import ONNX_INPUT_NAMES
            ort.set_default_logger_severity(3)
            so = ort.SessionOptions()
            so.intra_op_num_threads, so.inter_op_num_threads, so.log_severity_level = ort_threads, 1, 3
            sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
            names = ONNX_INPUT_NAMES
            self._fn = lambda d, s: sess.run(None, {names[0]: d[None], names[1]: s[None]})[0][0]
            self.info.update(engine_precision="fp32", onnxruntime=ort.__version__)
        else:
            import tensorrt

            from deploy.trt_engine import TrtActor
            prec = backend.removeprefix("trt_")
            engine = artifacts / f"actor_{prec}.engine"
            trt_actor = TrtActor(engine.read_bytes(), max_batch=1)
            self._fn = lambda d, s: trt_actor(d[None], s[None], clip=False)[0]
            self.info.update(engine_precision=prec, engine_sha256=_sha256(engine), tensorrt=tensorrt.__version__)

    def obs_spec(self) -> dict:
        return {"depth_shape": list(self.depth_shape), "state_dim": self.state_dim}

    def __call__(self, depth: np.ndarray, state: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(self._fn(depth, state), dtype=np.float32), -1.0, 1.0)


def check_hello(hello: dict, actor: Actor) -> str | None:
    """Reason to refuse the client, or None."""
    spec = hello.get("obs_spec") or {}
    if list(spec.get("depth_shape", [])) != list(actor.depth_shape) or spec.get("state_dim") != actor.state_dim:
        return f"obs_spec {spec} does not match the model's {actor.obs_spec()}"
    if spec.get("dtype") not in P.WIRE_DTYPES:
        return f"unsupported depth dtype {spec.get('dtype')!r}; expected one of {sorted(P.WIRE_DTYPES)}"
    if hello.get("action_dim") != P.ACT_DIM:
        return f"action_dim {hello.get('action_dim')} != {P.ACT_DIM}"
    return None


def handshake(conn: socket.socket, token: str | None, timeout_s: float, log=print) -> dict | None:
    """Read HELLO within ``timeout_s`` and check the token. Returns the HELLO dict, or None
    after sending ERROR (wrong / missing token)."""
    conn.settimeout(timeout_s)
    try:
        h, payload = P.recv_message(conn)
    except socket.timeout:
        raise ConnectionError(f"no HELLO within {timeout_s:g} s") from None
    finally:
        conn.settimeout(None)
    P.expect(h, payload, P.HELLO)
    hello = P.decode_json(payload)
    if reason := check_token(hello, token):
        P.send_json(conn, P.ERROR, {"code": "auth", "message": reason})
        log(f"refused client: {reason}")
        return None
    return hello


def serve_client(conn: socket.socket, actor: Actor, log=print, power_out: Path | None = None,
                 token: str | None = None, handshake_timeout_s: float = 10.0) -> dict:
    """Run one client session until BYE / disconnect. Returns per-session counters."""
    stats = {"obs": 0, "episodes": 0, "infer_ms_sum": 0.0}
    hello = handshake(conn, token, handshake_timeout_s, log)
    if hello is None:
        return stats
    if reason := check_hello(hello, actor):
        P.send_json(conn, P.ERROR, {"code": "obs_spec", "message": reason})
        log(f"refused client: {reason}")
        return stats
    wire = hello["obs_spec"]["dtype"]
    ts = None
    if power_out is not None:  # started BEFORE HELLO_ACK: its start-up wait must not delay the first OBS
        from deploy.power import TegraStats
        ts = TegraStats(100).__enter__()
        t_power = time.perf_counter()
    P.send_json(conn, P.HELLO_ACK, {**actor.info, "obs_spec": {**actor.obs_spec(), "dtype": wire}})
    log(f"client hello: mode={hello.get('mode')} dtype={wire} policy_hz={hello.get('policy_hz')} "
        f"git={hello.get('git_commit')}")
    try:
        while True:
            h, payload = P.recv_message(conn)
            if h.type == P.OBS:
                t_recv = P.now_ns()
                depth, state = P.decode_obs(payload, actor.depth_shape, actor.state_dim, wire)
                t0 = P.now_ns()
                a = actor(depth, state)
                t1 = P.now_ns()
                P.send_message(conn, P.ACT, P.encode_act(a, t_recv, t0, t1), seq=h.seq, episode=h.episode)
                stats["obs"] += 1
                stats["infer_ms_sum"] += (t1 - t0) / 1e6
            elif h.type == P.EPISODE_END:
                stats["episodes"] += 1
                e = P.decode_json(payload)
                if stats["episodes"] % 50 == 0 or stats["episodes"] <= 3:
                    log(f"episode {stats['episodes']}: seed {e.get('seed')} {e.get('reason')} {e.get('steps')} steps; "
                        f"mean infer {stats['infer_ms_sum'] / max(stats['obs'], 1):.3f} ms over {stats['obs']} obs")
            elif h.type == P.BYE:
                break
            elif h.type == P.ERROR:
                log(f"client error: {P.decode_json(payload)}")
                break
            else:
                raise P.ProtocolError(f"unexpected {P.TYPE_NAMES[h.type]} from client")
    finally:
        if ts is not None:
            ts.marks["session"] = (t_power, time.perf_counter())
            ts.__exit__(None, None, None)
            power_out.parent.mkdir(parents=True, exist_ok=True)
            power_out.write_text(json.dumps({"session": ts.window("session", settle_s=0.0), **stats}, indent=2))
    return stats


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--artifacts", default=DEFAULT_ARTIFACTS, help="dir with actor.onnx, actor_onnx.json, engines")
    ap.add_argument("--backend", default="trt_fp16", choices=BACKENDS)
    ap.add_argument("--bind", default="127.0.0.1:5555", help="HOST:PORT to listen on; default loopback. A LAN address "
                    "(e.g. 192.168.1.50:5555) exposes the server and needs a token")
    ap.add_argument("--once", action="store_true", help="exit after the first client session")
    ap.add_argument("--power-out", default=None, help="write tegrastats power over each session to this JSON")
    ap.add_argument("--token", default=None, help=f"shared token clients must send (default: ${TOKEN_ENV})")
    ap.add_argument("--insecure-no-token", action="store_true",
                    help="allow listening on a non-loopback address without a token")
    ap.add_argument("--handshake-timeout", type=float, default=10.0, help="seconds a new client has to send HELLO")
    args = ap.parse_args(argv)
    token = args.token or os.environ.get(TOKEN_ENV) or None
    host, port = P.parse_address(args.bind)
    if not is_loopback(host) and not token and not args.insecure_no_token:
        raise SystemExit(f"refusing to listen on {host} (not loopback) without a token: pass --token or set "
                         f"{TOKEN_ENV} (or --insecure-no-token if you really mean it)")

    from envs.config import REPO_ROOT
    artifacts = Path(args.artifacts)
    artifacts = artifacts if artifacts.is_absolute() else REPO_ROOT / artifacts
    actor = Actor(artifacts, args.backend)
    actor(np.zeros(actor.depth_shape, np.float32), np.zeros(actor.state_dim, np.float32))  # warm up
    srv = socket.create_server((host, port), family=socket.AF_INET6 if ":" in host else socket.AF_INET, backlog=1)
    print(f"listening on {host}:{srv.getsockname()[1]} backend={args.backend} model={actor.info['model']} "
          f"token={'required' if token else 'none'}", flush=True)
    if not is_loopback(host):
        print("WARNING: reachable from the network. Use only on a trusted home network or your own hotspot "
              "(never public Wi-Fi), and stop the server (Ctrl+C) when done.", flush=True)

    def log(msg):
        print(f"[server {time.strftime('%H:%M:%S')}] {msg}", flush=True)

    try:
        while True:
            conn, peer = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            log(f"client connected from {peer[0]}:{peer[1]}")
            with conn:
                try:
                    s = serve_client(conn, actor, log, Path(args.power_out) if args.power_out else None,
                                     token, args.handshake_timeout)
                    log(f"session ended: {s['episodes']} episodes, {s['obs']} observations")
                except P.ProtocolError as e:
                    log(f"session aborted: {e}")
                    try:
                        P.send_json(conn, P.ERROR, {"code": "protocol", "message": str(e)})
                    except OSError:
                        pass
                except ConnectionError as e:
                    log(f"session aborted: {e}")
            if args.once:
                break
    except KeyboardInterrupt:
        pass
    finally:
        srv.close()


if __name__ == "__main__":
    sys.exit(main())
