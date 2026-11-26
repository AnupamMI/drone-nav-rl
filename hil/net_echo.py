"""Network-only round trip (no inference): separates link cost (e.g. Wi-Fi) from inference.

On the Orin (server; same port, token and bind rules as hil.server):

    python -m hil.net_echo server --bind <orin-lan-ip>:5555 --token <token>

On the laptop (client):

    python -m hil.net_echo client --server <orin-lan-ip>:5555 --token <token> --out results/hil/laptop_echo.json

Uses the policy protocol's framing (hil/protocol.py): the client sends OBS-sized
messages and the server answers each with an ACT-sized message at once. Payload
sizes: 64 B, a float16-depth OBS (8,220 B) and a float32-depth OBS (16,412 B); each
sent back to back and paced at 20 Hz (Wi-Fi power saving can add latency when
packets are spaced out). Reports mean / p50 / p95 / p99 / max round trip in ms.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import time
from pathlib import Path

import numpy as np

from hil import protocol as P
from hil.server import TOKEN_ENV, handshake, is_loopback

SIZES = {"64 B": 64, "OBS float16 depth (8,220 B)": P.obs_nbytes((1, 64, 64), 7, "float16"),
         "OBS float32 depth (16,412 B)": P.obs_nbytes((1, 64, 64), 7, "float32")}


def serve(conn: socket.socket, token: str | None, timeout_s: float, log=print) -> int:
    """Echo session: HELLO (token checked) -> ACK, then ACT for every OBS until BYE."""
    hello = handshake(conn, token, timeout_s, log)
    if hello is None:
        return 0
    P.send_json(conn, P.HELLO_ACK, {"echo": True})
    n = 0
    zero = np.zeros(P.ACT_DIM, np.float32)
    while True:
        h, _ = P.recv_message(conn)
        if h.type == P.OBS:
            t = P.now_ns()
            P.send_message(conn, P.ACT, P.encode_act(zero, t, t, P.now_ns()), seq=h.seq, episode=h.episode)
            n += 1
        elif h.type in (P.BYE, P.ERROR):
            return n
        else:
            raise P.ProtocolError(f"unexpected {P.TYPE_NAMES[h.type]}")


def measure(sock: socket.socket, size: int, count: int, interval_s: float, seq0: int) -> tuple[list[float], int]:
    from hil.client import sleep_until

    payload = bytes(size)
    rtts, seq = [], seq0
    t_next = time.perf_counter()
    for _ in range(count):
        if interval_s:
            sleep_until(t_next)
            t_next += interval_s
        seq += 1
        t0 = time.perf_counter()
        P.send_message(sock, P.OBS, payload, seq=seq)
        h, body = P.recv_message(sock)
        P.expect(h, body, P.ACT, seq=seq)
        rtts.append((time.perf_counter() - t0) * 1e3)
    return rtts, seq


def stats(x: list[float]) -> dict:
    a = np.asarray(x)
    return {"n": len(a), "mean_ms": float(a.mean()), "p50_ms": float(np.percentile(a, 50)),
            "p95_ms": float(np.percentile(a, 95)), "p99_ms": float(np.percentile(a, 99)), "max_ms": float(a.max())}


def run_client(server: str, token: str | None, count: int, paced_count: int, warmup: int = 20) -> dict:
    host, port = P.parse_address(server)
    sock = socket.create_connection((host, port), timeout=10)
    sock.settimeout(10)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    hello = {"echo": True, **({"token": token} if token else {})}
    P.send_json(sock, P.HELLO, hello)
    h, body = P.recv_message(sock)
    P.expect(h, body, P.HELLO_ACK)
    out, seq = {}, 0
    try:
        _, seq = measure(sock, 64, warmup, 0.0, seq)
        for name, size in SIZES.items():
            for pacing, n, interval in (("back to back", count, 0.0), ("20 Hz", paced_count, 0.05)):
                rtts, seq = measure(sock, size, n, interval, seq)
                out[f"{name}, {pacing}"] = {"payload_bytes": size, "interval_ms": interval * 1e3, **stats(rtts)}
        P.send_message(sock, P.BYE)
    finally:
        sock.close()
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="role", required=True)
    s = sub.add_parser("server")
    s.add_argument("--bind", default="127.0.0.1:5555")
    s.add_argument("--token", default=None, help=f"default: ${TOKEN_ENV}")
    s.add_argument("--insecure-no-token", action="store_true")
    s.add_argument("--handshake-timeout", type=float, default=10.0)
    s.add_argument("--once", action="store_true")
    c = sub.add_parser("client")
    c.add_argument("--server", required=True, help="HOST:PORT of the echo server")
    c.add_argument("--token", default=None, help=f"default: ${TOKEN_ENV}")
    c.add_argument("--count", type=int, default=500, help="back-to-back round trips per payload size")
    c.add_argument("--paced-count", type=int, default=200, help="20 Hz round trips per payload size")
    c.add_argument("--out", default=None, help="write the results as JSON")
    args = ap.parse_args(argv)
    token = args.token or os.environ.get(TOKEN_ENV) or None

    if args.role == "server":
        host, port = P.parse_address(args.bind)
        if not is_loopback(host) and not token and not args.insecure_no_token:
            raise SystemExit(f"refusing to listen on {host} (not loopback) without a token: pass --token or set "
                             f"{TOKEN_ENV}")
        srv = socket.create_server((host, port), family=socket.AF_INET6 if ":" in host else socket.AF_INET,
                                   backlog=1)
        print(f"listening on {host}:{srv.getsockname()[1]} (echo, no inference) "
              f"token={'required' if token else 'none'}", flush=True)
        if not is_loopback(host):
            print("WARNING: reachable from the network. Use only on a trusted home network or your own hotspot, "
                  "and stop the server (Ctrl+C) when done.", flush=True)
        try:
            while True:
                conn, peer = srv.accept()
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                with conn:
                    try:
                        n = serve(conn, token, args.handshake_timeout)
                        print(f"[echo] {peer[0]}: {n} round trips", flush=True)
                    except (P.ProtocolError, ConnectionError, OSError) as e:
                        print(f"[echo] {peer[0]}: session aborted: {e}", flush=True)
                if args.once:
                    break
        except KeyboardInterrupt:
            pass
        finally:
            srv.close()
        return

    try:
        res = run_client(args.server, token, args.count, args.paced_count)
    except P.RemoteError as e:
        raise SystemExit(f"echo server {args.server} refused the connection: {e}")
    except OSError as e:
        raise SystemExit(f"cannot reach {args.server}: {e} (server running? same network? firewall?)")
    print(f"{'payload, pacing':<48} {'mean':>7} {'p50':>7} {'p95':>7} {'p99':>7} {'max':>7}  (ms)")
    for name, r in res.items():
        print(f"{name:<48} {r['mean_ms']:7.2f} {r['p50_ms']:7.2f} {r['p95_ms']:7.2f} {r['p99_ms']:7.2f} "
              f"{r['max_ms']:7.2f}")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"server": args.server, "results": res}, indent=2))
        print(f"saved {out}")


if __name__ == "__main__":
    main()
