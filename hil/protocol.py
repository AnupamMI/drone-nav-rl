"""Wire protocol for the sim <-> policy-server loop (hil/SPEC.md, v0).

Every message is a fixed 32-byte little-endian header followed by a payload:

    magic u32 | type u16 | flags u16 | seq u32 | episode u32 | payload_len u32 | t_send_ns u64 | pad u32

Payloads: HELLO / HELLO_ACK / EPISODE_END / ERROR carry UTF-8 JSON; OBS carries the
depth image (float16 or float32, as agreed in HELLO) followed by the float32 state;
ACT carries 4 float32 actions followed by the server's t_recv, t_infer_start and
t_infer_end (u64, server monotonic clock, ns).
"""
from __future__ import annotations

import json
import socket
import struct
import time
from dataclasses import dataclass

import numpy as np

MAGIC = 0x444E4831  # "DNH1"
HEADER = struct.Struct("<IHHIIIQI")
assert HEADER.size == 32
MAX_PAYLOAD = 1 << 20  # 1 MiB: far above any OBS (16 KiB for float32 depth)

HELLO, HELLO_ACK, OBS, ACT, EPISODE_END, BYE, ERROR = range(1, 8)
TYPE_NAMES = {HELLO: "HELLO", HELLO_ACK: "HELLO_ACK", OBS: "OBS", ACT: "ACT",
              EPISODE_END: "EPISODE_END", BYE: "BYE", ERROR: "ERROR"}
ACT_DIM = 4
ACT_PAYLOAD = struct.Struct(f"<{ACT_DIM}f3Q")
WIRE_DTYPES = {"float16": np.float16, "float32": np.float32}


class ProtocolError(RuntimeError):
    """Malformed, unexpected or out-of-order message."""


class RemoteError(RuntimeError):
    """The peer sent an ERROR message."""


@dataclass(frozen=True)
class Header:
    type: int
    seq: int
    episode: int
    payload_len: int
    t_send_ns: int
    flags: int = 0


def now_ns() -> int:
    return time.monotonic_ns()


def pack_header(h: Header) -> bytes:
    return HEADER.pack(MAGIC, h.type, h.flags, h.seq & 0xFFFFFFFF, h.episode & 0xFFFFFFFF,
                       h.payload_len, h.t_send_ns, 0)


def unpack_header(buf: bytes) -> Header:
    if len(buf) != HEADER.size:
        raise ProtocolError(f"header must be {HEADER.size} bytes, got {len(buf)}")
    magic, typ, flags, seq, episode, n, t_send, _ = HEADER.unpack(buf)
    if magic != MAGIC:
        raise ProtocolError(f"bad magic 0x{magic:08X} (expected 0x{MAGIC:08X})")
    if typ not in TYPE_NAMES:
        raise ProtocolError(f"unknown message type {typ}")
    if n > MAX_PAYLOAD:
        raise ProtocolError(f"payload length {n} exceeds the {MAX_PAYLOAD}-byte limit")
    return Header(typ, seq, episode, n, t_send, flags)


def recv_exact(sock: socket.socket, n: int) -> bytes:
    """Read exactly ``n`` bytes, reassembling partial ``recv`` results."""
    buf = bytearray(n)
    view, got = memoryview(buf), 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError(f"peer closed the connection ({got}/{n} bytes read)")
        got += k
    return bytes(buf)


def send_message(sock: socket.socket, typ: int, payload: bytes = b"", seq: int = 0, episode: int = 0) -> int:
    """Write one message; returns its t_send_ns."""
    t = now_ns()
    sock.sendall(pack_header(Header(typ, seq, episode, len(payload), t)) + payload)
    return t


def recv_message(sock: socket.socket) -> tuple[Header, bytes]:
    h = unpack_header(recv_exact(sock, HEADER.size))
    return h, recv_exact(sock, h.payload_len) if h.payload_len else b""


def send_json(sock, typ: int, obj: dict, seq: int = 0, episode: int = 0) -> int:
    return send_message(sock, typ, json.dumps(obj).encode(), seq, episode)


def decode_json(payload: bytes) -> dict:
    try:
        return json.loads(payload.decode())
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ProtocolError(f"invalid JSON payload: {e}") from None


def expect(h: Header, payload: bytes, typ: int, seq: int | None = None) -> None:
    """Raise unless ``h`` is a ``typ`` message (with ``seq``, if given). ERROR -> RemoteError."""
    if h.type == ERROR:
        raise RemoteError(decode_json(payload))
    if h.type != typ:
        raise ProtocolError(f"expected {TYPE_NAMES[typ]}, got {TYPE_NAMES[h.type]}")
    if seq is not None and h.seq != (seq & 0xFFFFFFFF):
        raise ProtocolError(f"{TYPE_NAMES[typ]} seq {h.seq} does not match the request seq {seq}")


# ------------------------------------------------------------------ payloads
def encode_obs(depth: np.ndarray, state: np.ndarray, wire_dtype: str) -> bytes:
    return (np.ascontiguousarray(depth, dtype=WIRE_DTYPES[wire_dtype]).tobytes()
            + np.ascontiguousarray(state, dtype=np.float32).tobytes())


def obs_nbytes(depth_shape, state_dim: int, wire_dtype: str) -> int:
    return int(np.prod(depth_shape)) * np.dtype(WIRE_DTYPES[wire_dtype]).itemsize + 4 * state_dim


def decode_obs(payload: bytes, depth_shape, state_dim: int, wire_dtype: str) -> tuple[np.ndarray, np.ndarray]:
    """-> float32 ``depth`` (depth_shape) and ``state`` (state_dim,)."""
    expected = obs_nbytes(depth_shape, state_dim, wire_dtype)
    if len(payload) != expected:
        raise ProtocolError(f"OBS payload is {len(payload)} bytes, expected {expected}")
    nd = expected - 4 * state_dim
    depth = np.frombuffer(payload[:nd], dtype=WIRE_DTYPES[wire_dtype]).astype(np.float32).reshape(depth_shape)
    state = np.frombuffer(payload[nd:], dtype=np.float32).copy()
    return depth, state


def encode_act(action: np.ndarray, t_recv: int, t_infer_start: int, t_infer_end: int) -> bytes:
    a = np.asarray(action, dtype=np.float32).reshape(ACT_DIM)
    return ACT_PAYLOAD.pack(*a.tolist(), t_recv, t_infer_start, t_infer_end)


def decode_act(payload: bytes) -> tuple[np.ndarray, int, int, int]:
    if len(payload) != ACT_PAYLOAD.size:
        raise ProtocolError(f"ACT payload is {len(payload)} bytes, expected {ACT_PAYLOAD.size}")
    *a, t_recv, t0, t1 = ACT_PAYLOAD.unpack(payload)
    return np.array(a, dtype=np.float32), t_recv, t0, t1


def parse_address(addr: str, default_port: int = 5555) -> tuple[str, int]:
    """'host:port' | 'host' | ':port' -> (host, port). IPv6 as '[::1]:5555'."""
    if addr.startswith("["):
        host, _, rest = addr[1:].partition("]")
        return host, int(rest.lstrip(":") or default_port)
    host, sep, port = addr.rpartition(":")
    if not sep:
        return addr, default_port
    return host or "127.0.0.1", int(port)
