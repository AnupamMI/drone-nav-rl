# Hardware-in-the-loop: sim ↔ Orin spec (v0, not implemented yet)

**Goal:** run the closed loop with the policy on the Orin and the simulator in a
separate process (on a host PC, or on the Orin itself over loopback). Measure what
a real deployment would face:

- the latency of each observation → action round trip, broken down
- missed control deadlines
- whether task performance on the held-out seeds survives that loop

## Roles

```
  sim client (DroneNavEnv)                    Orin server (policy)
  ------------------------                    --------------------
  reset(seed) ─────────────── HELLO ────────► load engine, check spec
             ◄────────────── HELLO_ACK ─────
  loop @ 20 Hz:
    obs ───────────────────── OBS ──────────► TensorRT actor (batch 1)
    apply action ◄─────────── ACT ───────────
    env.step(action)
  end of episode ─────────── EPISODE_END ───► log
```

- **Server** (`hil/server.py`) runs on the Orin. It holds one `deploy.trt_engine.TrtActor`
  (precision chosen at start). It has no simulator or env code, so it sees only
  what a real flight computer would: an observation in, an action out.
- **Client** (`hil/client.py`) runs `DroneNavEnv` and owns the episode loop, seeds,
  metrics and the latency log.
- **Transport:** one TCP connection with `TCP_NODELAY`, and one request in flight at
  a time. UDP is a possible v1 option if TCP tail latency turns out to matter.

## Messages

Every message has a fixed 32-byte little-endian header followed by a payload:

| Field | Type | Meaning |
|---|---|---|
| magic | u32 | `0x444E4831` ("DNH1"), rejects stray connections |
| type | u16 | 1 HELLO, 2 HELLO_ACK, 3 OBS, 4 ACT, 5 EPISODE_END, 6 BYE, 7 ERROR |
| flags | u16 | reserved, 0 |
| seq | u32 | per-connection counter; an ACT echoes its OBS's seq |
| episode | u32 | episode seed (low 32 bits) |
| payload_len | u32 | bytes after the header |
| t_send_ns | u64 | sender's monotonic clock when the message was written |
| (pad) | u32 | to 32 bytes |

Payloads:

- **HELLO** (client → server): UTF-8 JSON with `obs_spec` (depth shape, state dim,
  dtype), `action_dim`, `policy_hz`, `mode`, and the client's `git_commit`.
- **HELLO_ACK** (server → client): JSON with `engine_precision`, `engine_sha256`,
  `onnx_sha256`, `tensorrt` version and `git_commit`. The client refuses to run if
  `obs_spec` disagrees.
- **OBS:** depth as float16 `(k, 64, 64)` (8 KiB for k = 1), then state as float32
  `(7,)`.
  - Depth is in [0, 1] with 5 m range, so float16's 2⁻¹¹ relative step is about
    2.4 mm at 5 m. That is far below what the policy can resolve.
  - The server converts to float32 before inference. A v0 test checks that the
    float16 round trip changes no held-out episode outcome versus float32 (see
    Validation). If it does, OBS switches to float32 (16 KiB).
- **ACT** (server → client): 4 × float32 action, clipped, followed by the server's
  timestamps as 3 × u64:
  - `t_recv_ns`: OBS fully read
  - `t_infer_start_ns`
  - `t_infer_end_ns`: just before ACT is written
- **EPISODE_END:** JSON `{seed, reason, steps}`. The server logs it; no reply.
- **ERROR:** JSON `{code, message}`. The receiver logs it and closes the connection.

The two machines' clocks are never compared. The client measures the round trip on
its own clock, and the server reports intervals on its own clock.

## Loop modes

1. **lockstep** (correctness): the sim waits for each ACT before stepping. Sim time
   doesn't depend on wall time, so results must match local TensorRT evaluation of
   the same engine exactly (see Validation).
2. **realtime** (deployment-like): the client paces steps at 20 Hz wall clock (a
   50 ms period).
   - If no ACT for this step has arrived by the deadline, the client applies the
     previous action (zero action on the first step) and counts a **deadline miss**.
   - A late ACT is discarded, and logged with how late it was.
   - The client never has more than one OBS outstanding, so latency can't pile up
     in a queue.
3. **realtime + injected delay** (`--extra-delay-ms D`, client side): adds a fixed
   delay before using each ACT, to measure how task success degrades with
   latency. Planned sweep: D ∈ {0, 10, 25, 40, 60} ms.

## Latency log

One CSV row per step (`hil_<run>/steps.csv`):

| Column | Meaning |
|---|---|
| `episode_seed`, `step`, `seq` | identifiers |
| `rtt_ms` | client: OBS write start → ACT fully read |
| `server_queue_ms` | server: `t_infer_start − t_recv` |
| `infer_ms` | server: `t_infer_end − t_infer_start` (includes H2D/D2H copies) |
| `network_ms` | `rtt − (t_infer_end − t_recv)`: wire time plus both ends' socket and serialisation overhead |
| `deadline_miss` | 0/1 (realtime modes only) |
| `late_by_ms` | how late a discarded ACT was |

Per run, `summary.json` holds:

- p50 / p95 / p99 / max of `rtt_ms`, `infer_ms` and `network_ms`
- the deadline-miss rate
- task metrics (success, collision, out-of-bounds, timeout, with 95% Wilson
  intervals), using the same `summarize` as `eval/rollout.py`
- server-side tegrastats power (`deploy/power.py`), over the whole run

## Validation (acceptance for v0)

- **Protocol unit tests:** header pack/unpack round trip, rejecting a bad magic or
  an oversized length, a seq mismatch raising an error, and partial reads (a
  message split across `recv` calls) reassembling correctly.
- **Loopback end-to-end test**, client and server on the Orin with the TensorRT
  FP32 engine, lockstep mode, 20 held-out seeds:
  - every episode's `(reason, steps)` must equal local `TrtPolicyFactory`
    evaluation of the same engine
  - the actions must match to within 1e-6 (float16 depth: within the FP32
    agreement tolerance in `configs/deploy.yaml`)
- **Full run:** all 500 held-out default seeds in lockstep and in realtime
  mode, over loopback and, if a host PC is available, over Ethernet.
  - The realtime run's success / collision is compared with lockstep using the
    same rule as `deploy.benchmark`: ≤ 1 pp success drop and ≤ 1 pp collision
    rise.
  - The deadline-miss rate is reported as is, with no threshold set in advance.

## Out of scope for v0

- Running the simulator on a different machine than the one doing the evaluation
  bookkeeping (the client does both).
- Authentication or encryption. The server binds to a configured interface
  (default `127.0.0.1`) and accepts only one client.
- ROS 2 / PX4 integration. The message layout maps one-to-one onto a ROS 2
  service (observation in, action out), which would be the next step.
- Multiple drones or batched requests.

## Planned files

```
hil/protocol.py   header + payload encode/decode, framed socket read/write
hil/server.py     python -m hil.server --engine deploy/artifacts/<run>/actor_fp32.engine --bind 127.0.0.1:5555
hil/client.py     python -m hil.client --server 127.0.0.1:5555 --mode lockstep|realtime [--extra-delay-ms D] --seeds heldout
hil/README.md     how to run on loopback and over Ethernet
tests/test_hil_protocol.py
```
