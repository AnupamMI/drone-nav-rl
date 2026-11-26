"""Simulator client: runs DroneNavEnv and asks a policy server for every action (hil/SPEC.md).

    python -m hil.client --server HOST:PORT [--mode lockstep|realtime] [--extra-delay-ms D]
                         [--seeds heldout|selection|START:COUNT] [--out results/hil/<run>]

The client owns the episode loop, the seeds, the metrics and the latency log; the
server only maps observations to actions. Modes:

- lockstep: the sim waits for every ACT. Sim time does not depend on wall time, so
  outcomes must equal a local run of the same engine.
- realtime: steps are paced at policy_hz on the wall clock. An ACT that has not
  arrived ``--deadline-ms`` after the period started is a deadline miss: the previous
  action is applied (zero on the first step) and the late ACT is discarded.
  ``--extra-delay-ms`` adds a fixed delay before each ACT may be used.

Writes <out>/steps.csv.gz (one row per step), episodes.csv and summary.json.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import platform
import select
import socket
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from hil import protocol as P

STEP_FIELDS = ("episode_seed", "step", "seq", "rtt_ms", "server_queue_ms", "infer_ms", "network_ms", "sim_ms",
               "deadline_miss", "late_by_ms", "start_late_ms")
# time.sleep on Windows / Python 3.10 can overshoot by up to one timer tick (~15.6 ms);
# sleep coarsely until this close to the target, then spin.
SPIN_S = 0.020 if os.name == "nt" else 0.002


def sleep_until(t_target: float) -> None:
    """Sleep until ``time.perf_counter() >= t_target`` with sub-millisecond accuracy."""
    while True:
        left = t_target - time.perf_counter()
        if left <= 0:
            return
        if left > SPIN_S:
            time.sleep(left - SPIN_S)


class PolicyClient:
    """One TCP connection to a policy server; at most one OBS in flight."""

    def __init__(self, address: str, obs_spec: dict, mode: str = "lockstep", policy_hz: float = 20.0,
                 connect_timeout_s: float = 10.0, token: str | None = None):
        from hil.server import git_commit

        host, port = P.parse_address(address)
        self.sock = socket.create_connection((host, port), timeout=connect_timeout_s)
        self.sock.settimeout(None)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.wire = obs_spec["dtype"]
        self.seq = 0
        self.outstanding: int | None = None  # seq of an ACT we gave up waiting for
        hello = {"obs_spec": obs_spec, "action_dim": P.ACT_DIM, "policy_hz": policy_hz, "mode": mode,
                 "git_commit": git_commit()}
        if token:
            hello["token"] = token
        P.send_json(self.sock, P.HELLO, hello)
        try:
            h, payload = P.recv_message(self.sock)
            P.expect(h, payload, P.HELLO_ACK)
        except BaseException:
            self.sock.close()
            raise
        self.server_info = P.decode_json(payload)
        theirs = self.server_info.get("obs_spec", {})
        if theirs != obs_spec:
            self.close(send_bye=False)
            raise P.ProtocolError(f"server obs_spec {theirs} disagrees with ours {obs_spec}")

    def _read_act(self, seq: int):
        h, payload = P.recv_message(self.sock)
        P.expect(h, payload, P.ACT, seq=seq)
        return P.decode_act(payload)

    def drain(self) -> float | None:
        """Read a late ACT left over from a deadline miss; returns ms since it was given up on."""
        if self.outstanding is None:
            return None
        seq, t_deadline = self.outstanding
        self._read_act(seq)
        self.outstanding = None
        return (time.perf_counter() - t_deadline) * 1e3

    def request(self, depth: np.ndarray, state: np.ndarray, episode: int, deadline: float | None = None):
        """Send one OBS and wait for its ACT (until ``deadline``, a perf_counter time, if given).

        Returns ``(action or None, timing dict)``; None means the deadline passed."""
        late = self.drain()
        seq = self.seq = self.seq + 1
        payload = P.encode_obs(depth, state, self.wire)
        t0 = time.perf_counter()
        P.send_message(self.sock, P.OBS, payload, seq=seq, episode=episode)
        if deadline is not None:
            ready, _, _ = select.select([self.sock], [], [], max(deadline - time.perf_counter(), 0.0))
            if not ready:
                self.outstanding = (seq, deadline)
                return None, {"seq": seq, "late_prev_ms": late}
        action, t_recv, t_inf0, t_inf1 = self._read_act(seq)
        rtt = (time.perf_counter() - t0) * 1e3
        server_ms = (t_inf1 - t_recv) / 1e6
        return action, {"seq": seq, "rtt_ms": rtt, "server_queue_ms": (t_inf0 - t_recv) / 1e6,
                        "infer_ms": (t_inf1 - t_inf0) / 1e6, "network_ms": rtt - server_ms, "late_prev_ms": late}

    def end_episode(self, seed: int, reason: str, steps: int) -> None:
        P.send_json(self.sock, P.EPISODE_END, {"seed": seed, "reason": reason, "steps": steps}, episode=seed)

    def close(self, send_bye: bool = True) -> None:
        try:
            if send_bye:
                self.drain()
                P.send_message(self.sock, P.BYE)
        finally:
            self.sock.close()


def obs_spec_for(env, wire_dtype: str) -> dict:
    space = env.observation_space
    return {"depth_shape": list(space["depth"].shape), "state_dim": int(space["state"].shape[0]),
            "dtype": wire_dtype}


def run_episode(env, client: PolicyClient, seed: int, mode: str = "lockstep", deadline_ms: float = 40.0,
                extra_delay_ms: float = 0.0, step_rows: list | None = None, record: dict | None = None):
    """One episode through the server. Same accounting as eval.rollout.run_episode.

    ``record`` (a dict) collects per-step position, yaw, depth, state and action."""
    from eval.rollout import EpisodeResult

    period = 1.0 / env.cfg.sim.policy_freq
    obs, info = env.reset(seed=seed)
    start = np.asarray(info["position"], dtype=np.float64)
    goal = env.layout.goal
    ret, length, last = 0.0, 0.0, start
    prev = np.zeros(P.ACT_DIM, dtype=np.float32)
    misses = 0
    if record is not None:
        record.update(position=[start], yaw=[info["yaw"]], depth=[], state=[], action=[])
    t_period = time.perf_counter()
    step = 0
    while True:
        deadline = None
        start_late = None
        if mode == "realtime":
            sleep_until(t_period)
            start_late = (time.perf_counter() - t_period) * 1e3
            deadline = t_period + deadline_ms / 1e3
        action, tm = client.request(obs["depth"], obs["state"], episode=seed, deadline=deadline)
        if action is not None and extra_delay_ms > 0:
            usable = time.perf_counter() + extra_delay_ms / 1e3
            if deadline is not None and usable > deadline:
                action, tm["late_by_ms"] = None, (usable - deadline) * 1e3
            else:
                sleep_until(usable)
        miss = action is None
        if miss:
            misses += 1
            action = prev
        if record is not None:
            record["depth"].append(obs["depth"])
            record["state"].append(obs["state"])
            record["action"].append(action)
        t_sim = time.perf_counter()
        obs, r, term, trunc, info = env.step(action)
        sim_ms = (time.perf_counter() - t_sim) * 1e3
        prev = action
        step += 1
        ret += r
        pos = np.asarray(info["position"], dtype=np.float64)
        length += float(np.linalg.norm(pos - last))
        last = pos
        if record is not None:
            record["position"].append(pos)
            record["yaw"].append(info["yaw"])
        if step_rows is not None:
            step_rows.append({"episode_seed": seed, "step": step, "seq": tm["seq"], "rtt_ms": tm.get("rtt_ms"),
                              "server_queue_ms": tm.get("server_queue_ms"), "infer_ms": tm.get("infer_ms"),
                              "network_ms": tm.get("network_ms"), "sim_ms": sim_ms, "deadline_miss": int(miss),
                              "late_by_ms": tm.get("late_by_ms", tm.get("late_prev_ms")),
                              "start_late_ms": start_late})
        t_period += period
        if term or trunc:
            break
    client.end_episode(seed, info["termination_reason"], info["step"])
    res = EpisodeResult(seed=seed, reason=info["termination_reason"], steps=info["step"], ret=ret, path_length=length,
                        straight_dist=max(float(np.linalg.norm(goal - start)) - env.cfg.task.success_radius, 0.0),
                        terms={}, extra={"deadline_misses": misses})
    if record is not None:
        record.update({k: np.asarray(v) for k, v in record.items()})
        record.update(seed=seed, reason=res.reason, steps=res.steps)
    return res


def seed_list(spec: str) -> list[int]:
    if spec in ("heldout", "selection"):
        import yaml

        from envs.config import REPO_ROOT
        s = yaml.safe_load((REPO_ROOT / "configs" / "eval_final.yaml").read_text())["seed_sets"][spec]
        return list(range(s["start"], s["start"] + s["count"]))
    if ":" in spec:
        a, n = spec.split(":")
        return list(range(int(a), int(a) + int(n)))
    return [int(x) for x in spec.split(",")]


def _stats(x) -> dict:
    x = np.asarray([v for v in x if v is not None], dtype=np.float64)
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "mean": float(x.mean()), "p50": float(np.percentile(x, 50)),
            "p95": float(np.percentile(x, 95)), "p99": float(np.percentile(x, 99)), "max": float(x.max())}


def load_reference(path: str, policy: str) -> dict[int, tuple[str, int]]:
    """{seed: (reason, steps)} from a final_eval episodes.csv (column 'policy', held-out
    rows) or a deploy benchmark task_episodes.csv (column 'engine')."""
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    key = "engine" if "engine" in rows[0] else "policy"
    return {int(r["seed"]): (r["reason"], int(r["steps"])) for r in rows
            if r[key] == policy and r.get("seed_set", "heldout") == "heldout"}


def summarize_run(results, step_rows, period_ms: float, server_info: dict, args_dict: dict,
                  reference: dict | None = None) -> dict:
    from deploy.benchmark import outcome_diff, wilson
    from eval.rollout import summarize

    n = len(results)
    task = summarize(results)
    task["success_ci95"] = wilson(sum(r.success for r in results), n)
    task["collision_ci95"] = wilson(sum(r.reason == "collision" for r in results), n)
    rtt = [r["rtt_ms"] for r in step_rows]
    lat = {k: _stats(r[k] for r in step_rows) for k in ("rtt_ms", "server_queue_ms", "infer_ms", "network_ms",
                                                         "sim_ms", "start_late_ms")}
    lat["loop_ms"] = _stats(r["rtt_ms"] + r["sim_ms"] for r in step_rows if r["rtt_ms"] is not None)
    out = {"args": args_dict, "server": server_info, "n_episodes": n, "n_steps": len(step_rows), "task": task,
           "latency": lat, "period_ms": period_ms,
           "period_share": {k: lat["rtt_ms"][k] / period_ms for k in ("mean", "p50", "p95", "p99", "max")}
           if lat["rtt_ms"]["n"] else None,
           "loop_period_share": {k: lat["loop_ms"][k] / period_ms for k in ("mean", "p50", "p95", "p99", "max")}
           if lat["loop_ms"]["n"] else None,
           "deadline_miss_rate": float(np.mean([r["deadline_miss"] for r in step_rows])) if step_rows else None,
           "rtt_missing": sum(v is None for v in rtt)}
    if reference is not None:
        mine = {r.seed: (r.reason, r.steps) for r in results}
        out["vs_reference"] = outcome_diff(reference, mine)
        # rates of the reference run on the SAME seeds (across machines, compare these, not identity)
        ref = [reference[s][0] for s in mine if s in reference]
        if ref:
            k_s, k_c = ref.count("success"), ref.count("collision")
            out["reference_on_same_seeds"] = {"n": len(ref), "success_rate": k_s / len(ref),
                                              "success_ci95": wilson(k_s, len(ref)),
                                              "collision_rate": k_c / len(ref), "collision_ci95": wilson(k_c, len(ref))}
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--server", default="127.0.0.1:5555", help="policy server HOST:PORT")
    ap.add_argument("--mode", default="lockstep", choices=("lockstep", "realtime"))
    ap.add_argument("--deadline-ms", type=float, default=40.0,
                    help="realtime: an ACT must arrive this long after the period starts")
    ap.add_argument("--extra-delay-ms", type=float, default=0.0)
    ap.add_argument("--seeds", default="heldout", help="heldout | selection | START:COUNT | a,b,c")
    ap.add_argument("--env", default="configs/env_default.yaml")
    ap.add_argument("--depth-dtype", default="float32", choices=sorted(P.WIRE_DTYPES))
    ap.add_argument("--out", required=True, help="output dir for steps.csv, episodes.csv, summary.json")
    ap.add_argument("--record-seeds", default="", help="comma-separated seeds whose trajectories are saved (npz)")
    ap.add_argument("--reference", default=None, help="episodes CSV to compare outcomes with, seed by seed")
    ap.add_argument("--reference-policy", default=None, help="policy / engine name in --reference")
    ap.add_argument("--token", default=None, help="shared token the server requires (default: $DRONENAV_HIL_TOKEN)")
    args = ap.parse_args(argv)
    token = args.token or os.environ.get("DRONENAV_HIL_TOKEN") or None

    from envs.config import REPO_ROOT, load_env_config
    from envs.nav_env import DroneNavEnv

    out = Path(args.out)
    out = out if out.is_absolute() else REPO_ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    env_path = Path(args.env)
    env = DroneNavEnv(load_env_config(env_path if env_path.is_absolute() else REPO_ROOT / env_path))
    seeds = seed_list(args.seeds)
    record_seeds = {int(s) for s in args.record_seeds.split(",") if s}
    try:
        client = PolicyClient(args.server, obs_spec_for(env, args.depth_dtype), args.mode, env.cfg.sim.policy_freq,
                              token=token)
    except P.RemoteError as e:
        env.close()
        raise SystemExit(f"server {args.server} refused the connection: {e}")
    except OSError as e:
        env.close()
        raise SystemExit(f"cannot connect to {args.server}: {e} (is the server running and reachable? firewall?)")
    print(f"connected to {args.server}: {client.server_info.get('backend')} "
          f"({client.server_info.get('engine_precision')}), model {client.server_info.get('model')}", flush=True)
    results, step_rows = [], []
    t0 = time.perf_counter()
    try:
        for i, s in enumerate(seeds):
            rec = {} if s in record_seeds else None
            results.append(run_episode(env, client, s, args.mode, args.deadline_ms, args.extra_delay_ms,
                                       step_rows, rec))
            if rec is not None:
                (out / "traj").mkdir(exist_ok=True)
                np.savez_compressed(out / "traj" / f"seed_{s}.npz", **rec)
            if (i + 1) % 50 == 0 or i + 1 == len(seeds):
                k = sum(r.success for r in results)
                print(f"[client] {i + 1}/{len(seeds)} episodes, success {k / (i + 1):.1%}, "
                      f"{time.perf_counter() - t0:.0f} s", flush=True)
    finally:
        client.close()
        env.close()

    with gzip.open(out / "steps.csv.gz", "wt", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=STEP_FIELDS)
        w.writeheader()
        for r in step_rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    with open(out / "episodes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=("seed", "reason", "steps", "return", "path_length", "deadline_misses"))
        w.writeheader()
        for r in results:
            w.writerow({"seed": r.seed, "reason": r.reason, "steps": r.steps, "return": round(r.ret, 3),
                        "path_length": round(r.path_length, 3), "deadline_misses": r.extra["deadline_misses"]})
    reference = load_reference(args.reference, args.reference_policy) if args.reference else None
    summary = summarize_run(results, step_rows, 1e3 / env.cfg.sim.policy_freq, client.server_info, vars(args),
                            reference)
    summary["wall_s"] = time.perf_counter() - t0
    summary["client_platform"] = {"system": platform.system(), "release": platform.release(),
                                  "machine": platform.machine(), "python": platform.python_version()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    t, l = summary["task"], summary["latency"]["rtt_ms"]
    print(f"success {t['success_rate']:.1%} {tuple(round(100 * x, 1) for x in t['success_ci95'])}  collision "
          f"{t['collision_rate']:.1%} {tuple(round(100 * x, 1) for x in t['collision_ci95'])}  rtt mean {l['mean']:.3f} "
          f"p50 {l['p50']:.3f} p95 {l['p95']:.3f} p99 {l['p99']:.3f} ms  deadline misses {sum(r['deadline_miss'] for r in step_rows)}/{len(step_rows)}"
          + (f"  same outcome as reference {summary['vs_reference']['same_reason']}/{summary['vs_reference']['n']}"
             if reference else ""), flush=True)
    if ref := summary.get("reference_on_same_seeds"):
        print(f"reference on the same {ref['n']} seeds: success {ref['success_rate']:.1%} "
              f"{tuple(round(100 * x, 1) for x in ref['success_ci95'])}  collision {ref['collision_rate']:.1%} "
              f"{tuple(round(100 * x, 1) for x in ref['collision_ci95'])}", flush=True)


if __name__ == "__main__":
    main()
