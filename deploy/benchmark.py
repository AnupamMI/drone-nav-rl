"""Benchmark the deployed actor on the Orin: latency, FPS, power, action agreement, task.

    python -m deploy.benchmark [--config configs/deploy.yaml] [--skip-latency] [--skip-task] [--force]

Steps (all settings and pass criteria from configs/deploy.yaml):

1. Latency / FPS, batch 1, per backend (torch CUDA FP32, onnxruntime CPU FP32,
   TensorRT FP32 / FP16 / INT8). Each timed iteration is one control-loop decision
   on a recorded observation dict, split into
   - preprocess: obs dict -> contiguous float32 batch-1 arrays
   - inference: host->device copy, network, device->host copy (synchronised)
   - postprocess: clip to [-1, 1] (the action the env applies)
   Reports mean, p50, p95, p99, max per phase and for the total; FPS = 1 / mean total.
2. Power from tegrastats: an idle baseline, then each backend running the same loop
   flat out; mean total rail power, power above idle, and energy per decision.
   Temperatures at the end of the run.
3. Action agreement vs the PyTorch FP32 actor on CPU (exact FP32) over the
   recorded agreement observations: max / p99 / mean |delta action|, pass/fail.
4. Task performance on the 500 held-out env_default seeds for TensorRT FP32 /
   FP16 / INT8: success and collision rate with 95% Wilson intervals; FP16 and INT8
   pass if success drops by <= max_success_drop and collisions rise by
   <= max_collision_rise (percentage points) vs TensorRT FP32. Episode outcomes are
   also compared seed by seed (vs TRT FP32 and vs the final_eval reference run).

Refuses to run while a training process is alive (it would distort every number),
unless --force. Writes <results_dir>/benchmark.json, benchmark.md and
task_episodes.csv.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from deploy.config import load_deploy_config, resolve, seed_range

GPU_DEVFREQ = "/sys/class/devfreq/17000000.gpu"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval (same formula as scripts/final_eval.py)."""
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(c - h, 0.0), min(c + h, 1.0)


def latency_stats(times_s) -> dict:
    t = np.asarray(times_s) * 1e3
    return {"n": len(t), "mean_ms": float(t.mean()), "p50_ms": float(np.percentile(t, 50)),
            "p95_ms": float(np.percentile(t, 95)), "p99_ms": float(np.percentile(t, 99)),
            "max_ms": float(t.max()), "fps": float(1e3 / t.mean())}


def agreement_stats(actions: np.ndarray, reference: np.ndarray, tol: float) -> dict:
    err = np.abs(actions - reference)
    return {"n": len(err), "max_abs": float(err.max()), "p99_abs": float(np.percentile(err, 99)),
            "mean_abs": float(err.mean()), "tolerance": tol, "pass": bool(err.max() <= tol)}


def task_verdict(fp32: dict, other: dict, max_success_drop_pp: float, max_collision_rise_pp: float) -> dict:
    ds = 100 * (fp32["success_rate"] - other["success_rate"])
    dc = 100 * (other["collision_rate"] - fp32["collision_rate"])
    return {"success_drop_pp": ds, "collision_rise_pp": dc,
            "pass": bool(ds <= max_success_drop_pp and dc <= max_collision_rise_pp)}


def outcome_diff(a: dict[int, tuple[str, int]], b: dict[int, tuple[str, int]]) -> dict:
    """Seed-by-seed comparison of {seed: (reason, steps)} maps over their common seeds."""
    common = sorted(set(a) & set(b))
    return {"n": len(common),
            "same_reason": sum(a[s][0] == b[s][0] for s in common),
            "same_reason_and_steps": sum(a[s] == b[s] for s in common),
            "changed": [{"seed": s, "a": list(a[s]), "b": list(b[s])} for s in common if a[s][0] != b[s][0]]}


def training_running() -> list[str]:
    r = subprocess.run(["pgrep", "-af", "agents.train"], capture_output=True, text=True)
    return [l for l in r.stdout.splitlines() if "pgrep" not in l]


def _read(path) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def clock_info() -> dict:
    """CPU / GPU frequency state from sysfs (readable without root). Clocks count as
    locked when every CPU core and the GPU have min == max == their hardware maximum
    (what jetson_clocks sets). EMC is not readable without root and is not checked."""
    cpus = {}
    for d in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq")):
        cpus[d.split("/")[-2]] = {k: _read(f"{d}/{f}") for k, f in (
            ("governor", "scaling_governor"), ("cur", "scaling_cur_freq"), ("min", "scaling_min_freq"),
            ("max", "scaling_max_freq"), ("hw_max", "cpuinfo_max_freq"))}
    gpu = {k: _read(f"{GPU_DEVFREQ}/{k}") for k in ("governor", "cur_freq", "min_freq", "max_freq")}
    avail = (_read(f"{GPU_DEVFREQ}/available_frequencies") or "").split()
    gpu["hw_max"] = max(avail, key=int) if avail else None
    cpu_locked = bool(cpus) and all(c["min"] == c["max"] == c["hw_max"] for c in cpus.values())
    gpu_locked = gpu["hw_max"] is not None and gpu["min_freq"] == gpu["max_freq"] == gpu["hw_max"]
    fan = glob.glob("/sys/devices/platform/pwm-fan/hwmon/hwmon*/pwm1")
    return {"cpu": cpus, "gpu": gpu, "cpu_locked": cpu_locked, "gpu_locked": gpu_locked,
            "clocks_locked": cpu_locked and gpu_locked, "emc": "not readable without root",
            "fan_pwm": _read(fan[0]) if fan else None}


def system_info() -> dict:
    def run(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            return None
    import onnxruntime
    import tensorrt
    import torch
    nvp = run(["nvpmodel", "-q"]) or ""
    return {"time": datetime.now().isoformat(), "nvpmodel": nvp.splitlines()[0] if nvp else None,
            "clocks": clock_info(), "l4t": run(["cat", "/etc/nv_tegra_release"]),
            "python": platform.python_version(), "torch": torch.__version__,
            "tensorrt": tensorrt.__version__, "onnxruntime": onnxruntime.__version__,
            "git_commit": run(["git", "-C", str(resolve(".")), "rev-parse", "--short", "HEAD"])}


def make_backends(cfg: dict, policy, out) -> dict:
    """name -> raw(depth[B,...], state[B,...]) -> UNclipped actions (numpy, synchronised)."""
    import onnxruntime as ort
    import torch

    from agents.policy import ONNX_INPUT_NAMES, DeterministicActor
    from deploy.trt_engine import TrtActor

    torch.backends.cuda.matmul.allow_tf32 = False  # FP32 means FP32
    torch.backends.cudnn.allow_tf32 = False
    fns = {}
    for name in cfg["benchmark"]["backends"]:
        if name == "torch_cuda_fp32":
            actor = DeterministicActor(policy).to("cuda").eval()

            def f(d, s, actor=actor):
                with torch.no_grad():
                    return actor(torch.from_numpy(d).cuda(), torch.from_numpy(s).cuda()).cpu().numpy()
        elif name == "ort_cpu_fp32":
            ort.set_default_logger_severity(3)
            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            sess = ort.InferenceSession(str(out / "actor.onnx"), so, providers=["CPUExecutionProvider"])

            def f(d, s, sess=sess):
                return sess.run(None, dict(zip(ONNX_INPUT_NAMES, (d, s))))[0]
        else:
            actor = TrtActor((out / f"actor_{name.removeprefix('trt_')}.engine").read_bytes(),
                             max_batch=cfg["engine"]["max_batch"])

            def f(d, s, actor=actor):
                return actor(d, s, clip=False)
        fns[name] = f
    return fns


def preprocess(obs: dict) -> tuple[np.ndarray, np.ndarray]:
    return (np.ascontiguousarray(obs["depth"][None], dtype=np.float32),
            np.ascontiguousarray(obs["state"][None], dtype=np.float32))


def postprocess(out: np.ndarray) -> np.ndarray:
    return np.clip(out[0], -1.0, 1.0)


def control_loop_latency(raw, obs_list: list[dict], warmup: int, iters: int) -> dict:
    for i in range(warmup):
        postprocess(raw(*preprocess(obs_list[i % len(obs_list)])))
    pre, inf, post, tot = (np.empty(iters) for _ in range(4))
    for i in range(iters):
        obs = obs_list[i % len(obs_list)]
        t0 = time.perf_counter()
        d, s = preprocess(obs)
        t1 = time.perf_counter()
        out = raw(d, s)
        t2 = time.perf_counter()
        postprocess(out)
        t3 = time.perf_counter()
        pre[i], inf[i], post[i], tot[i] = t1 - t0, t2 - t1, t3 - t2, t3 - t0
    return {"total": latency_stats(tot), "preprocess": latency_stats(pre),
            "inference": latency_stats(inf), "postprocess": latency_stats(post)}


def _f(x, spec):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, spec)


def to_markdown(r: dict) -> str:
    sysi, clk = r["system"], r["system"]["clocks"]
    L = [f"# Deployment benchmark ({sysi['time'][:16]})", "",
         f"Model `{r['model']}` (commit `{sysi['git_commit']}`). {sysi['nvpmodel']}; clocks locked: "
         f"**{clk['clocks_locked']}** (CPU {clk['cpu_locked']}, GPU {clk['gpu_locked']} at "
         f"{int(clk['gpu']['cur_freq']) / 1e6:.1f} MHz; EMC not checked). TensorRT {sysi['tensorrt']}, "
         f"torch {sysi['torch']}, onnxruntime {sysi['onnxruntime']}.", ""]
    if r.get("engines"):
        L += ["## Engines", "", "Compute layers (convolutions, GEMMs) by kernel precision, read from the "
              "TensorRT kernel names.", "",
              "| Engine | Size KiB | Build s | Compute layers by precision | INT8 calibration |", "|---|---|---|---|---|"]
        for p, e in r["engines"].items():
            cal = (f"{e['calibration_samples']} observations, seeds {e['calibration_seeds']['start']}.."
                   f"{e['calibration_seeds']['start'] + e['calibration_seeds']['count'] - 1}"
                   if e.get("calibration_samples") else "–")
            L.append(f"| {p} | {e['engine_bytes'] / 1024:.0f} | {e.get('build_s')} | {e.get('layer_precision_counts')} "
                     f"| {cal} |")
        L.append("")
    if r["backends"] and "latency" in next(iter(r["backends"].values())):
        L += ["## Latency (batch 1, one control-loop decision)", "",
              "Inference = host->device copy + network + device->host copy. Loop = preprocess + inference + "
              "clip. FPS = 1 / mean loop time.", "",
              "| Backend | Inference mean / p50 / p95 / p99 ms | Loop mean / p50 / p95 / p99 ms | Pre + post mean ms "
              "| FPS | Power W (total) | Above idle W | mJ / decision (total / above idle) | Max temp C |",
              "|---|---|---|---|---|---|---|---|---|"]
        for b, x in r["backends"].items():
            i, t, pw = x["latency"]["inference"], x["latency"]["total"], x["power"]
            pp = x["latency"]["preprocess"]["mean_ms"] + x["latency"]["postprocess"]["mean_ms"]
            L.append(f"| {b} | {i['mean_ms']:.3f} / {i['p50_ms']:.3f} / {i['p95_ms']:.3f} / {i['p99_ms']:.3f} "
                     f"| {t['mean_ms']:.3f} / {t['p50_ms']:.3f} / {t['p95_ms']:.3f} / {t['p99_ms']:.3f} "
                     f"| {pp:.3f} | {t['fps']:.0f} | {_f(pw.get('total_w'), '.2f')} | {_f(pw.get('above_idle_w'), '.2f')} "
                     f"| {_f(pw.get('mj_per_decision_total'), '.2f')} / {_f(pw.get('mj_per_decision_above_idle'), '.3f')} "
                     f"| {_f(pw.get('temp_max_c'), '.1f')} |")
        if r.get("idle"):
            L += ["", f"Idle: {r['idle']['total_mw'] / 1000:.2f} W (sum of VDD_GPU_SOC + VDD_CPU_CV + VIN_SYS_5V0). "
                  f"Temperatures at the end: {r.get('temps_end_c')}."]
    L += ["", "## Action agreement vs PyTorch FP32 (CPU)", "",
          f"{r['agreement_obs']} recorded observations (agreement seeds, disjoint from training, selection, "
          "held-out and calibration seeds), batch 1, clipped actions.", "",
          "| Backend | Max abs | p99 abs | Mean abs | Tolerance | Result |", "|---|---|---|---|---|---|"]
    for b, x in r["backends"].items():
        ag = x["agreement"]
        L.append(f"| {b} | {ag['max_abs']:.2e} | {ag['p99_abs']:.2e} | {ag['mean_abs']:.2e} | "
                 f"{_f(ag['tolerance'], 'g')} | {'info' if ag['pass'] is None else ('pass' if ag['pass'] else 'FAIL')} |")
    if r.get("task"):
        t = r["task"]
        L += ["", f"## Task performance, {t['n']} held-out env_default seeds", "",
              "| Engine | Success [95% CI] | Collision [95% CI] | Out of bounds | Timeout | vs TRT FP32 "
              "| Same outcome as TRT FP32 |", "|---|---|---|---|---|---|---|"]
        for p, s in t["results"].items():
            lo, hi = s["success_ci95"]
            clo, chi = s["collision_ci95"]
            v = t["verdicts"].get(p)
            vs = "reference" if v is None else (f"success {-v['success_drop_pp']:+.1f} pp, collision "
                                                f"{v['collision_rise_pp']:+.1f} pp: {'pass' if v['pass'] else 'FAIL'}")
            d = t["vs_trt_fp32"].get(p)
            same = "–" if d is None else f"{d['same_reason']}/{d['n']} ({d['same_reason_and_steps']} same steps)"
            L.append(f"| {p} | {s['success_rate']:.1%} [{lo:.1%}, {hi:.1%}] | {s['collision_rate']:.1%} "
                     f"[{clo:.1%}, {chi:.1%}] | {s['out_of_bounds_rate']:.1%} | {s['timeout_rate']:.1%} | {vs} | {same} |")
        if (ref := t.get("trt_fp32_vs_reference")) is not None:
            L += ["", f"TensorRT FP32 vs the final_eval run of the same checkpoint (onnxruntime CPU FP32, "
                  f"`{t['reference_episodes']['path']}`): same outcome on {ref['same_reason']}/{ref['n']} seeds, "
                  f"same outcome and step count on {ref['same_reason_and_steps']}/{ref['n']}."]
    return "\n".join(L) + "\n"


def run_task(cfg: dict, out: Path, precisions, res_dir: Path) -> dict:
    from deploy.trt_engine import TrtPolicyFactory
    from envs.config import load_env_config
    from eval.rollout import evaluate, summarize

    t = cfg["task"]
    env_cfg = load_env_config(resolve(t["env_config"]))
    seeds = list(seed_range(t["seeds"]))
    results, outcomes, rows = {}, {}, []
    for prec in precisions:
        t0 = time.perf_counter()
        res = evaluate(env_cfg, TrtPolicyFactory((out / f"actor_{prec}.engine").read_bytes()), seeds,
                       n_workers=t["n_workers"])
        s = summarize(res)
        s["success_ci95"] = wilson(sum(r.success for r in res), len(res))
        s["collision_ci95"] = wilson(sum(r.reason == "collision" for r in res), len(res))
        s["eval_s"] = time.perf_counter() - t0
        results[f"trt_{prec}"] = s
        outcomes[f"trt_{prec}"] = {r.seed: (r.reason, r.steps) for r in res}
        rows += [{"engine": f"trt_{prec}", "seed": r.seed, "reason": r.reason, "steps": r.steps,
                  "return": round(r.ret, 3), "path_length": round(r.path_length, 3)} for r in res]
        print(f"task trt_{prec}: success {s['success_rate']:.1%} collision {s['collision_rate']:.1%} "
              f"({s['eval_s']:.0f}s)", flush=True)
    with open(res_dir / "task_episodes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    task = {"n": len(seeds), "results": results, "verdicts": {}, "vs_trt_fp32": {},
            "reference_episodes": t.get("reference_episodes")}
    if "trt_fp32" in results:
        for p, s in results.items():
            if p != "trt_fp32":
                task["verdicts"][p] = task_verdict(results["trt_fp32"], s, t["max_success_drop"],
                                                   t["max_collision_rise"])
                task["vs_trt_fp32"][p] = outcome_diff(outcomes["trt_fp32"], outcomes[p])
        if ref := t.get("reference_episodes"):
            with open(resolve(ref["path"])) as fh:
                rmap = {int(r["seed"]): (r["reason"], int(r["steps"])) for r in csv.DictReader(fh)
                        if r["policy"] == ref["policy"] and r["seed_set"] == "heldout"}
            if len(rmap) != len(seeds):
                raise SystemExit(f"reference {ref} has {len(rmap)} held-out rows, expected {len(seeds)}")
            task["trt_fp32_vs_reference"] = outcome_diff(rmap, outcomes["trt_fp32"])
    return task


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--skip-latency", action="store_true", help="agreement (+ task) only: no latency / power")
    ap.add_argument("--skip-task", action="store_true", help="skip the held-out task evaluation")
    ap.add_argument("--force", action="store_true", help="run even if a training process is alive")
    args = ap.parse_args(argv)
    cfg = load_deploy_config(args.config)
    if (busy := training_running()) and not args.force:
        raise SystemExit("training is running; benchmark numbers would be distorted:\n" + "\n".join(busy))
    out, res_dir = resolve(cfg["out_dir"]), resolve(cfg["results_dir"])
    res_dir.mkdir(parents=True, exist_ok=True)
    bcfg = cfg["benchmark"]

    from deploy.export_onnx import load_policy, torch_actions
    from deploy.power import TegraStats

    policy = load_policy(cfg["model"])
    z = np.load(out / "obs_agreement.npz")
    depth, state = z["depth"], z["state"]
    obs_list = [{"depth": depth[i], "state": state[i]} for i in range(len(depth))]
    reference = torch_actions(policy, depth, state)
    fns = make_backends(cfg, policy, out)
    report = {"model": cfg["model"], "system": system_info(), "config": cfg, "agreement_obs": len(depth),
              "engines": json.loads((out / "engines.json").read_text()) if (out / "engines.json").exists() else None,
              "backends": {}}
    for e in (report["engines"] or {}).values():
        e.pop("layers", None)  # full per-layer dump stays in engines.json

    # agreement first (batch 1, every recorded observation)
    for name, raw in fns.items():
        acts = np.stack([postprocess(raw(*preprocess(o))) for o in obs_list])
        tol = cfg["agreement_tolerance"].get(name)
        ag = agreement_stats(acts, reference, tol if tol is not None else float("inf"))
        if tol is None:
            ag.update({"tolerance": None, "pass": None})  # torch CUDA: informational
        report["backends"][name] = {"agreement": ag}
        print(f"agreement {name:16s} max {ag['max_abs']:.2e} mean {ag['mean_abs']:.2e} "
              f"{'info' if ag['pass'] is None else ('pass' if ag['pass'] else 'FAIL')}", flush=True)

    if not args.skip_latency:
        with TegraStats(bcfg["power_interval_ms"]) as ts:
            ts.idle("idle", bcfg["idle_seconds"])
            report["idle"] = ts.window("idle")
            for name, raw in fns.items():
                entry = report["backends"][name]
                entry["latency"] = control_loop_latency(raw, obs_list, bcfg["warmup_iters"], bcfg["iters"])
                k = [0]

                def step(k=k, raw=raw):
                    postprocess(raw(*preprocess(obs_list[k[0] % len(obs_list)])))
                    k[0] += 1
                n_calls = ts.measure(name, step, bcfg["power_seconds"])
                pw = ts.window(name)
                rate = n_calls / bcfg["power_seconds"]
                tot_w = pw["total_mw"] / 1000 if pw.get("n") else float("nan")
                above = tot_w - report["idle"]["total_mw"] / 1000
                entry["power"] = {**pw, "decisions_per_s": rate, "total_w": tot_w, "above_idle_w": above,
                                  "mj_per_decision_total": tot_w / rate * 1000,
                                  "mj_per_decision_above_idle": above / rate * 1000}
                t = entry["latency"]["total"]
                print(f"latency {name:16s} loop p50 {t['p50_ms']:.3f} p99 {t['p99_ms']:.3f} ms {t['fps']:.0f} FPS "
                      f"{tot_w:.2f} W (+{above:.2f})", flush=True)
            last = ts.samples[-1][1] if ts.samples else {}
            report["temps_end_c"] = last.get("temps_c")
        report["system"]["clocks_after"] = clock_info()

    if not args.skip_task:
        precs = [b.removeprefix("trt_") for b in fns if b.startswith("trt_")]
        report["task"] = run_task(cfg, out, precs, res_dir)

    (res_dir / "benchmark.json").write_text(json.dumps(report, indent=2, default=str))
    (res_dir / "benchmark.md").write_text(to_markdown(report))
    print(f"saved {res_dir}/benchmark.json, benchmark.md, task_episodes.csv")


if __name__ == "__main__":
    main()
