"""Benchmark the deployed actor on the Orin: latency, FPS, power, action agreement, task.

    python -m deploy.benchmark [--config configs/deploy.yaml] [--skip-task] [--force]

Steps (all settings and pass criteria from configs/deploy.yaml):

1. Latency / FPS, batch 1, per backend (torch CUDA FP32, onnxruntime CPU FP32,
   TensorRT FP32 / FP16 / INT8): each timed call includes host->device copy,
   inference and device->host copy, i.e. what the 20 Hz control loop pays.
   Reports mean, p50, p95, p99 and FPS = 1 / mean latency.
2. Power from tegrastats: an idle baseline, then each backend under sustained
   batch-1 load; mean rail power and energy per inference above idle.
3. Action agreement vs the PyTorch FP32 actor on CPU (exact FP32) over the
   recorded agreement observations: max / p99 / mean |delta action|, pass/fail.
4. Task performance on the 500 held-out env_default seeds for TensorRT FP32 /
   FP16 / INT8: success and collision rate with 95% Wilson intervals; FP16 and INT8
   pass if success drops by <= max_success_drop and collisions rise by
   <= max_collision_rise (percentage points) vs TensorRT FP32.

Refuses to run while a training process is alive (it would distort every number),
unless --force. Writes <results_dir>/benchmark.json and benchmark.md.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import time
from datetime import datetime

import numpy as np

from deploy.config import load_deploy_config, resolve, seed_range


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval (same formula as scripts/final_eval.py)."""
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(c - h, 0.0), min(c + h, 1.0)


def latency_stats(times_s: list[float]) -> dict:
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


def training_running() -> list[str]:
    r = subprocess.run(["pgrep", "-af", "agents.train"], capture_output=True, text=True)
    return [l for l in r.stdout.splitlines() if "pgrep" not in l]


def system_info() -> dict:
    def run(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            return None
    import tensorrt
    import torch
    return {"time": datetime.now().isoformat(), "nvpmodel": run(["nvpmodel", "-q"]),
            "l4t": run(["cat", "/etc/nv_tegra_release"]), "python": platform.python_version(),
            "torch": torch.__version__, "tensorrt": tensorrt.__version__}


def make_backends(cfg: dict, policy, out) -> dict:
    """name -> fn(depth[B,...], state[B,...]) -> clipped actions (numpy)."""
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
                    a = actor(torch.from_numpy(d).cuda(), torch.from_numpy(s).cuda()).cpu().numpy()
                return np.clip(a, -1, 1)
        elif name == "ort_cpu_fp32":
            ort.set_default_logger_severity(3)
            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            sess = ort.InferenceSession(str(out / "actor.onnx"), so, providers=["CPUExecutionProvider"])

            def f(d, s, sess=sess):
                return np.clip(sess.run(None, dict(zip(ONNX_INPUT_NAMES, (d, s))))[0], -1, 1)
        else:
            prec = name.removeprefix("trt_")
            f = TrtActor((out / f"actor_{prec}.engine").read_bytes(), max_batch=cfg["engine"]["max_batch"])
        fns[name] = f
    return fns


def to_markdown(r: dict) -> str:
    L = [f"# Deployment benchmark ({r['system']['time'][:16]})", "",
         f"Model `{r['model']}`. {r['system']['nvpmodel']!s}. TensorRT {r['system']['tensorrt']}, "
         f"torch {r['system']['torch']}. Batch 1; latency includes host<->device copies.", "",
         "| Backend | Mean ms | p50 ms | p95 ms | p99 ms | FPS | Power above idle (W) | mJ / inference "
         "| Max abs action diff vs torch FP32 | Agreement |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for b, x in r["backends"].items():
        lat, pw, ag = x["latency"], x.get("power", {}), x.get("agreement")
        if ag is None:
            diff, verdict = "–", "reference"
        else:
            diff = f"{ag['max_abs']:.2e}"
            verdict = f"{'pass' if ag['pass'] else 'FAIL'} (tol {ag['tolerance']:g})"
        L.append(f"| {b} | {lat['mean_ms']:.3f} | {lat['p50_ms']:.3f} | {lat['p95_ms']:.3f} | {lat['p99_ms']:.3f} "
                 f"| {lat['fps']:.0f} | {pw.get('above_idle_w', float('nan')):.2f} "
                 f"| {pw.get('mj_per_inference', float('nan')):.3f} | {diff} | {verdict} |")
    L += ["", f"Idle power: {r['idle']['total_mw'] / 1000:.2f} W (all rails)." if r.get("idle") else ""]
    if r.get("task"):
        t = r["task"]
        L += ["", f"## Task performance, {t['n']} held-out env_default seeds", "",
              "| Engine | Success [95% CI] | Collision | Out of bounds | Timeout | vs TRT FP32 |", "|---|---|---|---|---|---|"]
        for p, s in t["results"].items():
            lo, hi = s["success_ci95"]
            v = t["verdicts"].get(p)
            vs = "reference" if v is None else (f"success {-v['success_drop_pp']:+.1f} pp, collision "
                                                f"{v['collision_rise_pp']:+.1f} pp: {'pass' if v['pass'] else 'FAIL'}")
            L.append(f"| {p} | {s['success_rate']:.1%} [{lo:.1%}, {hi:.1%}] | {s['collision_rate']:.1%} "
                     f"| {s['out_of_bounds_rate']:.1%} | {s['timeout_rate']:.1%} | {vs} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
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
    reference = torch_actions(policy, depth, state)
    fns = make_backends(cfg, policy, out)
    report = {"model": cfg["model"], "system": system_info(), "config": cfg, "backends": {}}

    with TegraStats(bcfg["power_interval_ms"]) as ts:
        ts.idle("idle", bcfg["idle_seconds"])
        report["idle"] = ts.window("idle")
        for name, f in fns.items():
            entry = {}
            # agreement over every recorded observation, one at a time (batch 1, like deployment)
            # (torch CUDA FP32 has no tolerance: it is reported as the GPU reference, with its diff as info)
            acts = np.concatenate([f(depth[i:i + 1], state[i:i + 1]) for i in range(len(depth))])
            tol = cfg["agreement_tolerance"].get(name)
            entry["agreement"] = None if tol is None else agreement_stats(acts, reference, tol)
            if tol is None:
                entry["agreement_max_abs_info"] = float(np.abs(acts - reference).max())
            # latency: cycle through real observations
            n_obs = len(depth)
            for i in range(bcfg["warmup_iters"]):
                f(depth[i % n_obs][None], state[i % n_obs][None])
            times = []
            for i in range(bcfg["iters"]):
                d, s = depth[i % n_obs][None], state[i % n_obs][None]
                t0 = time.perf_counter()
                f(d, s)
                times.append(time.perf_counter() - t0)
            entry["latency"] = latency_stats(times)
            # power under sustained load
            k = [0]

            def step(k=k):
                f(depth[k[0] % n_obs][None], state[k[0] % n_obs][None])
                k[0] += 1
            n_calls = ts.measure(name, step, bcfg["power_seconds"])
            pw = ts.window(name)
            rate = n_calls / bcfg["power_seconds"]
            above = (pw["total_mw"] - report["idle"]["total_mw"]) / 1000 if pw.get("n") else float("nan")
            entry["power"] = {**pw, "calls_per_s": rate, "above_idle_w": above,
                              "mj_per_inference": above / rate * 1000 if rate else float("nan")}
            report["backends"][name] = entry
            lat = entry["latency"]
            print(f"{name:16s} p50 {lat['p50_ms']:.3f} ms  p95 {lat['p95_ms']:.3f} ms  {lat['fps']:.0f} FPS  "
                  f"+{above:.2f} W  agreement "
                  f"{'-' if entry['agreement'] is None else ('pass' if entry['agreement']['pass'] else 'FAIL')}",
                  flush=True)

    if not args.skip_task:
        from envs.config import load_env_config
        from deploy.trt_engine import TrtPolicyFactory
        from eval.rollout import evaluate, summarize

        t = cfg["task"]
        env_cfg = load_env_config(resolve(t["env_config"]))
        seeds = list(seed_range(t["seeds"]))
        results = {}
        for prec in ("fp32", "fp16", "int8"):
            if f"trt_{prec}" not in fns:
                continue
            t0 = time.perf_counter()
            res = evaluate(env_cfg, TrtPolicyFactory((out / f"actor_{prec}.engine").read_bytes()), seeds,
                           n_workers=t["n_workers"])
            s = summarize(res)
            s["success_ci95"] = wilson(sum(r.success for r in res), len(res))
            results[f"trt_{prec}"] = s
            print(f"task trt_{prec}: success {s['success_rate']:.1%} collision {s['collision_rate']:.1%} "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
        verdicts = {p: task_verdict(results["trt_fp32"], s, t["max_success_drop"], t["max_collision_rise"])
                    for p, s in results.items() if p != "trt_fp32"} if "trt_fp32" in results else {}
        report["task"] = {"n": len(seeds), "results": results, "verdicts": verdicts}

    (res_dir / "benchmark.json").write_text(json.dumps(report, indent=2, default=str))
    (res_dir / "benchmark.md").write_text(to_markdown(report))
    print(f"saved {res_dir}/benchmark.json, benchmark.md")


if __name__ == "__main__":
    main()
