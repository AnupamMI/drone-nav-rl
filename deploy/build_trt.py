"""Build TensorRT engines (FP32, FP16, INT8) from the exported actor ONNX.

    python -m deploy.build_trt [--config configs/deploy.yaml] [--precisions fp32,fp16,int8]

Needs ``<out_dir>/actor.onnx`` (deploy.export_onnx) and, for INT8,
``<out_dir>/obs_calibration.npz`` (deploy.record_obs). Writes
``<out_dir>/actor_<precision>.engine`` and ``<out_dir>/engines.json`` (TensorRT
version, build time, engine size, calibration sample count, per-layer info).
Engines are specific to this GPU and TensorRT version and are not committed.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from deploy.config import PRECISIONS, load_deploy_config, resolve


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--precisions", default=",".join(PRECISIONS))
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_deploy_config(args.config)
    precisions = args.precisions.split(",")
    if bad := set(precisions) - set(PRECISIONS):
        raise SystemExit(f"unknown precisions {sorted(bad)}")
    out = resolve(cfg["out_dir"])
    onnx_path = out / "actor.onnx"
    if not onnx_path.exists():
        raise SystemExit(f"{onnx_path} missing; run python -m deploy.export_onnx first")
    onnx_bytes = onnx_path.read_bytes()
    shapes = json.loads((out / "actor_onnx.json").read_text())["inputs"]
    depth_shape, state_shape = (tuple(v) for v in shapes.values())

    from deploy.trt_engine import build_engine, layer_precisions, precision_counts

    e = cfg["engine"]
    calib = None
    if "int8" in precisions:
        calib_file = out / "obs_calibration.npz"
        if not calib_file.exists():
            raise SystemExit(f"{calib_file} missing; run python -m deploy.record_obs first")
        z = np.load(calib_file)
        calib = (z["depth"], z["state"])

    report_path = out / "engines.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    for prec in precisions:
        t0 = time.perf_counter()
        engine, info = build_engine(
            onnx_bytes, prec, depth_shape=depth_shape, state_shape=state_shape,
            opt_batch=e["opt_batch"], max_batch=e["max_batch"], workspace_mb=e["workspace_mb"],
            calib=calib if prec == "int8" else None, calib_batch=e["int8_calib_batch"],
            int8_fp16_fallback=e["int8_fp16_fallback"], allow_tf32=e["allow_tf32"],
            int8_force_layers=e["int8_force_layers"],
            calib_cache=out / "int8_calibration.cache" if prec == "int8" else None, verbose=args.verbose)
        path = out / f"actor_{prec}.engine"
        path.write_bytes(engine)
        layers = layer_precisions(engine)
        info.update(path=str(path), build_s=round(time.perf_counter() - t0, 1),
                    layer_precision_counts=precision_counts(layers), layers=layers)
        if prec == "int8":
            info["calibration_seeds"] = cfg["record"]["calibration"]
        report[prec] = info
        print(f"{prec}: {info['engine_bytes'] / 1024:.0f} KiB in {info['build_s']} s, compute layers by kernel "
              f"precision {info['layer_precision_counts']} -> {path}"
              + (f" (calibrated on {info['calibration_samples']} observations)" if prec == "int8" else ""),
              flush=True)
    report_path.write_text(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
