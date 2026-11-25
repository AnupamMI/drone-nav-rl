"""Load and check configs/deploy.yaml (seed-set disjointness, tolerances, backends)."""
from __future__ import annotations

from pathlib import Path

import yaml

from envs.config import REPO_ROOT

DEFAULT_DEPLOY_CONFIG = REPO_ROOT / "configs" / "deploy.yaml"
PRECISIONS = ("fp32", "fp16", "int8")
BACKENDS = ("torch_cuda_fp32", "ort_cpu_fp32", "trt_fp32", "trt_fp16", "trt_int8")
# Seed ranges reserved elsewhere: [start, end) and who owns them
RESERVED = {
    "training": (0, 1_000_000_000),
    "selection": (1_000_000_000, 1_000_000_100),
    "heldout": (1_000_001_000, 1_000_001_500),
}


def resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def seed_range(s: dict) -> range:
    return range(s["start"], s["start"] + s["count"])


def _overlaps(a: range, b: tuple[int, int]) -> bool:
    return a.start < b[1] and b[0] < a.stop


def load_deploy_config(path: str | Path | None = None) -> dict:
    cfg = yaml.safe_load(Path(path or DEFAULT_DEPLOY_CONFIG).read_text())
    rec = cfg["record"]
    cal, agr = seed_range(rec["calibration"]), seed_range(rec["agreement"])
    for name, r in (("calibration", cal), ("agreement", agr)):
        for owner, span in RESERVED.items():
            if _overlaps(r, span):
                raise ValueError(f"record.{name} seeds overlap the {owner} seeds {span}")
    if _overlaps(cal, (agr.start, agr.stop)):
        raise ValueError("record.calibration and record.agreement seeds overlap")
    task = seed_range(cfg["task"]["seeds"])
    if (task.start, task.stop) != RESERVED["heldout"]:
        raise ValueError("task.seeds must be exactly the held-out seed set")
    bad = set(cfg["benchmark"]["backends"]) - set(BACKENDS)
    if bad:
        raise ValueError(f"unknown backends {sorted(bad)}; known: {BACKENDS}")
    tol = cfg["agreement_tolerance"]
    missing = {b for b in cfg["benchmark"]["backends"] if b != "torch_cuda_fp32"} - set(tol)
    if missing:
        raise ValueError(f"agreement_tolerance missing for {sorted(missing)}")
    e = cfg["engine"]
    if not 1 <= e["opt_batch"] <= e["max_batch"]:
        raise ValueError("engine: need 1 <= opt_batch <= max_batch")
    return cfg
