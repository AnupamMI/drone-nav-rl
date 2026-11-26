"""Deployment code: config checks, tegrastats parsing, calibration batching, statistics.

GPU tests that build real TensorRT engines are skipped unless DRONENAV_TRT_TESTS=1
(they must not run while training is using the GPU)."""
import os

import numpy as np
import pytest
import yaml

from deploy.benchmark import agreement_stats, clock_info, latency_stats, outcome_diff, task_verdict, wilson
from deploy.config import load_deploy_config
from deploy.power import parse_line, summarize
from deploy.record_obs import cap, subsample
from deploy.trt_engine import calibration_batches

# captured on this Orin (MAXN) with tegrastats --interval 1000
TEGRA_LINE = ("11-25-2026 15:43:05 RAM 12396/62841MB (lfb 106x4MB) SWAP 0/31420MB (cached 0MB) "
              "CPU [23%@2201,100%@2201,100%@2201,100%@2201,26%@2201,100%@2201,100%@2201,100%@2201,50%@2201,"
              "100%@2201,48%@2201,100%@2201] GR3D_FREQ 69% cpu@55.937C soc2@49.406C soc0@49.5C gpu@48.5C "
              "tj@55.937C soc1@49.75C VDD_GPU_SOC 6740mW/6740mW VDD_CPU_CV 12692mW/12692mW "
              "VIN_SYS_5V0 6440mW/6440mW")
RUN_TRT = os.environ.get("DRONENAV_TRT_TESTS") == "1"


def test_deploy_config_loads_and_seed_sets_are_disjoint():
    cfg = load_deploy_config()
    assert cfg["model"] == "runs/curriculum_s1/final_model.zip"
    assert cfg["task"]["seeds"] == {"start": 1_000_001_000, "count": 500}
    # calibration = seed-1 training seeds (base 1e6 + worker + 8k), k = 1250..1257
    assert cfg["record"]["calibration"] == {"start": 1_010_000, "count": 64}


def test_deploy_s0_config_extends_the_default():
    s0, s1 = load_deploy_config("configs/deploy_s0.yaml"), load_deploy_config()
    assert s0["model"] == "runs/curriculum_s0/final_model.zip" and s0["out_dir"].endswith("curriculum_s0")
    assert s0["record"]["calibration"] == {"start": 10_000, "count": 64}
    assert s0["record"]["agreement"] == s1["record"]["agreement"] and s0["engine"] == s1["engine"]
    assert s0["task"]["reference_episodes"]["policy"] == "ppo_curriculum_final"
    assert s0["task"]["max_success_drop"] == s1["task"]["max_success_drop"]


@pytest.mark.parametrize("patch,match", [
    ({"record": {"calibration": {"start": 1_000_001_100, "count": 10}}}, "never heldout"),
    ({"record": {"calibration": {"start": 1_000_003_000, "count": 10}}}, "never heldout"),   # unreserved range
    ({"record": {"calibration": {"start": 1_000_000_095, "count": 10}}}, "never heldout"),   # straddles selection
    ({"record": {"calibration": {"start": 999_999_990, "count": 20}}}, "never heldout"),     # straddles training
    ({"record": {"agreement": {"start": 5, "count": 10}}}, "training"),
    ({"record": {"agreement": {"start": 1_000_001_400, "count": 200}}}, "heldout"),
    ({"record": {"agreement": {"start": 1_000_000_050, "count": 10}}}, "selection"),
    ({"task": {"seeds": {"start": 1_000_000_000, "count": 100}}}, "held-out"),
    ({"benchmark": {"backends": ["trt_int4"]}}, "unknown backends"),
])
def test_deploy_config_rejects(tmp_path, patch, match):
    from deploy.config import DEFAULT_DEPLOY_CONFIG
    from envs.config import deep_merge

    cfg = deep_merge(yaml.safe_load(DEFAULT_DEPLOY_CONFIG.read_text()), patch)
    p = tmp_path / "d.yaml"
    p.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match=match):
        load_deploy_config(p)


def test_parse_tegrastats_line():
    s = parse_line(TEGRA_LINE)
    assert s["rails_mw"] == {"VDD_GPU_SOC": 6740, "VDD_CPU_CV": 12692, "VIN_SYS_5V0": 6440}
    assert s["gpu_util"] == 69
    assert s["temps_c"]["tj"] == pytest.approx(55.937) and "CPU" not in s["temps_c"]
    agg = summarize([s, parse_line(TEGRA_LINE.replace("6740mW/6740mW", "7740mW/7000mW"))])
    assert agg["rails_mw"]["VDD_GPU_SOC"] == 7240 and agg["total_mw"] == 7240 + 12692 + 6440
    assert summarize([]) == {"n": 0}


def test_calibration_batches_and_obs_subsampling():
    d, s = np.arange(10)[:, None, None, None] * np.ones((10, 1, 2, 2)), np.arange(10)[:, None] * np.ones((10, 7))
    batches = list(calibration_batches(d, s, 4))
    assert len(batches) == 2 and [b[1][0, 0] for b in batches] == [0, 4]  # trailing 2 dropped, order kept
    with pytest.raises(ValueError):
        list(calibration_batches(d[:3], s[:3], 4))
    assert subsample(10, 4) == [0, 4, 8]
    arrays = {"a": np.arange(100), "b": np.arange(100) * 2}
    c = cap(arrays, 10)
    assert len(c["a"]) == 10 and np.all(c["b"] == 2 * c["a"]) and np.all(np.diff(c["a"]) > 0)
    assert cap(arrays, 1000) is arrays


def test_benchmark_statistics():
    lat = latency_stats([0.001] * 99 + [0.011])
    assert lat["p50_ms"] == pytest.approx(1.0) and lat["max_ms"] == pytest.approx(11.0)
    assert lat["fps"] == pytest.approx(1000 / 1.1)
    ref = np.zeros((5, 4))
    ok = agreement_stats(ref + 0.005, ref, 0.01)
    bad = agreement_stats(ref + np.array([0, 0, 0, 0.05]), ref, 0.01)
    assert ok["pass"] and not bad["pass"] and bad["max_abs"] == pytest.approx(0.05)
    fp32 = {"success_rate": 0.936, "collision_rate": 0.062}
    assert task_verdict(fp32, {"success_rate": 0.930, "collision_rate": 0.066}, 1.0, 1.0)["pass"]
    v = task_verdict(fp32, {"success_rate": 0.920, "collision_rate": 0.062}, 1.0, 1.0)
    assert not v["pass"] and v["success_drop_pp"] == pytest.approx(1.6)
    lo, hi = wilson(468, 500)  # curriculum_s0 final, held-out default
    assert (round(lo, 4), round(hi, 4)) == (0.911, 0.9543)


@pytest.fixture(scope="module")
def tiny_policy():
    from agents.config import load_train_config
    from agents.policy import make_policy_kwargs
    from envs.nav_env import DroneNavEnv
    from stable_baselines3 import PPO

    env = DroneNavEnv()
    try:
        yield PPO("MultiInputPolicy", env, device="cpu", policy_kwargs=make_policy_kwargs(load_train_config().policy)).policy
    finally:
        env.close()


@pytest.mark.skipif(not RUN_TRT, reason="builds TensorRT engines on the GPU; set DRONENAV_TRT_TESTS=1")
@pytest.mark.parametrize("precision,tol", [("fp32", 1e-3), ("fp16", 2e-2), ("int8", 2e-1)])
def test_trt_engine_matches_torch(tiny_policy, precision, tol):
    from agents.policy import actor_onnx_bytes
    from deploy.export_onnx import random_obs, torch_actions
    from deploy.trt_engine import TrtActor, build_engine

    d_shape = tiny_policy.observation_space["depth"].shape
    s_shape = tiny_policy.observation_space["state"].shape
    calib = random_obs(tiny_policy, 128, seed=1)
    engine, info = build_engine(actor_onnx_bytes(tiny_policy), precision, depth_shape=d_shape, state_shape=s_shape,
                                calib=calib if precision == "int8" else None, calib_batch=64)
    assert info["precision"] == precision and info["engine_bytes"] > 0
    depth, state = random_obs(tiny_policy, 16, seed=2)
    actor = TrtActor(engine, max_batch=8)
    batch1 = np.concatenate([actor(depth[i:i + 1], state[i:i + 1]) for i in range(16)])
    batch8 = np.concatenate([actor(depth[i:i + 8], state[i:i + 8]) for i in (0, 8)])
    ref = torch_actions(tiny_policy, depth, state)
    assert np.abs(batch1 - ref).max() <= tol
    assert np.abs(batch8 - batch1).max() <= tol
    from deploy.trt_engine import layer_precisions, precision_counts
    counts = precision_counts(layer_precisions(engine))
    assert counts.get(precision, 0) > 0 and "tf32" not in counts  # really runs the requested precision
    with pytest.raises(ValueError, match="outside engine profile"):
        actor(np.zeros((9, *d_shape), np.float32), np.zeros((9, *s_shape), np.float32))


def test_calibration_may_use_selection_seeds(tmp_path):
    from deploy.config import DEFAULT_DEPLOY_CONFIG
    from envs.config import deep_merge

    cfg = deep_merge(yaml.safe_load(DEFAULT_DEPLOY_CONFIG.read_text()),
                     {"record": {"calibration": {"start": 1_000_000_000, "count": 100}}})
    p = tmp_path / "d.yaml"
    p.write_text(yaml.safe_dump(cfg))
    assert load_deploy_config(p)["record"]["calibration"]["count"] == 100


def test_outcome_diff_and_clock_info():
    a = {1: ("success", 100), 2: ("collision", 40), 3: ("success", 90)}
    b = {1: ("success", 100), 2: ("success", 120), 3: ("success", 91), 4: ("timeout", 400)}
    d = outcome_diff(a, b)
    assert (d["n"], d["same_reason"], d["same_reason_and_steps"]) == (3, 2, 1)
    assert d["changed"] == [{"seed": 2, "a": ["collision", 40], "b": ["success", 120]}]
    c = clock_info()  # reads sysfs only
    assert set(c) >= {"cpu", "gpu", "cpu_locked", "gpu_locked", "clocks_locked"}


@pytest.mark.parametrize("tactic,prec", [  # real kernel names from this Orin's engines (TensorRT 10.3)
    ("sm80_xmma_fprop_implicit_gemm_indexed_wo_smem_i8i8_i8i32_f32_nhwckrsc_nhwc_tilesize128x16x64", "int8"),
    ("sm80_xmma_fprop_implicit_gemm_interleaved_i8f16_i8i32_f32_nchw_vect_c_32kcrs", "int8"),
    ("sm70_xmma_fprop_conv1x1_i8f32_f32_f32_nchw_vect_c_4kcrs_vect_c_4_nchw_simt_small_batch", "int8"),
    ("ampere_int8x4_icudnn_int8x4_128x64_relu_interior_c32_nn_v1", "int8"),
    ("sm80_xmma_fprop_implicit_gemm_indexed_wo_smem_f16f16_f16f16_f16_nhwckrsc_nhwc", "fp16"),
    ("sm80_xmma_gemm_f16f16_f16f32_f32_nn_n_tilesize32x32x64_stage6", "fp16"),
    ("sm80_xmma_fprop_implicit_gemm_indexed_wo_smem_f32f32_tf32f32_f32_nhwckrsc_nhwc", "tf32"),
    ("sm80_xmma_fprop_implicit_gemm_f32f32_f32f32_f32_nchwkcrs_nchw_tilesize32x32x8", "fp32"),
    ("ampere_sgemm_32x32_sliced1x4_relu_nn_v1", "fp32"),
])
def test_kernel_precision_from_tactic_name(tactic, prec):
    from deploy.trt_engine import kernel_precision, precision_counts

    assert kernel_precision(tactic) == prec
    layers = [{"LayerType": "CaskConvolution", "TacticName": tactic}, {"LayerType": "kgen", "TacticName": "__myl_Tan"},
              {"LayerType": "gemm", "TacticName": tactic}, {"LayerType": "Reformat", "TacticName": ""}]
    n_gemm_like = 1 + ("gemm" in tactic or "conv" in tactic)  # Myelin 'gemm' rows count only for gemm/conv kernels
    assert precision_counts(layers) == {prec: n_gemm_like}
