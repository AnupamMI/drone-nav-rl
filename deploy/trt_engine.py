"""TensorRT 10 engine build (FP32 / FP16 / INT8) and inference for the actor ONNX graph.

Device memory is handled with torch CUDA tensors (no pycuda / cuda-python needed):
TensorRT only sees raw device pointers and a CUDA stream handle.

INT8 uses post-training calibration (IInt8EntropyCalibrator2) on observations
recorded from real episodes (deploy/record_obs.py), never on held-out seeds.
TensorRT 10 marks implicit-quantization calibrators deprecated but still supports
them; the build log will say so.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from agents.policy import ONNX_INPUT_NAMES, ONNX_OUTPUT_NAMES


def _trt():
    import tensorrt as trt
    return trt


def make_logger(verbose: bool = False):
    trt = _trt()
    return trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)


def calibration_batches(depth: np.ndarray, state: np.ndarray, batch: int):
    """Yield full ``(depth, state)`` batches in order; a trailing partial batch is dropped
    (the calibrator's batch size is fixed). Pure numpy, so it is unit-testable."""
    n = (len(depth) // batch) * batch
    if n == 0:
        raise ValueError(f"need at least {batch} calibration samples, got {len(depth)}")
    for i in range(0, n, batch):
        yield depth[i:i + batch], state[i:i + batch]


def make_calibrator(depth: np.ndarray, state: np.ndarray, batch: int, cache_path: Path | None):
    """Build an IInt8EntropyCalibrator2 over recorded observations (device buffers via torch)."""
    import torch
    trt = _trt()

    class _Calibrator(trt.IInt8EntropyCalibrator2):
        def __init__(self):
            super().__init__()
            self.batches = calibration_batches(depth, state, batch)
            self.d = torch.empty((batch, *depth.shape[1:]), dtype=torch.float32, device="cuda")
            self.s = torch.empty((batch, *state.shape[1:]), dtype=torch.float32, device="cuda")
            self.n_batches = 0

        def get_batch_size(self):
            return batch

        def get_batch(self, names):
            try:
                d, s = next(self.batches)
            except StopIteration:
                return None
            self.d.copy_(torch.from_numpy(np.ascontiguousarray(d)))
            self.s.copy_(torch.from_numpy(np.ascontiguousarray(s)))
            torch.cuda.synchronize()
            self.n_batches += 1
            ptrs = {ONNX_INPUT_NAMES[0]: self.d.data_ptr(), ONNX_INPUT_NAMES[1]: self.s.data_ptr()}
            return [ptrs[n] for n in names]

        def read_calibration_cache(self):
            # Never reuse a stale cache silently: only read one written by this exact build call.
            return None

        def write_calibration_cache(self, cache):
            if cache_path is not None:
                Path(cache_path).write_bytes(bytes(cache))

    return _Calibrator()


def build_engine(onnx_bytes: bytes, precision: str, *, depth_shape: tuple, state_shape: tuple,
                 opt_batch: int = 1, max_batch: int = 8, workspace_mb: int = 512,
                 calib: tuple[np.ndarray, np.ndarray] | None = None, calib_batch: int = 64,
                 int8_fp16_fallback: bool = True, calib_cache: Path | None = None,
                 verbose: bool = False) -> tuple[bytes, dict]:
    """Return ``(serialized_engine, build_info)``. ``depth_shape``/``state_shape`` exclude batch."""
    trt = _trt()
    if precision not in ("fp32", "fp16", "int8"):
        raise ValueError(precision)
    logger = make_logger(verbose)
    builder = trt.Builder(logger)
    network = builder.create_network(0)  # explicit batch is the only mode in TensorRT 10
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_bytes):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("ONNX parse failed:\n" + "\n".join(errs))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb << 20)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED  # per-layer precision in the inspector
    profile = builder.create_optimization_profile()
    for name, shape in zip(ONNX_INPUT_NAMES, (depth_shape, state_shape)):
        profile.set_shape(name, (1, *shape), (opt_batch, *shape), (max_batch, *shape))
    config.add_optimization_profile(profile)

    calibrator = None
    if precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    elif precision == "int8":
        if calib is None:
            raise ValueError("INT8 needs calibration observations")
        if not builder.platform_has_fast_int8:
            raise RuntimeError("this GPU reports no fast INT8 support")
        config.set_flag(trt.BuilderFlag.INT8)
        if int8_fp16_fallback:
            config.set_flag(trt.BuilderFlag.FP16)
        calibrator = make_calibrator(calib[0], calib[1], calib_batch, calib_cache)
        config.int8_calibrator = calibrator
        # calibration runs at a fixed batch: give it its own static profile
        cprof = builder.create_optimization_profile()
        for name, shape in zip(ONNX_INPUT_NAMES, (depth_shape, state_shape)):
            cprof.set_shape(name, (calib_batch, *shape), (calib_batch, *shape), (calib_batch, *shape))
        config.set_calibration_profile(cprof)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT build failed for {precision}")
    info = {"precision": precision, "tensorrt": trt.__version__, "opt_batch": opt_batch,
            "max_batch": max_batch, "workspace_mb": workspace_mb,
            "int8_fp16_fallback": bool(int8_fp16_fallback) if precision == "int8" else None,
            "calibration_samples": None if calibrator is None else calibrator.n_batches * calib_batch,
            "engine_bytes": serialized.nbytes}
    return bytes(serialized), info


def layer_precisions(engine_bytes: bytes) -> list[dict]:
    """Per-layer info from the engine inspector (precision actually chosen per layer).

    build_engine sets ProfilingVerbosity.DETAILED, so each layer carries its chosen
    precision / tactic."""
    trt = _trt()
    engine = trt.Runtime(make_logger()).deserialize_cuda_engine(engine_bytes)
    insp = engine.create_engine_inspector()
    raw = insp.get_engine_information(trt.LayerInformationFormat.JSON)
    try:
        layers = json.loads(raw).get("Layers", [])
    except json.JSONDecodeError:
        return [{"raw": raw}]
    return [x if isinstance(x, dict) else {"name": x} for x in layers]


def precision_counts(layers: list[dict]) -> dict:
    """How many engine layers compute in each precision (from their output tensors' format)."""
    from collections import Counter

    c = Counter()
    for x in layers:
        outs = x.get("Outputs") or []
        fmt = (outs[0].get("Format/Datatype", "") if outs and isinstance(outs[0], dict) else "") or "unknown"
        c["int8" if "Int8" in fmt else "fp16" if "Half" in fmt else "fp32" if "Float" in fmt else fmt] += 1
    return dict(c)


class TrtActor:
    """Run an actor engine: ``act(depth, state) -> clipped actions`` (numpy in, numpy out).

    Inputs are copied host->device, the engine runs on its own CUDA stream, and the
    output is copied back and synchronised, i.e. the latency a control loop sees.
    """

    def __init__(self, engine_bytes: bytes, max_batch: int = 8):
        import torch
        trt = _trt()
        self.torch = torch
        self.runtime = trt.Runtime(make_logger())
        self.engine = self.runtime.deserialize_cuda_engine(engine_bytes)
        if self.engine is None:
            raise RuntimeError("could not deserialize engine (built for another TensorRT / GPU?)")
        self.ctx = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.max_batch = max_batch
        self._buf: dict[int, dict] = {}

    def _buffers(self, b: int, depth_shape, state_shape, act_dim):
        if b not in self._buf:
            t = self.torch
            self._buf[b] = {
                ONNX_INPUT_NAMES[0]: t.empty((b, *depth_shape), dtype=t.float32, device="cuda"),
                ONNX_INPUT_NAMES[1]: t.empty((b, *state_shape), dtype=t.float32, device="cuda"),
                ONNX_OUTPUT_NAMES[0]: t.empty((b, act_dim), dtype=t.float32, device="cuda"),
            }
        return self._buf[b]

    def __call__(self, depth: np.ndarray, state: np.ndarray, clip: bool = True) -> np.ndarray:
        t = self.torch
        b = depth.shape[0]
        if not 1 <= b <= self.max_batch:
            raise ValueError(f"batch {b} outside engine profile [1, {self.max_batch}]")
        act_dim = self.engine.get_tensor_shape(ONNX_OUTPUT_NAMES[0])[-1]
        buf = self._buffers(b, depth.shape[1:], state.shape[1:], act_dim)
        with t.cuda.stream(self.stream):
            buf[ONNX_INPUT_NAMES[0]].copy_(t.from_numpy(np.ascontiguousarray(depth, dtype=np.float32)),
                                          non_blocking=False)
            buf[ONNX_INPUT_NAMES[1]].copy_(t.from_numpy(np.ascontiguousarray(state, dtype=np.float32)),
                                          non_blocking=False)
            self.ctx.set_input_shape(ONNX_INPUT_NAMES[0], tuple(buf[ONNX_INPUT_NAMES[0]].shape))
            self.ctx.set_input_shape(ONNX_INPUT_NAMES[1], tuple(buf[ONNX_INPUT_NAMES[1]].shape))
            for name, tensor in buf.items():
                self.ctx.set_tensor_address(name, tensor.data_ptr())
            if not self.ctx.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("TensorRT execution failed")
            out = buf[ONNX_OUTPUT_NAMES[0]].cpu().numpy()  # synchronises the stream
        return np.clip(out, -1.0, 1.0) if clip else out


class TrtPolicyFactory:
    """Picklable eval-worker factory (eval/rollout.py): builds a TrtActor in the worker."""

    def __init__(self, engine_bytes: bytes):
        self.engine_bytes = engine_bytes

    def __call__(self, env):
        actor = TrtActor(self.engine_bytes, max_batch=1)

        def act(obs):
            return actor(obs["depth"][None], obs["state"][None])[0]
        return act
