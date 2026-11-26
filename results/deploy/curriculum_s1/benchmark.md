# Deployment benchmark (2026-11-26T11:20)

Model `runs/curriculum_s1/final_model.zip` (commit `3f49910`). NV Power Mode: MAXN; clocks locked: **True** (CPU True, GPU True at 1300.5 MHz; EMC not checked). TensorRT 10.3.0, torch 2.11.0, onnxruntime 1.23.2.

## Engines

Compute layers (convolutions, GEMMs) by kernel precision, read from the TensorRT kernel names.

| Engine | Size KiB | Build s | Compute layers by precision | INT8 calibration |
|---|---|---|---|---|
| fp32 | 957 | 8.5 | {'fp32': 9} | – |
| fp16 | 733 | 27.2 | {'fp16': 9} | – |
| int8 | 413 | 29.2 | {'int8': 9} | 2176 observations, seeds 1010000..1010063 |

## Latency (batch 1, one control-loop decision)

Inference = host->device copy + network + device->host copy. Loop = preprocess + inference + clip. FPS = 1 / mean loop time.

| Backend | Inference mean / p50 / p95 / p99 ms | Loop mean / p50 / p95 / p99 ms | Pre + post mean ms | FPS | Power W (total) | Above idle W | mJ / decision (total / above idle) | Max temp C |
|---|---|---|---|---|---|---|---|---|
| torch_cuda_fp32 | 3.039 / 2.686 / 5.417 / 6.523 | 3.074 / 2.718 / 5.451 / 6.562 | 0.034 | 325 | 19.11 | 1.65 | 59.73 / 5.162 | 54.2 |
| ort_cpu_fp32 | 0.250 / 0.247 / 0.268 / 0.280 | 0.268 / 0.264 / 0.291 / 0.306 | 0.018 | 3734 | 19.13 | 1.68 | 5.09 / 0.446 | 54.9 |
| trt_fp32 | 1.148 / 0.402 / 5.656 / 5.874 | 1.176 / 0.427 / 5.697 / 5.922 | 0.028 | 850 | 19.48 | 2.02 | 23.91 / 2.482 | 54.2 |
| trt_fp16 | 1.221 / 0.417 / 6.108 / 6.294 | 1.248 / 0.442 / 6.141 / 6.328 | 0.027 | 801 | 18.88 | 1.42 | 24.36 / 1.834 | 54.2 |
| trt_int8 | 1.198 / 0.452 / 6.100 / 6.370 | 1.227 / 0.479 / 6.143 / 6.411 | 0.029 | 815 | 18.39 | 0.93 | 18.33 / 0.929 | 54.2 |

Idle: 17.46 W (sum of VDD_GPU_SOC + VDD_CPU_CV + VIN_SYS_5V0). Temperatures at the end: {'cpu': 53.093, 'soc2': 49.406, 'soc0': 50.156, 'gpu': 49.031, 'tj': 53.312, 'soc1': 50.343}.

## Action agreement vs PyTorch FP32 (CPU)

2218 recorded observations (agreement seeds, disjoint from training, selection, held-out and calibration seeds), batch 1, clipped actions.

| Backend | Max abs | p99 abs | Mean abs | Tolerance | Result |
|---|---|---|---|---|---|
| torch_cuda_fp32 | 6.56e-07 | 3.28e-07 | 4.42e-08 | – | info |
| ort_cpu_fp32 | 7.75e-07 | 3.18e-07 | 4.31e-08 | 0.0001 | pass |
| trt_fp32 | 5.36e-07 | 2.98e-07 | 3.78e-08 | 0.001 | pass |
| trt_fp16 | 5.56e-03 | 2.48e-03 | 3.75e-04 | 0.02 | pass |
| trt_int8 | 1.43e+00 | 9.32e-01 | 1.54e-01 | 0.1 | FAIL |

## Task performance, 500 held-out env_default seeds

| Engine | Success [95% CI] | Collision [95% CI] | Out of bounds | Timeout | vs TRT FP32 | Same outcome as TRT FP32 |
|---|---|---|---|---|---|---|
| trt_fp32 | 94.6% [92.3%, 96.3%] | 5.0% [3.4%, 7.3%] | 0.2% | 0.2% | reference | – |
| trt_fp16 | 94.8% [92.5%, 96.4%] | 5.2% [3.6%, 7.5%] | 0.0% | 0.0% | success +0.2 pp, collision +0.2 pp: pass | 484/500 (392 same steps) |
| trt_int8 | 75.0% [71.0%, 78.6%] | 10.6% [8.2%, 13.6%] | 8.6% | 5.8% | success -19.6 pp, collision +5.6 pp: FAIL | 366/500 (0 same steps) |

TensorRT FP32 vs the final_eval run of the same checkpoint (onnxruntime CPU FP32, `results/final_eval/curriculum_s1/env_default/episodes.csv`): same outcome on 497/500 seeds, same outcome and step count on 485/500.
