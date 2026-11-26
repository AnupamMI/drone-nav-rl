# Deployment benchmark (2026-11-26T11:33)

Model `runs/curriculum_s0/final_model.zip` (commit `3f49910`). NV Power Mode: MAXN; clocks locked: **True** (CPU True, GPU True at 1300.5 MHz; EMC not checked). TensorRT 10.3.0, torch 2.11.0, onnxruntime 1.23.2.

## Engines

Compute layers (convolutions, GEMMs) by kernel precision, read from the TensorRT kernel names.

| Engine | Size KiB | Build s | Compute layers by precision | INT8 calibration |
|---|---|---|---|---|
| fp32 | 934 | 8.5 | {'fp32': 9} | – |
| fp16 | 736 | 26.9 | {'fp16': 9} | – |
| int8 | 424 | 30.9 | {'int8': 9} | 2304 observations, seeds 10000..10063 |


## Action agreement vs PyTorch FP32 (CPU)

2399 recorded observations (agreement seeds, disjoint from training, selection, held-out and calibration seeds), batch 1, clipped actions.

| Backend | Max abs | p99 abs | Mean abs | Tolerance | Result |
|---|---|---|---|---|---|
| torch_cuda_fp32 | 6.56e-07 | 3.58e-07 | 6.41e-08 | – | info |
| ort_cpu_fp32 | 1.01e-06 | 4.77e-07 | 7.29e-08 | 0.0001 | pass |
| trt_fp32 | 5.96e-07 | 3.28e-07 | 5.52e-08 | 0.001 | pass |
| trt_fp16 | 5.70e-03 | 3.11e-03 | 4.82e-04 | 0.02 | pass |
| trt_int8 | 2.00e+00 | 1.31e+00 | 2.84e-01 | 0.1 | FAIL |

## Task performance, 500 held-out env_default seeds

| Engine | Success [95% CI] | Collision [95% CI] | Out of bounds | Timeout | vs TRT FP32 | Same outcome as TRT FP32 |
|---|---|---|---|---|---|---|
| trt_fp32 | 93.6% [91.1%, 95.4%] | 6.2% [4.4%, 8.7%] | 0.2% | 0.0% | reference | – |
| trt_fp16 | 95.8% [93.7%, 97.2%] | 4.0% [2.6%, 6.1%] | 0.2% | 0.0% | success +2.2 pp, collision -2.2 pp: pass | 467/500 (180 same steps) |
| trt_int8 | 82.2% [78.6%, 85.3%] | 6.6% [4.7%, 9.1%] | 11.0% | 0.2% | success -11.4 pp, collision +0.4 pp: FAIL | 386/500 (9 same steps) |

TensorRT FP32 vs the final_eval run of the same checkpoint (onnxruntime CPU FP32, `results/final_eval/curriculum_s0/env_default/episodes.csv`): same outcome on 486/500 seeds, same outcome and step count on 402/500.
