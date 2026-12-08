# XDNA1 feasibility measurements (Phase 1)

Host: Ryzen 9 7940HS, `RyzenAI-npu1` (aie2, 6x5), stock `amdxdna` (kernel 7.0.14), firmware 1.5.5.391.
Container: Ubuntu 26.04 (XRT 2.21.75, packaged `pyxrt`, Python 3.14) + `mlir_aie 1.4.6.dev116+g0b57a9b`
and `llvm-aie 22.0.0.2026120415` wheels; mlir-aie examples checked out at the wheel's commit (`0b57a9b`).
Dev image: `packaging/xdna1/Containerfile.dev`. Scripts: `tools/xdna1/`.

## Target model
`yolov9-s-v22-best_320.onnx` (sha256 `50a97658a7522187260f4f9f8ab71b0db2eecea23f6111127492b62b524b3bd7`,
dbro/frigate-detector-edgetpu-yolo9 v2.2): 497 nodes, 140 Conv (81x 3x3 s1, 48x 1x1, 5x 3x3 s2, 6 grouped),
134 Sigmoid+Mul pairs (**SiLU, not ReLU6**), ~2.9 GMAC/frame, 20.6 MB fp32 weights.
Input `images` [1,3,320,320] f32; output `output` [1,22,2100].

## CPU baseline (ONNX Runtime 1.32, same host)
| threads | p50 | p95 |
|---|---|---|
| 1 | 47.1 ms | 50.7 ms |
| 4 | 15.4 ms | 18.7 ms |
| 8 | 11.7 ms | 15.5 ms |
| 16 | 20.3 ms | 59.1 ms |

## NPU1 smoke tests (mlir-aie examples, `devicename=npu`)
- `ml/conv2d` int8 1x1, 32x32, 64->64: PASS, avg NPU time 311 us.
- `ml/bottleneck`: PASS, avg NPU time 699 us.

## Dispatch cost (`tools/xdna1/bench_dispatch.py`, conv2d xclbins, 500+ runs)
| case | p50 |
|---|---|
| A = 32x32x64->64 (4.2 MMAC), synchronous relaunch | 192-195 us (min ~155) |
| A, with input+output BO sync | 191-207 us |
| A, 140 runs queued then one wait (per run) | 100.6 us |
| B = 64x64x64->256 (67 MMAC, 16x A), synchronous relaunch | 720 us |
| B, 140 queued (per run) | 604 us |
| A/B alternation, two resident contexts | 217 us (run 1) / 675 us (run 2): **inconsistent, needs a controlled test** |

Fitting t = overhead + c*work to A and B: fixed synchronous overhead ~157 us/dispatch, compute
~35 us per 4.2 MMAC, i.e. ~110-120 GMAC/s (~0.22 TOPS) for this example design. Queuing dependent runs
hides host round-trip latency but not all of the device-side cost (~40-65 us/dispatch).
Caveat: single example kernels; core/column usage of `conv2d` not checked.

## Implication
Layer-by-layer with one dispatch per layer: ~140 x 157 us = 22 ms synchronous, or ~7-9 ms of pure
overhead even when queued, against an 11.7 ms 8-thread CPU median. **Not viable on its own;
fusion into few dispatches (and multi-core/column designs) is required from the start.**
At this example's ~0.11 TMAC/s the whole model would need ~25 ms of compute, so kernel design
(parallelism across the array) matters more than dispatch count alone. The NPU's main win is
likely CPU offload, not latency, unless a well-parallelized design is reached.

## Open
- Controlled test for context-switch cost (alternating resident designs).
- Cores/columns used by the example designs; achievable parallel throughput on NPU1.
- Per-channel requantization and int8 SiLU on AIE2 (OGX research is a reference, not a dependency).
