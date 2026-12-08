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

Fitting t = overhead + c*work to A and B gives ~157 us fixed synchronous overhead per dispatch.
**The ~110-120 GMAC/s figure is NOT a model estimate:** `conv2d` is a single-core 1x1 design
(one `Worker`), 1x1 convs have low arithmetic intensity, and B has ~10x the bytes of A, so the fit
cannot separate compute from DMA/bandwidth limits. 81 of the model's 140 convs are 3x3 (about 9x
more work per byte).

## Multi-core designs (the realistic throughput)
Workload sizes computed from the example sources (default 32x32 shapes):
- `ml/bottleneck` (4 workers, one column): 1x1 256->64, 3x3 64->64, 1x1 64->256 = 69,632 MAC/px
  = 71.3 MMAC/frame, 699 us per dispatch => ~102 GMAC/s end to end.
- `ml/resnet/layers_conv2_x` (3 bottleneck blocks across columns), PASS on NPU1. Harness reports
  NPU time 316 us (median 312), dispatch overhead 163 us (median 141). With ResNet-50 conv2_x
  shapes (from the example's weight-size definitions) that is ~218 MMAC => **~690 GMAC/s (~1.4 TOPS
  int8)** of kernel time, ~6x the single-core example. At that rate the 2.9 GMAC model is ~4 ms of
  pure NPU time; a real design will land lower (SiLU, requant, 3x3 s2, concat/slice, DMA).

## Host CPU cost while the NPU works (same benchmark, `time.process_time`)
| case | process CPU per dispatch |
|---|---|
| B (600 us kernels), synchronous | ~60 us (8% of one core) |
| B, queued | ~92 us (15% of one core) |
| A (100-195 us kernels), synchronous | ~36 us (18% of one core) |
| A, queued | ~67 us (58% of one core) |

Roughly 35-90 us of host CPU per dispatch regardless of kernel length; queuing lowers wall time but
does not lower CPU time. 140 dispatches/frame => ~5-12 ms of CPU per frame, versus ~47 ms of CPU
time for the model on one CPU thread (the 8-thread run uses more total CPU time for 11.7 ms wall).
So even a naive layer-by-layer design offloads several-fold, and fusion reduces it further.

## Implication (goal: free CPU/GPU for heavier models; latency is secondary)
- Gate = NPU sustains Frigate's frame rate for this model at a small fraction of a core, with
  detections matching the CPU reference. Not "beats 11.7 ms".
- Layer-by-layer *with one host dispatch per layer* is expensive in CPU time (see above) and 22 ms
  synchronous wall time; **fusing into few dispatches is still the target**, and multi-column
  designs make the compute side plausible.
- Whether a single dispatch can sequence many layers/configs: `basic/reconfiguration` demonstrates
  full-ELF dispatches that reconfigure and run several designs from one host submission, but its lit
  test requires **NPU2**; NPU1 support is unverified.

## Open
- NPU1 support for full-ELF multi-configuration dispatch (the `reconfiguration` modes).
- Controlled test for context-switch cost (A/B alternation was inconsistent: 217 us vs 675 us).
- Per-channel requantization and int8 SiLU on AIE2 (OGX research is a reference, not a dependency).
- A fused YOLOv9-s block (3x3 conv + SiLU + requant) vs the CPU reference.
