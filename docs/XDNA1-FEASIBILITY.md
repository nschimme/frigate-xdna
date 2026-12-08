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

## Host CPU cost while the NPU works (same benchmark, `time.process_time`; Python process only)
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

Caveat: this counts only the Python process. Reading amdxdna kernel-worker threads from `/proc`
returned 0 (not credible; workqueue threads are shared/renamed) and a system-wide `/proc/stat` delta
was swamped by ~4-5 CPU-s/s of unrelated host load. A later 20,000-dispatch run gave 33 us
(synchronous), 70 us (queued, 100 us kernels) and 108 us (queued, 600 us kernels) of Python CPU per
dispatch; kernel-side cost is **unmeasured**. A native (C++) submitter would likely cost less.

## Numerics: int8 PTQ fails on this SiLU model, bf16 works (CPU-only emulation)
`tools/xdna1/emulate_int8.py`: fake-quant (QuantizeLinear/DequantizeLinear and bf16 Cast) inserted in
the ONNX graph, run on ORT CPU. Quantization points: model input, every Conv output, every SiLU
output, Add/Concat outside the detect head; detect-head decode (`/model.29/` Add/Concat) and the
DFL conv stay float. Calibration: 6 COCO val images; evaluation: 6 *different* images; comparison
against the fp32 model's own detections (score >= 0.6, same class, IoU > 0.5), **not ground truth**.
Only 12 reference detections, so treat as a go/no-go signal, not an accuracy figure.

Metric (revised): for each of the 12 reference detections (score >= 0.6) the best same-class IoU and
score delta among test detections with score >= 0.3. This avoids threshold-flip artifacts.

| weights | activations | model input | refs with IoU>0.5 | mean IoU | mean/max abs score delta |
|---|---|---|---|---|---|
| per-channel int8 | float | float / signed 7-bit / uint8 1/255 | 12/12 | 0.988 | 0.009 / 0.021 |
| per-channel int8 | int8, float scale | float | **6/12** | 0.490 | 0.544 / 1.000 |
| per-channel int8 | int8, float scale | uint8 1/255 | 6/12 | 0.486 | 0.558 |
| per-channel int8 | int8, pow2 scale | uint8 1/255 | 5/12 | 0.406 | 0.586 |
| bf16 | bf16 | float / signed 7-bit / uint8 | 12/12 | **0.997** | 0.002 / 0.008 |

- An earlier version of this table was confounded: the failing int8 runs also quantized the model
  input to signed 2^-7 (7 bits). The ablation above shows input quantization has no effect, so the
  int8-activation loss is real, though less severe than first reported (6/12, not 3/12).
- Per-channel int8 *weights* are fine; the loss comes from int8 *activations*: no single tensor is
  responsible (median single-point box error 0.009 px, summing to ~6 px over ~320 points).
  Per-tensor activation scales with simple percentile calibration are not enough; per-channel
  activation scales, mixed precision (keep sensitive layers in bf16), or QAT/ReLU6 retraining might
  recover int8, which would be a later optimization (int8 is AIE2's densest mode and halves bytes).
- The AIE2 library kernels are also unsigned-output ReLU style: `conv2dk3_i8` computes
  `(sum + (1 << (scale-1))) >> scale` and clamps to [0, 255], so SiLU's negative values would need a
  signed-output kernel variant, and the only SiLU kernel in `aie_kernels/activation/` is bf16/tanh-based.
- Conclusion: **start with bf16 for activations and weights** (SiLU kernel exists, no calibration machinery).
  Not bit-exact; ORT rounds half-to-even and accumulates in fp32, close to AIE2 bf16 MACs with fp32
  accumulation, but a bit-exact golden model is still to be written.

## bf16 GEMM throughput on NPU1 (`tools/xdna1/bench_gemm.py`, mlir-aie `whole_array`, 4 columns)
| dtype | shape | p50 (incl. dispatch) | throughput | check |
|---|---|---|---|---|
| bf16 -> f32 | 1024x1024x1024 | 1674 us | **1.28 TOPS** | max rel err 9e-7 vs bf16 reference |
| i8 -> i32 | 1024x1024x1024 | 1818 us | 1.18 TOPS | exact |

bf16 is not penalized relative to int8 in this design. Model as GEMMs (`tools/xdna1/gemm_shapes.py`):
5.76 GFLOP/frame; output rows M = H*W: 51 convs at M=1600, 51 at M=400, 31 at M=100, 5 at M=6400;
only 6 grouped convs (groups=4). At 25/50/75% of 1.28 TOPS: **18 / 9 / 6 ms** of NPU compute, before
im2col/layout costs, SiLU (bf16 kernel exists) and per-layer dispatch (~100 us queued x 140 = ~14 ms
if not fused).

## Gate (assumed target; change if needed)
>= 30 inferences/s sustained at < 5% of one CPU core system-wide (host dispatch cost included),
detections matching the fp32 CPU reference on a held-out set. Current estimate: compute alone fits;
dispatch count and host CPU per dispatch are what must come down (fusion or full-ELF chaining).

## Architecture question (reframed)
`ml/resnet/layers_conv2_x` already chains ~10 convs in one dispatch on NPU1, so layer chaining is
demonstrated. The open question is temporal reuse: 140 convs and ~10 MB of bf16 weights (20.6 MB fp32
/ 2) cannot all be resident as a spatial pipeline. Can the same workers loop over a layer table with
shapes/scales as runtime parameters and weights streamed by the runtime sequence? To investigate
(grep npu1-tested examples for runtime parameters / `GlobalBuffer`), together with the usable NPU1
column count (`aie.iron.device`). Conv-as-GEMM needs im2col (3x3 expands K by 9) or direct-conv kernels.

## Open
- Throughput measured with different timers across examples (bottleneck: test.py "NPU time";
  resnet: harness "NPU" time, wall 456 us): the ~690 GMAC/s resnet figure is kernel time only and the
  "6x" comparison mixes harnesses. Re-time both with the same `bench_dispatch.py` timer.
- Runtime-parameter / table-driven layer loop; usable NPU1 columns.
- Context-switch cost between resident designs (A/B alternation was inconsistent).
- A fused bf16 conv3x3 + SiLU block on NPU1 vs the CPU reference; then a bit-exact golden model.

## whole_array on real layer shapes (bf16 -> bf16, tiles 32x32x32, 4 columns, one dispatch each)
`whole_array.py` compiles only tile sizes, dtypes and column count into the xclbin; **M, K and N are
runtime arguments** (the runtime sequence writes each core's trip counts into RTPs: `rtp[0] = K//k`,
`rtp[1] = output tiles per core`). So one xclbin serves every layer shape, and chaining layers in one
dispatch means writing a custom runtime sequence that issues several GEMMs.

Constraints: M multiple of 128, K of 32, N of 128 (with 4 columns). Padding the model's layers to
that gives **12.5 GFLOP instead of 5.76 (2.17x)**: 24 convs have N=32, 24 have N=48, 24+ have N=64/96.
Narrow-N layers need a different mapping (split M across all columns, small N) to avoid 2-4x waste.

| padded M x K x N | p50 incl. dispatch | rel. err vs ref |
|---|---|---|
| 1664 x 1152 x 128 | 731 us | 1.9e-2 |
| 1664 x 288 x 128 | 407 us | 8.1e-3 |
| 512 x 448 x 128 | 233 us | 1.0e-2 |
| 512 x 864 x 128 | 321 us | 1.3e-2 |
| 6400 x 288 x 128 | 1140 us | 6.4e-3 |



### Correction: bf16 error comes from bf16 accumulation, and the dispatch-cost attribution was wrong
`whole_array`'s core zeroes the C tile and `matmul` accumulates into it across `K//32` calls, so with
`dtype_out=bf16` the partial sums are stored back as bf16 between k-iterations. Error grows with K;
with `dtype_out=f32` it is 3e-7 to 7e-7 at the same shapes, and the timing is unchanged:

| padded M x K x N | bf16 out: err / sync / queued x140 | f32 out: err / sync / queued x140 | process CPU per queued run |
|---|---|---|---|
| 1664 x 1152 x 128 | 1.9e-2 / 535 / 440 us | 7e-7 / 548 / 445 us | 45-53 us |
| 1664 x 288 x 128 | 8.1e-3 / 426 / 302 us | 3e-7 / 495 / 304 us | 39-41 us |
| 512 x 448 x 128 | 1.0e-2 / 242 / 128 us | 4e-7 / 277 / 133 us | 29-35 us |
| 512 x 864 x 128 | 1.3e-2 / 254 / 153 us | 5e-7 / 311 / 168 us | 31-33 us |
| 6400 x 288 x 128 | 6.4e-3 / 1126 / 1000 us | 3e-7 / 1138 / 1004 us | 61-66 us |

So the design needs an fp32 C accumulator with the bf16 conversion (and SiLU) in an epilogue; the
CPU numerics emulation (fp32 accumulation, bf16 only at tensor boundaries) assumed exactly that.
The per-layer cost is mostly shape inefficiency (0.40-1.1 TOPS padded at these shapes versus 1.28 at
1024^3), not a fixed dispatch overhead: chaining removes the host round trip and CPU submissions,
but not the per-shape inefficiency.

### Frame estimate from queued per-layer costs (`tools/xdna1/frame_est.py`)
Interpolating measured queued us/row by K (N scaled by padded/128) over all 139 convs: padded 12.5 GFLOP,
**~33 ms/frame (~30 fps) of NPU time, before SiLU, layout and non-conv ops**. Right at the assumed
gate, so both levers matter: a narrow-N mapping (reduce the 2.17x padding) and chaining (host CPU:
140 submissions x ~45 us = ~6 ms of Python CPU per frame, ~19% of a core at 30 fps vs the <5% target).

## Chained layers in one dispatch (prototype, `tools/xdna1/kernels/whole_array_chain.py`)
Derived from mlir-aie's `whole_array.py` (Apache-2.0 WITH LLVM-exception; original header kept).
Changes: RTP buffer holds two layers' trip counts; the core runs two loops, waiting on barrier values
1 and 3; the runtime sequence issues layer 1, sets barrier 3, then issues layer 2 reading layer 1's
output buffer from DDR. Built with `-M 512 -K 256 -N 128 -N2 128`, bf16 -> bf16, 4 columns; verified by
`tools/xdna1/bench_chain.py`:

- Both outputs correct on hardware: layer 1 max rel err 6.5e-3 (bf16 accumulation, see above), layer 2
  4.4e-3 checked against a reference fed with the device's own layer-1 output; all outputs nonzero.
- One dispatch, two different GEMM shapes: p50 324 us synchronous, 207 us queued; process CPU 64 us per
  dispatch (5 buffer objects instead of 3, so more per-submission work than a single GEMM).
- aiecc warns that layer-2 shim descriptors reuse BD IDs "without a completion guarantee"; no
  corruption seen in this run (one shape, one data set), but this needs a stress test across shapes
  and repeats before relying on it.
- Not yet shown: more than two layers, layer-2 consuming fp32 accumulation + epilogue, layers whose
  shapes differ in more than K/N (e.g. different M), and a table-driven loop for 140 layers.
- Also noted: M, K, N are `DispatchTime` parameters in `whole_array` (the example has `--dynamic` to
  run several shapes from one compile), which may allow one xclbin to serve all layers; how its
  instruction stream is produced per shape (host CPU cost) is unexamined.

## 3x3 convolutions (81 of 140 layers, most of the FLOPs): feasibility
- No bf16 3x3 kernel exists in mlir-aie (`conv2dk3` is int8 -> uint8, `ml/` has no bf16 conv); host im2col
  is ruled out by the CPU gate (it would run on every layer of every frame).
- **DMA zero padding works on NPU1.** `basic/dma_padding` lists only NPU2 in its lit file, but its "zero" case
  needs no `CONSTANT_PAD_VALUE` register; run on this NPU (`python3 objectfifo.py --api forward --pad zero`)
  it produced `[0,0,0,0,0,1,2,3,4,5,6,7,0,0,0,0]`: input widened by before/after zeros from the MemTile
  MM2S DMA. `TensorAccessPattern` also takes an element offset and `.pad([(before, after), ...])` per
  dimension.
- So a 3x3 conv can be expressed as K-accumulation over 9 shifted taps of an HWC feature map: the
  A-operand access pattern walks the map with zero-padded borders, so no expanded im2col copy is needed
  in DDR (Cin x 9 columns are streamed, not stored). Still to verify: 2-D (H, W) padding with a per-row
  window in a single descriptor, descriptor/BD limits with the 9-tap pattern, and stride-2 layers.
- Not tested on hardware: any actual conv-through-GEMM with padded taps; this is the highest remaining
  risk, ahead of the SiLU epilogue (`ml/mm_activation_epilogue` exists as a reference, unread).

## Remaining plan (advisor-ordered)
1. **Fixed buffer set + table-driven N-layer chain.** One packed weight blob, one activation arena with
   layer outputs at compile-time offsets (TensorAccessPattern offsets; Concat/Split/Slice become column
   ranges), plus input/output. Run N = 2, 4, 8 consecutive real 1x1 layers (constant M); report
   synchronous latency and process CPU vs N, and verify every layer. Questions: does host CPU per frame
   stay flat as N grows, and what is the synchronous us per chained layer (the 33 ms estimate used
   *queued* costs from independent dispatches, but Frigate's REQ/REP gives one frame in flight and layers
   depend on each other, so it is likely optimistic)?
2. **Fix the descriptor-reuse warning** before relying on chaining: add an explicit completion point
   (finish layer 1's task groups) before `barrier.set(3)`; require warning-free compile; check bitwise
   identical outputs over ~1,000 runs with fixed inputs and verify every run with changing inputs.
3. **3x3 via padded DMA taps** on one real layer (shape from `shape_table.py`), bf16 with fp32 accumulate.
4. **Epilogue:** fp32 accumulate + SiLU + bf16 cast.
5. **Per-frame host work counts against the gate:** Frigate sends float32 NCHW; bf16/HWC conversion, DFL
   decode and NMS run on the CPU every frame. Measure end-to-end CPU per frame; consider converting
   layout on the NPU. Keep shapes specialized at compile time (if `--dynamic` builds instruction streams
   on the host per dispatch it costs CPU every frame).

## N-layer chain with a fixed buffer set (`tools/xdna1/kernels/whole_array_chainN.py`, `bench_chainN.py`)
One dispatch, three buffers whatever the depth: `A` (input), `W` (all weight matrices back to back), `ACT`
(all layer outputs back to back; layer l reads layer l-1's region via a rebased `TensorAccessPattern`
offset, so arena offsets, and later Concat/Split as column ranges, are expressible). Test chain: L
consecutive GEMMs of M=1664, K=N=128 (1x1-conv shape at the 40x40 level), bf16 -> bf16, 4 columns.

Correctness (hardware): every layer vs a reference fed with the device's previous layer, max rel err
4e-3 .. 8e-3 (bf16 accumulation); 1000 runs with fixed inputs, readback every 10th run bitwise identical
(0 mismatches); 40 runs with changing inputs all within tolerance. Descriptor-reuse warning: **fixed** by
awaiting the A/B fills as well as the C drains (`wait=True` on all transfers; zero aiecc warnings).

| design | L | sync p50 | per layer | process CPU / dispatch | per layer |
|---|---|---|---|---|---|
| awaited A/B fills (warning-free) | 1 | 638 us | 638 us | 49 us | 49 us |
| awaited A/B fills | 2 | 1135 us | 568 us | 53 us | 27 us |
| awaited A/B fills | 4 | 2098 us | 524 us | 88 us | 22 us |
| awaited A/B fills | 8 | 4051 us | 506 us | 147 us | 18 us |
| A/B fills not awaited (8-12 warnings) | 1 | 398 us | 398 us | 43 us | 43 us |
| A/B fills not awaited | 4 | 1166 us | 292 us | 53 us | 13 us |

Findings:
- Chaining works and is deterministic, but costs **~0.3-0.5 ms per layer** at this shape (0.1-0.19 TOPS),
  well above the optimistic queued-cost estimate. Extrapolated to 139 convs that is ~40-70 ms of NPU time
  per frame, i.e. roughly 15-25 fps, below the assumed 30 fps gate. Awaiting the A/B fills (to remove the
  hazard warning) costs ~1.8x; the layer barrier and per-layer pipeline fill/drain add a fixed cost.
- Host CPU per dispatch grows with chain length (53 -> 88 -> 147 us for L = 2/4/8, ~15-20 us per layer, about
  half of separate dispatches). The instruction stream grows ~27 KB per layer (214 KB at L=8); 140 layers
  would be ~3.7 MB. Extrapolated host CPU: ~2-3 ms per frame from the submitter alone.
- Per-layer cost is not just compute: K=128 is only 4 k-iterations per tile, and each layer pays an
  RTP/barrier handshake plus a pipeline fill and drain. Deeper fusion (several layers resident per
  column pass, like `ml/bottleneck`/`resnet` depth-first designs) is what would cut it, not more chaining.

### Where this leaves the gate (SUPERSEDED by the measurements below; kept for the record)
- 30 fps at < 5% of a core was judged not reachable from one synthetic shape with m=k=n=32 and all fills awaited. ~15-25 fps with a few %
  of a core for dispatch is plausible; whether that is enough for Frigate (typically 5-10 fps per camera, shared
  across cameras) is the user's call: the stated goal is freeing CPU/GPU for heavier models, not latency.
- Biggest remaining risks, in order: 3x3 convolution through padded DMA taps (81 layers), the fp32
  accumulate + SiLU epilogue, per-layer overhead (fusion), and per-frame host work (NCHW f32 -> HWC bf16,
  DFL decode, NMS).

## 140 layers in ONE dispatch; tile shape, barrier scheme, CPU attribution
Changes to `whole_array_chainN.py` after the tests above:
- **Constant barrier value**: the runtime sequence rewrites `rtp[0:2]` and re-arms barrier value 1 before each
  layer; the core loops with `range_(L)`. The earlier scheme (`1 + 2*layer`) hit the 63 lock-value cap
  (L=140 failed to compile) and a Python-unrolled layer loop overflowed core program memory at L=64
  (`.text` overflow); the runtime loop makes core code size independent of L.
- **m=64 tiles** (m,k,n = 64,32,32): halves row blocks and the instruction stream (60 KB vs 115 KB at L=4);
  per layer (all fills awaited, warning-free) 557 -> 295 us at M=1792. Awaiting only the last 4 groups
  (`--wait-ab 2`) is faster (243 us) but still triggers the 12 aiecc BD-reuse warnings, so it is not used.

Verified on hardware (M=1792, K=N=128, bf16 -> bf16, warning-free, every layer checked against a reference fed with the
device's previous layer, fixed-input readback bitwise identical, 40 changing-input runs):

| L | instruction stream | sync p50 | per layer | process CPU / dispatch | % of wall |
|---|---|---|---|---|---|
| 8 | 119 KB | 2.25 ms | 281 us | 121 us | 5.4% |
| 16 | 239 KB | 4.30 ms | 269 us | 125 us | 2.9% |
| 32 | 478 KB | 8.38 ms | 262 us | 181 us | 2.2% |
| 64 | 955 KB | 16.5 ms | 258 us | 184 us | 1.1% |
| **140** | **2.09 MB** | **35.4 ms** | **253 us** | **194 us** | **0.5%** |

- **A whole 140-layer network is one dispatch with three buffers and ~0.2 ms of host CPU** (submit ~120 us,
  wait ~75 us). The earlier "15-20 us CPU per layer / 2-3 ms per frame" extrapolation was wrong: host CPU is
  almost flat in L, so per-frame submitter CPU is ~0.2 ms (~0.6% of a core at 30 fps, if the end-to-end
  frame path adds little; that is still unmeasured).
- Build time grows with L (L=140: 41 s); the xclbin is rebuilt per layer table, instruction stream is 15 KB/layer.

Per-layer cost scaling (chained, m=64, wait_ab=1): K=N=128 layers: M=256 -> 59 us, 512 -> 85, 1024 -> 151,
1792 -> 258 (about 26 us + 0.13 us per row). Layers with 9x larger K*N (alternating 128 <-> 1152, M=1792) cost
354 us (1.37x) at 1.49 TOPS effective; K=N=256 costs 220 us. So per-layer time is dominated by rows (M), not by
K or N: small 1x1 layers sit on a per-row floor, large layers are efficient.

### Frame estimate (`tools/xdna1/frame_est2.py`; fitted, SUPERSEDED by the measured table below)
`t_layer = 26 us + 0.13 us x M_pad(256) x f(K*N)` with f = 1 + 0.045 x (K*N/16384 - 1), over all 139 convs of
the target model: **~29 ms/frame (~34 fps) of chained NPU time**, M_pad=1792 layers 14.0 ms, 6400 4.4 ms, 25600
3.4 ms, 512 5.2 ms, 256 2.1 ms. Caveats: f(K*N) is extrapolated from one data point; excludes SiLU epilogue,
3x3 tap overhead, non-conv ops (Add, Concat, Resize, pools) and fp32 accumulation; 3x3 layers are 81 of the 139.
The assumed gate (>= 30 inf/s, < 5% of a core) is therefore plausible again, not established.

## Measured: the model's real layer table in one dispatch (`whole_array_table.py`, `make_table.py`, `bench_table.py`)
The generator now takes a per-layer table `M:K:N,...` (each layer has its own M; layer 0 reads buffer A, later
layers read an ACT scratch region, every layer writes the ACT output region; weights packed in W; three buffers
total). `make_table.py` derives the table from the ONNX with the padded-width layout (M = H x (W+2) rounded to
the m*4 row block; K = Cin x kh x kw dense, 3x3 as K = 9*Cin, grouped convs as dense block-diagonal; N padded to
128). Dummy data, bf16 -> bf16, warning-free, 139 layers, one dispatch. **Timing only: no layer-to-layer data path is exercised** (layers >= 1 all read an ACT scratch region that no layer writes, so they multiply zeros; "output nonzero" holds only because layer 0's output region survives, and identical readbacks of mostly-zero data prove nothing). The uniform `whole_array_chainN.py` runs remain the correctness evidence:

| tile (m,k,n) | instruction stream | padded GFLOP | frame time p50 / p95 | fps | host CPU / dispatch | effective |
|---|---|---|---|---|---|---|
| 64, 32, 32 | 1.58 MB | 14.1 | 24.96 / 26.46 ms | 40 | 200 us (0.8% of wall) | 0.57 TOPS |
| **128**, 32, 32 | 0.95 MB | 16.6 | **20.10 / 22.80 ms** | **~50** | 206 us (1.0% of wall) | 0.83 TOPS |

(Re-verification of the uniform chain generator: 1000 runs at L=16 and 600 runs at L=140, 0 readback mismatches.)

What this does and does not include: it times the GEMM-shaped table (3x3 layers as K = 9*Cin GEMMs reading a pre-built
A operand of the same byte volume as per-tap reads), with bf16 accumulation and bf16 output. It does **not** include:
the 3x3 shifted-tap A walk (one more descriptor dimension), fp32 accumulation + SiLU epilogue + border masking, the
non-conv ops (Add 32, Concat 25, Slice/Split 14, Resize 2, pools 6, which become offsets or small kernels), stride-2
layers' special handling, the first layer's Cin=3 and the NCHW f32 -> padded HWC bf16 conversion. So ~20-25 ms is a
floor for the conv part, not the frame time; the assumed gate (>= 30 fps, < 5% of a core) remains plausible.

## Per-frame host work (numpy, `tools/xdna1/host_cost.py`, 200 runs, this host)
Frigate sends float32 NCHW (1x3x320x320). Costs on the CPU per frame:

| step | median | p95 |
|---|---|---|
| NCHW f32 -> HWC bf16 (numpy) | 2.52 ms | 3.94 ms |
| ... plus layer-0 3x3/s2 im2col into padded rows (numpy) | 9.21 ms | 12.54 ms |
| head: argmax class logits, DFL softmax only on passing anchors (OGX-style threshold-before-decode) | 0.16 ms | 0.18 ms |

The CPU budget at 30 fps and < 5% of a core is ~1.7 ms per frame in total. Consequences:
- **No host im2col**, and **no numpy for the input path**: it alone exceeds the budget. Input conversion has to be
  native (C++ in the worker; ~0.3 ms is plausible for 307k elements but unmeasured) or move to the NPU
  (`ml/cast_f32_bf16`, plus layout via DMA access patterns).
- Layer 0 (3x3/s2, Cin=3) plan: pad Cin to 4 so each dx-triple is 12 contiguous bf16 (24 bytes, 4-byte aligned),
  store the input as a zero-bordered (H+2)x(W+2)x4 bf16 map, and walk the taps with stride 2 on the DMA, as for the
  other 3x3 layers (no 9x expansion in DDR).
- The head is cheap (0.16 ms) once it only decodes anchors above the score threshold.

## SiLU epilogue and L1 budget (read, not yet built)
`ml/mm_activation_epilogue` runs on NPU1 (`run.lit` requires `ryzen_ai_npu1`): kernel
`mm_activation_epilogue_row(const float* c_in, float* c_out, int n, int mode)` (0 identity, 1 SiLU, 2 GELU, 3 ReLU);
SiLU on AIE2 uses the `getTanhBf16` table (atol 0.05 in its test). It is **f32 -> f32**, not fused into the GEMM and not
bf16-out, and it does not mask borders. A GEMM core with fp32 accumulation + SiLU + bf16 output needs: the f32 matmul
accumulator tile, an in-place epilogue (separate in/out f32 buffers would not fit), a f32 -> bf16 cast into the output
fifo, and a border-mask step. L1 at m=128, k=n=32: A 2x8 KB + B 2x2 KB + f32 C 16 KB + bf16 out 2x8 KB = 52 KB of the
64 KB (plus ~3.3 KB stack and tables); a second f32 buffer would exceed it. If it does not fit once built, the floor is
the m=64 result (25 ms), not 20 ms. Neither configuration is built yet, so the ~20 ms figure remains a GEMM-only floor.

## 3x3 convolution via a padded-width tap walk (prototype, `tools/xdna1/kernels/conv3x3_proto.py`, `bench_conv3x3.py`)
Design (replaces the earlier "padding on the memtile" idea, which cannot zero left/right borders when a row block
starts mid-row): each feature map is stored zero-bordered as (H+2) x Wp x C, Wp = W+2, with one leading guard pixel and a
trailing guard of M_pad - H*Wp + 2 pixels. Outputs are computed over H rows x all Wp columns (M = H*Wp rounded to the
row block); every tap is one flat offset, so for output row r and slab dy the A operand is the 3*Cin contiguous elements
starting at pixel r + dy*Wp - 1. Per row block of m pixels the shim issues **three fills (one per dy)**, each
`sizes (3*Cin/k, m, k) strides (k, Cin, 1)` from element offset `Cin*(blk*m + dy*Wp)`; weights are packed
`[dy, dx, Cin, Cout]` = (9*Cin) x Cout row-major, so the usual B walk applies. Outputs at columns 0 and Wp-1 and past
H*Wp are garbage (masked later in the epilogue; excluded in this check).
- `_checked()` now builds every flat-buffer tap and asserts `0 <= lowest and highest element < buffer size` (the
  unvalidated `_raw` path could otherwise let the DMA read outside the buffer).
- Hardware limit found: a shim tile has **16 simultaneously active BDs**; three A fills per block at pipeline depth 4
  exceeded it (aiecc error), so tap layers use depth 3. Zero aiecc warnings.
- Layer 40x40, Cin=Cout=128 (K=1152, M_pad=1792, m=64, bf16 -> bf16): **all 1600 valid output pixels match a float64 CPU
  conv of the bf16-rounded inputs, including image-edge pixels** (max rel err 2.1e-2 overall, 1.1e-2 at the edges only;
  same order as the plain bf16 GEMM at K=1152 because of bf16 accumulation, so no walk error).
- Cost vs the plain K=9*Cin GEMM at the same M, same session: tap walk **534-565 us** and 26.0 KB of instructions vs GEMM
  proxy **460 us** and 14.9 KB. So ~+16-20% time and +75% instruction bytes per 3x3 layer (part of it is depth 3 vs 4).
  With 81 of 139 convs being 3x3 this suggests the GEMM-shaped totals (20 ms m=128, 25 ms m=64) grow by roughly 10-15%
  before the epilogue; the instruction stream would be ~1.1-1.4 MB at m=64.
- Not done: stride-2 and Cin=48 (needs the zero-padded weight slab), layer chaining with taps from the ACT arena, the
  border mask + SiLU epilogue, fp32 accumulation, and the layer-0 Cin=4 stride-2 walk.

## Whole-model layout emulator (`tools/xdna1/layout_emulator.py`, CPU only)
numpy model of exactly the planned NPU data layout, run on the real graph: feature maps are flat zero-bordered
(pixels x C) arrays with guards (Wp = W+2); every stride-1 conv is the proven flat-tap GEMM over M_pad rows with fp32
accumulation, +bias, SiLU, bf16 rounding, then border/garbage/spill re-zeroing; stride-2 convs use parity planes
(E rows 2k, O' rows 2k-1; taps at 2r, 2r+Wp_in; output shared-border Wo+1; per-row re-layout back to Wp = W+2);
AveragePool 2x2 s1 = four flat taps; MaxPool 5x5 = valid-window max; nearest 2x resize = per-row duplication;
Concat/Slice/Split = channel slots/ranges; the CPU head (reshape, DFL softmax, decode) runs from the six head-conv
outputs in float. Results on 8 COCO frames (calibration-free; bf16 weights and activations):
- **13 / 13 reference detections matched (IoU > 0.5)** against ORT fp32 (score >= 0.6 reference, >= 0.3 test);
  head output max rel err 2.9e-2 .. 5.0e-2 per frame.
- All 139 convs/SiLU outputs compared per layer against ORT fp32 (cumulative, fed by the emulator's own earlier layers):
  median max-rel-err 3.1e-2, worst 1.9e-1 (detect-head branch tensors). With bf16 rounding disabled (`FP32=1`, 2 frames) **every
  one of the 139 layers is within 9.6e-6 of ORT fp32 (median 1.3e-6) and 4/4 detections match**, so the flat-layout index
  math is proven for all ops (edges included) and the 1.9e-1 above is bf16 drift, not a bug. Per-layer tensors from this
  emulator are the golden references for NPU verification.
- Ops per frame: conv1x1 s1 47 (+3 grouped), conv3x3 s1 81 (+3 grouped), conv3x3 s2 5, add 30, avgpool 3, maxpool 5x5 3,
  resize 2, concat 19, slice 12.

Mechanism status (proven on hardware vs still to prove):
| mechanism | status |
|---|---|
| stride-1 1x1/3x3 flat-tap GEMM, chained arena, one-dispatch table | **proven on NPU1** (this doc) |
| bias | NEW: candidate = one extra k-tile (row 0 = bias) appended to each layer's weights, applied by the epilogue |
| border/garbage/spill re-zeroing before 3x3/pool consumers | NEW: core-side mask (needs tile row index) or one strided zero-write per layer |
| fp32 accumulate + SiLU (table tanh) + bf16 cast | NEW core; L1 budget at m=128 = 52 KB of 64 KB (epilogue kernel exists f32->f32) |
| residual Add (30) | NEW: second input stream into the epilogue, or K-concat |
| stride-2 conv (5, incl. 26112-row layer 0) | NEW: parity-plane per-row pass + shared-border output + per-row re-layout (an earlier estimate of ~934 per-row transfers was wrong: each plane build is one affine strided DDR->DDR walk, `[H/2, Wp, C]` with source strides `[2*Wp*C, C, 1]` (odd plane offset by Wp*C), and the re-layout is one `[Ho, Wo, C]` copy from stride (Wo+1)*C to (Wo+2)*C; resize uses zero-stride dimensions. That is ~2-3 strided copies per stride-2 layer, ~3 MB per frame, to be measured on NPU1) |
| AvgPool 2x2 s1 (3) | NEW core mode (4 flat taps) or fold into weights (boundary row/col differs) |
| MaxPool 5x5 s1 (3) | NEW: needs -inf pad (zero borders would win over negative SiLU outputs) |
| nearest resize x2 (2) | NEW per-row duplicate pass (~30 rows) |
| Concat (19) | NEW: C drain with pixel stride Ctot into channel slots |
| conv reading a channel slice | 10 1x1 convs (strided A walk) and **1 of 89** 3x3 convs (Cin=32 of 64 at 80x80; would need 9 fills, over the 16-BD limit) |
| grouped convs (6) | dense block-diagonal weights (K x4), no new mechanism |
Layer 0 (Cin=3) remains host-prepared: planned as Cin=4 parity planes written directly by native input conversion.

### Slot hazards (`tools/xdna1/slot_hazards.py`)
Tensors that feed a Concat are written into channel slots (pixel stride Ctot), and Slice/Split outputs are read as channel
ranges, so a reader loses "3*Cin contiguous". Counting readers of Concat-input tensors outside the detect head: 20 1x1
convs (strided A walk, fine), **2 3x3 convs** (both at 80x80, Cin = 32 of a 64-wide map, `/m/model.2`), **3 MaxPool** (SPPF
at 10x10) and **2 AveragePool** (neck downsample); plus 1 3x3 conv reading a Slice output (the same 80x80 layer family).
Only those few readers need a workaround: read the full-width map with zero weight rows (doubles MACs on three small
layers), or drain twice (slot + contiguous copy); the SPPF pools can run chained in one core on the 25.6 KB 10x10 map
with explicit bounds (-inf padding for free); AvgPool 2x2 can be a fixed-weight GEMM (K = 4*Cin) through a two-slab tap walk.

### Allocation table and arena-backed emulator (`tools/xdna1/layout_emulator.py`, `tools/xdna1/alloc_table.json`)
The emulator now reads and writes **one flat arena** through the allocation plan: a tensor feeding a Concat is allocated as a
channel slot inside the concat output's region (pixel stride = Ctot, channel offset c0), concat nodes are zero-copy, and Slice/Split
outputs are views of their source; a slice source that feeds a concat inherits the slot so its slices land in place. Result: 65
tensors slotted into 46 distinct slots, **zero copy fallbacks**, 196 tensors in total, arena 16.3 M elements (32.7 MB as bf16, no
liveness reuse). In fp32 mode every one of the 139 layers is still within 9.6e-6 of ORT (median 1.0e-6) and the detections match,
so the table (per tensor: region, region offset, channel offset, pixel stride, H, W, C, Wp, pixels, guard, data origin) validates
and is what the generator consumes. Largest regions are the 80x80 maps (1.9 MB bf16 each).

### Strided DDR->DDR copy on NPU1 (`tools/xdna1/kernels/strided_copy.py`)
One transfer through a memtile (shim -> memtile -> shim ObjectFifo, one row per element), source and destination row strides:
| copy (layer 1) | size | correct | dispatch / empty overhead / on-device |
|---|---|---|---|
| even-row plane split: 80 rows x 5184 elems, source row stride 2*Wp*C | 0.83 MB | yes | 392 / 127 / **265 us** |
| shared-border -> std re-layout: 80 rows x 5120 elems, stride 81 -> 82 pixels | 0.82 MB | yes | 382 / 125 / **257 us** |
About 3.2 GB/s per transfer as a standalone dispatch. Both access patterns work as single transfers (no per-row BDs). Summed over
the four non-host-prepared stride-2 layers (plane builds 1.66 + 0.84 + 0.43 + ... MB and re-layouts 0.82 + 0.43 + ... MB, about
4.5 MB), that is roughly **1.4 ms per frame** if run at this rate, ~7% on top of the ~20 ms GEMM floor; inside the main dispatch
they would be shim tasks between layers (not yet built).

### The NPU's real SiLU (`tools/xdna1/kernels/silu_sweep.py`, `silu_sigtable*.npy`)
`ml/mm_activation_epilogue` SiLU mode run on NPU1 (tanh from the `getTanhBf16` table) on 87,297 inputs: every bf16 value in
[-24, 24], f32 values between them and a 20,001-point grid. **Max abs error vs exact SiLU 0.0167 (at x = 5.86), mean 0.0004**;
|x| < 2 within 2% relative; sigmoid tails (x < -2) up to 0.007 abs but 0.7-0.9 relative (tiny values). The function is
`x * sigma[bf16(x/2)]` with sigma read from a table: extracting the table from the sweep reproduces the NPU output on
held-out points to 2.4e-4 max (mean 9e-6; 97% within 1e-4). Emulator with this SiLU (`SILU=npu`, bf16, 8 frames): **13/13
detections still match**; per-layer median error 3.2e-2 (3.1e-2 with exact SiLU); head output rel err rises to 1.0-1.1e-1 on
two frames (4.1e-2 / 3.7e-2 with exact SiLU), 3.5e-2 .. 5.5e-2 on the rest. A watch item for box accuracy (measure IoU / score
deltas rather than counts before relying on it). L1 cost of the tanh table: not measured yet (the 52 KB budget excludes it).

### Narrow-N drains and slot overwrite (`tools/xdna1/pad_cases.py`, emulator `PADN` / `TILEDRAIN`)
The generator runs N padded to 128 (4 shim columns x n=32), so a producer with C < 128 writing into a channel slot would clobber
the following channels. Across the 139 convs: **84** have whole pad-only tiles (N a multiple of 32 but not of 128), **35** have a
partial tile (32 with N=48, 3 with N=18), 20 need no padding; per row block 268 of 592 drain tiles are pure padding. Emulating the
padded drains through the arena in fp32: detections and all layers unchanged (≤ 9.6e-6) because producers write left to right, so a
padded write only clobbers slots written afterwards; but 17 tensors' padded drains run past their pixel pitch (corrupting the next
pixel's first channels on hardware; the emulator clips them). With **tile-granular drains** (skip pad-only tiles, drain partial tiles
at 32 columns) results are identical and only **4 tensors** (N=48 slots at the end of a region at levels /m/model.6 and /m/model.25)
overflow the pitch: give those regions 16 channels of pitch slack. A memtile-side narrowing (m x 32 tile -> first 16 columns per
row) was rejected by aiecc ("to send part of each input object, walk the stream ... an outer dimension stepping whole input
objects"), so it is not needed and not built. Consequences: the generator needs a per-layer active-tile mask (pad tiles skipped in
both drains and compute) and an assertion that each slot's right-hand neighbour is produced later (or has slack); the idle columns
on narrow layers are the real cost (2.17x padded FLOPs earlier), i.e. the narrow-N mapping is back on the list.
Also noted: splitting each plane/relayout copy across the 4 shim columns should cut the ~1.4 ms of stride-2 copies (not built).

### Flat-addressed drains for every conv + pitch rule (emulator `DRAIN=tile`, default)
The earlier pad model only padded slotted tensors (131 of 196 tensors own their region and were never padded or checked, and slotted
overflow was clipped, not reproduced). The emulator now writes **every** conv output through a flat strided view of the 1-D arena:
rows of `round_up(C, 32)` columns at the region's pixel pitch, so overflow lands where the DMA would put it, plus an invariant check
that a padded drain never clobbers an already-written slot. **Pitch rule:** region pitch P = max(round_up(Ctot, 32), c0 + round_up(C, 32)
over its slots); own regions use round_up(C, 32) (pad channels stay zero); bias is rounded to bf16 as on hardware. Result (fp32, 2 frames):
0 drains past the pitch, 0 clobbered slots, every one of the 139 layers still within 9.6e-6 of ORT, detections matched; only 4 regions need
slack (pitch 112 for Ctot 96: two 48-channel slots at /m/model.6 and /m/model.25) and their readers are a 1x1 conv and Concat only, no 3x3 or
pool. Arena 33.9 MB as bf16 (vs 33.8 unpadded). This also removes the Cin=48 slab over-read: a 3x3 over a 48-channel own region reads
3 pixels x 64 contiguous elements (pitch 64) with zero weight rows for the 16 pad channels (K = 9*64 = 576, not 3*round_up(144,32) = 480).
Order-dependence: pad channels of a narrow slot are overwritten by its right-hand neighbour only if that neighbour is produced later; the
check above passes for this graph.

### Does the NPU's SiLU hurt boxes? (50 COCO frames, 46 reference detections >= 0.6, bf16, per-detection best same-class IoU)
| SiLU | detections matched | IoU mean / min / p10 | abs score delta mean / max |
|---|---|---|---|
| exact | 46 / 46 | 0.997 / 0.988 / 0.995 | 0.003 / 0.011 |
| NPU table (`SILU=npu`) | 46 / 46 | 0.997 / 0.988 / 0.995 | 0.003 / 0.012 |
The earlier head-tensor error jump (1.1e-1 on two frames) does not show up in detections; the table SiLU is accurate enough for the kernel.
(Reference = the fp32 model's own detections, not ground truth.)

### Fused bias + SiLU + bf16 epilogue kernel (`tools/xdna1/kernels/aie/mm_bias_silu_bf16.cc`, `epi_test.py`)
Derived from mlir-aie's `mm_activation_epilogue.cc` (Apache-2.0 with LLVM exception; header kept). One kernel call per output tile:
`mm_bias_silu_bf16(acc f32 [rows x 32], btile bf16 [32x32 B micro-tile order], out bf16 [rows x 32], rows)`; it reads the f32 accumulator in the
matmul's 4x4 micro-tile order (C L1 order: p = mb*128 + nb*16 + r*4 + t, column = nb*4 + t), gets the bias row **from the extra B tile in the
matmul's B micro-tile order** (`bias[c]` at index `(c/4)*32 + c%4`, from `stream_dims.B = [4, 8, 8, 4] / [256, 4, 32, 1]`), adds it per 16-lane
micro-tile (8 fixed lane patterns), applies the table SiLU, and stores bf16 in the same micro-tile order so the existing C drain walk
(`stream_dims.C`) works unchanged. Built through the LUT path (`common/lut_kernel.cc` + `-DAIE_LUT_KERNEL_SOURCE`), standalone single-core design,
run on NPU1 (both tile heights, `timeout`-wrapped, `xrt-smi` healthy afterwards):
- Zero bias vs the example's measured NPU SiLU rounded to bf16 (rows = 64 and 128, 2048 / 4096 sweep points): **100% exact bf16 match** (needs
  `aie::set_rounding(conv_even)` in the kernel; without it only 76% matched and 3.4% differed by more than one step).
- With a random bias row in B-tile order vs the table model: 100% within one bf16 step for |x| <= 23.5 (max abs 0.03 / 0.016).
- Not yet measured: kernel cycles per tile (the stock kernel software-pipelines the table loop with a delayed store; mine is the plain loop), the
  tanh table's L1 footprint inside the full core, and the m=128 L1 total (A 2x8 KB + B 2x2 KB + f32 acc 16 KB + bf16 out 2x8 KB = 52 KB + stack +
  table) which needs the integrated core.

### Epilogue core integrated and verified on NPU1 (`tools/xdna1/kernels/whole_array_epi.py`, `bench_epi.py`)
Core per output tile: zero a local f32 accumulator `Buffer` -> `matmul` over K/32 (A, B) tile pairs into it -> **one extra B acquire** (the bias tile) ->
`mm_bias_silu_bf16(acc, bias_tile, out_bf16_tile)` -> release. The weights blob per layer is (K+32) x N bf16 with row K = bias and rows K+1..K+31 zero, so the
unchanged B walk (`tile_matrices(M, K+32, N)`, A and C over K) delivers the bias tile as the last tile of each n-tile's K sweep; rtp[0] stays K/k.
Warning-free at **m=64 and m=128**, so the f32 accumulator + tanh table + stack fit L1 even at m=128. Hardware checks (`timeout`-wrapped, `xrt-smi` healthy):
- 2 chained layers 512x128x128: per-layer max rel err 3.8e-3 / 2.9e-3, 100% of outputs within one bf16 step of the table-SiLU reference; same at both tile heights.
- 8 chained layers 2048x128x128: every layer within 2.0e-3 .. 7e-3 (bf16 rounding), 100% within one step.
| M=2048, K=N=128, L=8 | no epilogue (bf16 acc) | fused epilogue core |
|---|---|---|
| m=64 | 317 us/layer | **284 us/layer** (f32 accumulate avoids bf16 round trips; epilogue hidden) |
| m=128 | 168 us/layer | 250 us/layer (+82 us: ~5.0 ns per output element per core, the table loop is not software-pipelined) |
Re-derived frame estimate (padded output elements 24.1 M at m=64, 26.9 M at m=128): **~25 ms at m=64** (epilogue add-on ~0) vs ~28.5 ms at m=128 (+8.4 ms
epilogue), so m=64 looked like the tile at the time (SUPERSEDED: the real-table measurement below shows m=128 is faster) unless the epilogue loop is pipelined (the stock kernel's delayed-store trick) or made cheaper. Still excludes: the 3x3 tap
walk (+10-15%), re-zeroing, stride-2 copies (~1.4 ms), Add/Concat/pool work, host input path, and any Add-in-epilogue; extrapolated from one shape.

### Measured: the real 139-layer table with the epilogue core (timing only; `whole_array_table_epi.py`, `bench_table_epi.py`)
| tile | instruction stream | frame p50 / p95 | fps | host CPU / dispatch |
|---|---|---|---|---|
| m=64 | 1.58 MB | 25.48 / 26.39 ms | 39 | 174 us (0.68% of wall) |
| **m=128** | **0.95 MB** | **22.63 / 23.63 ms** | **44** | 170 us (0.75%) |
(GEMM-only floors measured earlier: 24.96 ms at m=64 and 20.10 ms at m=128, so the epilogue costs +0.5 ms and +2.5 ms on the real shapes.) This corrects the
extrapolation above (which predicted ~25 vs ~28.5 ms): **m=128 is the tile**. Warning-free; layers >= 1 still read a scratch region (timing only). Still excludes the
3x3 tap walk (+10-15%), re-zeroing, stride-2 / resize copies, Add / Concat / pool work and the host input path.

### Identity mode, repeated-run checks
Per-layer `mode` through `rtp[2]` (1 = bias + SiLU, 0 = bias + bf16 only) selects the kernel path; 6 head convs need mode 0 (box/cls logits). Hardware (m=128, 4 layers
[SiLU, SiLU, identity, SiLU], M=1024): warning-free, per-layer error 2.1e-3 / 2.8e-3 / **9.6e-5 (identity)** / 3.3e-3; **600 fixed-input runs, 0 readback mismatches**; 30
changing-input runs worst 6.3e-3; `xrt-smi` healthy. The mode is not yet wired into the table generator / `make_table.py`.

### DMA channel budget (read from the NPU1 target model, `tools/xdna1` scripts inline above)
Each shim tile has **2 MM2S + 2 S2MM** DMA channels, and IRON/XRT expose at most **4 columns** (a fifth is rejected: "n_cols must be in 1..4" for NPU1). The GEMM design uses
per column A fill + B fill (both MM2S) and one C drain (S2MM), so **no column has a free MM2S** while the GEMM fifos are resident. Consequences:
- The strided zero-write for border re-zeroing and the parity-plane / re-layout / resize copies cannot share the GEMM dispatch's shim DMAs (the earlier copy tests had the shim to
  themselves). Re-zeroing must therefore move into the epilogue: core row i handles m-tile `row_step*4 + i`; from the loop counter, the worker's row and RTPs (Wp, H*Wp, tiles per row
  step) the kernel computes each tile's absolute flat row and zeroes rows with `r mod Wp in {0, Wp-1}` or `r >= H*Wp` (one 16-lane mask per 4-row micro-block). Not yet built.
- (SUPERSEDED by the next section: copies can run inside the dispatch.) Stride-2 plane/re-layout copies (4 convs x 2) and the 2 resizes would run as separate small dispatches (~10 copy dispatches + ~11 GEMM segments per frame, ~21 dispatches; at ~60-100 us of
  host CPU each that is ~1.3-2 ms per frame, ~4-6% of a core at 30 fps) or on the CPU (~4.5 MB of strided copies per frame). Not yet built or measured as a segmented pipeline,
  including the cost of switching hw contexts between the GEMM and copy designs.
### Hazard noted for pad-tile skipping
A is broadcast across a row's four columns (every worker in a row consumes the same `A_l2l1_fifos[row]`): a column that skips pad tiles via a per-core tile count must still acquire and
release those A tiles or the whole row blocks, and its B walk must drop the same tiles; the alternative is draining pad-only tiles into a scratch sink region.

### In-dispatch auxiliary copies: feed A from 2 shims (`tools/xdna1/kernels/whole_array_epi_a2c.py`)
The real constraint is the memtile as well as the shim: per column the memtile S2MM carries A in, B in and the 4-row C join (6/6), and a DDR->DDR copy needs a shim
MM2S + memtile S2MM + memtile MM2S + shim S2MM. With A fed from 4 shims, compiling the GEMM chain plus a shim->memtile->shim copy fifo on column 2 fails in aiecc:
"no MemTile on the device has 1 input/1 output DMA channel(s) free: all 4 MemTile(s) are at 24/24 input, 12/24 output channels used". **Decoupling the A shim count from the
column count** (`a_shims = 2`: two shims fill A, each memtile splits it to 2 rows; `tile_matrices` / `step_transfers` / the A fifo layout take `a_shims`) frees a shim MM2S and a
memtile S2MM on columns 2-3. Hardware results (M=2048, K=N=128, 8 layers, m=128, epilogue core, `timeout`-wrapped, `xrt-smi` healthy):
- GEMM alone, A from 2 shims vs 4: identical per-layer errors, 180 runs 0 mismatches, **217 us/layer vs 229 us/layer** (instruction stream 64.8 KB vs 75.3 KB): no cost.
- GEMM + in-dispatch strided copy (80 rows x 5184 elements from every other row, on column 2, own TaskGroup): **compiles with 0 warnings, copy correct, every GEMM layer verified,
  180 runs 0 mismatches** (194 us/layer). The copy was issued after the chain in program order; overlap with GEMM transfers is not tested.
So the stride-2 plane splits / re-layouts and the nearest resize passes can stay inside the single frame dispatch (the segmented ~21-dispatch plan is not needed). The border re-zero stays
in the epilogue mask (no BDs, no ordering constraint), not because DMA channels are unavailable: a zero-write could also come from a memtile buffer through a free memtile MM2S.

### N_pad > 128 and the tap walk (`tools/xdna1/wide_n.py`)
A 3x3 tap walk must repeat the whole [dy0, dy1, dy2] sweep per n-pass (R = N_pad / 128); three separate dy fills cannot express that order (one fill's repeat gives dy0 x R, dy1 x R, ...), and
3R fills per block overrun the 16-BD budget. Only **2 of the 89 3x3 layers** have R > 1 (both stride-2: N=192 and N=256, R=2); 7 1x1 layers have R = 2 (the plain walk's repeat handles those).
Plan: split those 2 layers into R table entries of N=128 writing adjacent channel ranges (one extra A read each on tiny deep layers).

### Pair test on NPU1: two chained 3x3 layers with the epilogue core and the in-kernel border mask (`tools/xdna1/kernels/conv3x3_pair.py`, `bench_pair.py`)
Design (m=128, 4 columns, A from 4 shims, pipeline depth 3): a 40x40x128 -> 128 3x3 layer feeding a second 3x3 layer through the arena. Maps are flat zero-bordered
(H+2)x(W+2) regions with pixel pitch 128 (O = 87, 3990 pixels per map, M_pad = 2048 = 4 x 512, i.e. **BLK = 512**); layer 0 reads a host-prepared map from buffer A, layer 1 reads
layer 0's arena region, both through the three-fill-per-row-block tap walk (offset `Cin*(O - 2 + (dy-1)*Wp + blk*m)`, sizes (3*Cin/32, m, 32), strides (32, Cin, 1)); drains are the
standard C tiles rebased to `region + Cin*(O-1)`. Weights (9*Cin + 32) x N with the bias tile appended; bf16 in/out, fp32 accumulate, table SiLU.
**Border / garbage / spill re-zero is in the epilogue kernel**: `mm_bias_silu_bf16(acc, bias_tile, out, rows, mode, tile_idx, core_row, rn, wp, hwp, mask_on)`; the core passes its
`range_` loop index, its (compile-time) core row and per-layer RTPs `[k_iters, n_tiles, mode, rn, wp, hwp, mask_on]`; the kernel computes the tile's first absolute row
`r0 = (tile_idx / rn) * 4*rows + core_row * rows` and zeroes every row with `r % wp in {0, wp-1}` or `r >= hwp` (one 16-lane mask per 4-row micro-block, via `aie::select`).
Results (`timeout`-wrapped, `xrt-smi` healthy after): warning-free compile (34.6 KB instructions);
- layer 0 / layer 1 max rel err over all 1600 data pixels: **3.9e-3 / 1.9e-3** (image-edge pixels 3.9e-3 / 9.6e-4, interior 3.9e-3 / 1.9e-3), against a float64 CPU 3x3 conv of the
  bf16 inputs + the table-SiLU model (layer 1's reference is fed by the device's layer-0 output);
- **0 non-zero values at any border, garbage or spill position** of both output maps (including guards), so the mask reproduces the zero borders the next 3x3 consumer needs;
- 100 runs from a zeroed arena, full-arena bitwise compare: 0 mismatches; 20 changing-input runs: worst 4.4e-3, 0 non-zero border values;
- 1357 us for the two layers (679 us/layer, ~0.89 TOPS at M=2048, K=1152).
This is the first hardware run of the complete per-layer mechanism: tap walk + fp32 accumulate + bias tile + table SiLU + bf16 + in-epilogue re-zero, chained through the arena.
Not yet covered: the emulator's golden tensors regenerated with BLK = 512 (this test used a direct CPU conv), a slotted narrow producer (pitch > C, tile-granular drain), a layer with C_out = 48,
N_pad > 128 (R-way split), stride-2 / resize / pool / Add / Concat on hardware in the same dispatch, and the full table with taps.

### Residual Add as channel slots + duplicated weight rows (`tools/xdna1/add_linear.py`, `layout_emulator_add_slots.py`)
`core_dma_channels_in = 2` (A and B already use both), so a second input stream into the epilogue cannot be placed, and every Add sums activated tensors, so it cannot fold into a
producer's GEMM. Since conv(x + y) = conv(x) + conv(y), the Add can instead be stored as adjacent channel slots [x | y] with the consumer's weight rows duplicated.
- CPU check: **all 30 Adds (outside the head) have only linear consumers** (30 3x3 convs and 30 1x1 convs, through Concat/Resize/AvgPool where present; 0 non-linear), chains go up to 3 terms.
- Emulator (Add as slots, Concat-like planning, logical-channel index per stored channel, weights gathered with `w[:, li]`): with exact-width drains (`DRAIN=none`) fp32 on 2 frames
  gives **every layer <= 3.4e-5 and IoU 1.000**, so the arithmetic is right. Cost: conv MACs grow **14.9%** (3.31 vs 2.88 GMAC, dense-grouped counting).
- Two problems found. (1) With tile-granular padded drains the nested Add/Concat regions clobber already-written slots (8 violations, errors O(1)): slot widths need to be multiples
  of 32 (pad channels with zero weight rows) or an order guarantee. (2) **43 3x3 convs (and 14 1x1) now read from a slot** (pixel pitch != own C; it was 2 3x3 readers before), because
  the summand `x` is also the block's 3x3 input. Those 3x3 readers lose "3*Cin contiguous": options are draining `x` twice (own contiguous region + slot, +1 C BD per row block and
  one extra write of that tensor) or reading the full pitch with zero weight rows (K and MACs x pitch/C on 43 large layers, ~+40% frame GEMM). Drain-twice looks right; not built.

### A fed from 2 shims on the tap layers (`conv3x3_pair.py --a-shims 2`)
Three fills per step are enough (one per dy covering both row blocks: sizes (3*Cin/32, 2m, 32); instruction stream 25.6 KB vs 34.6 KB), correctness identical (layer errors 3.9e-3 / 1.9e-3, 0 non-zero border
values, 50 runs 0 mismatches), but **829 us per layer vs 578 us with 4 A shims (+43%)** on the 40x40x128 3x3 pair: the 3x3 layers move 9x the A data and become A-bandwidth-bound.
So `a_shims = 2` (which is what frees a column-2 copy path) cannot be used for the whole frame; 81 of the 139 layers are 3x3. The in-dispatch-copy plan conflicts with tap-layer
speed; options to price: (a) a_shims = 4 GEMM xclbin plus a separate copy xclbin, ~10 copy dispatches + 11 GEMM segments per frame (host CPU ~1.7 ms at ~80 us per dispatch, plus
hw-context switch cost, unmeasured); (b) a_shims = 2 for everything (~+43% on 3x3 layers); (c) a second GEMM xclbin variant with 2 A shims + copy fifo used only for the few layers
adjacent to copies; (d) CPU strided copies (~4.5 MB per frame, but the NPU must finish the producing layer first, so dispatches split anyway).
(Run-to-run noise: the same 4-shim pair measured 679, 578 and 563 us/layer in three sessions on this loaded host.)

### Steady state without re-zeroing the arena
`bench_pair.py` with `ZERO_ONCE=1`: arena zeroed once at allocation, then **300 frames with changing inputs**, no further zeroing: worst per-layer rel err 5.1e-3, **0 non-zero border/spill
values on every frame** (both 3x3 layers). The in-epilogue mask is the only re-zero and works in steady state.

### Tap-walk cost at m=128 and a rough frame figure (same session, one-shot; this host is loaded and run-to-run noise is ~10-15%)
K=9*Cin GEMM proxy with the epilogue core (`whole_array_table_epi.py`, table `2048:1152:128` x2, m=128): **1.10 ms for two layers (550 us/layer)**; the tap pair (`conv3x3_pair.py`, 4 A shims): **1355 us
(677 us/layer)** => the three-fill tap walk costs **~+23%** per 3x3 layer at m=128 (it was +16-20% at m=64 without the epilogue). Rough frame figure, not a measurement: the 22.6 ms
GEMM-shaped table with ~+23% on the 81 3x3 layers (roughly three quarters of the time) is ~26-27 ms, plus ~1-2 ms for the extra MACs of the Add-as-slots scheme (+14.9% conv MACs on 30
layers' consumers), plus ~1.4 ms of stride-2 copies (if they run in-dispatch at 3.2 GB/s) and the layer-0 host path: **on the order of 30 ms per frame (~33 fps)** if the copy strategy does not
cost more than that. Still unmeasured as one dispatch: everything above together on the real table.

### Copy strategy measured: segmented dispatches (`copy_design.py`, `bench_segmented.py`, `bench_switch.py`, `bench_hostcopy.py`)
**Separate copy xclbin: ruled out.** Creating the copy design's hw_context while the GEMM context is live fails (`DRM_IOCTL_AMDXDNA_CREATE_HWCTX ... err=-19 No such device`): the 4-column GEMM
design leaves no free column, so designs cannot coexist. Switching means dropping one context and creating the other: hw_context + kernel creation 0.7 ms (GEMM) / 0.4 ms (copy), but the first
dispatch after the switch costs **3.10 ms vs ~1.3 ms steady** for the GEMM design (+0.12 ms for the copy design); with ~10 copy points per frame (20 switches) that is roughly 30 ms of switching
overhead per frame, i.e. a whole frame. **Same-context segmentation with host-side copies: viable.** Through `bo.map()` (mapped buffer), a 0.83 MB strided copy takes 0.031 ms (plane split) / 0.017 ms
(re-layout), ~27 GB/s. Frame-shaped pattern on the tap pair's design (11 same-context GEMM dispatches, 10 host copies between them, `sync` of the touched ranges, 30 frames):
11 segments back to back **12.52 ms wall / 0.71 ms CPU**; with the 10 copies **13.75 ms / 2.03 ms CPU**, i.e. copies + syncs add **1.24 ms wall and 1.32 ms CPU per frame** (the syncs, not the
memcpy, dominate: I synced 1.66 MB per copy where less would do). Dispatch cost ~65 us CPU each. At 30 fps that is ~6% of one core (2.03 ms), at 20 fps ~4%; narrower syncs should lower it.
Compared with feeding A from 2 shims (+43% on tap layers, ~+10 ms per frame) the segmented plan costs ~+1.2 ms of copies plus per-segment fixed overhead (~0.13 ms x 11); it needs
the NPU to be idle during each copy (copies depend on the producing layer, and the next layer on the copy).
Not verified: numerical correctness of the copy-between-dispatch scheme on real layers (the benchmark times the pattern with random data), and cache coherence/visibility rules of `host_only` BOs
beyond the sync calls used.

### Segmentation mechanics proven on hardware (`kernels/conv3x3_seg.py`, `bench_seg_pair.py`)
The earlier benchmark replayed one 2-layer dispatch 11 times and did not exercise segmentation. Changes: the core no longer loops over layers (the worker body already repeats, one layer per
barrier arm, so core code does not depend on how many layers a dispatch covers) and a `--segment a:b` option emits only layers [a, b) in the runtime sequence.
- xclbins built for the full table, layer 0 only, layer 1 only and a 3-layer table are all **200,431 bytes and differ in 66-67 bytes** (header/identity fields near offsets 0x128-0x1af, a few metadata bytes
  around 0x2fa30 and 0x304xx); the ~200 KB design content is the same. Only the instruction streams differ (34.6 / 17.1 / 17.1 / 52.2 KB). So one xclbin and one hw_context serve any segmenting.
- Hardware run: one context, one xclbin; dispatch 1 = layer-0 stream, a host round trip of layer 0's output region through the mapped buffer (`sync` from device, copy, `sync` to device), dispatch 2 = layer-1
  stream. Results identical to the single-dispatch pair: layer errors 3.9e-3 / 1.9e-3, edge pixels fine, **0 non-zero border/garbage/spill values**, 100 runs with 0 mismatches, 20 changing-input runs worst
  4.4e-3; same with the xclbin from the other build (control). `xrt-smi` healthy.
- Switching instruction streams inside one context costs **nothing**: layer-0 stream 717 us repeated vs 634 us interleaved with layer 1's stream, layer-1 stream 673 vs 650 us. The 3.1 ms first-dispatch penalty
  measured earlier belongs to context creation / design load, not to a change of program.

### Cost and necessity of `sync` (`bench_sync.py`)
`sync` is cheap: 0.3 us for 64 B and 4 KB, ~1 us for 64 KB, **16-18 us for 1.66 MB** (both directions), so the earlier ~100 us per copy was mostly Python overhead, not sync (memcpy 17-31 us for 0.83 MB). Whether
syncs can be dropped: reading device-written data through the mapped buffer **without** `FROM_DEVICE` sync returned stale data in **1 of 60** runs, so the device->host sync is required; host->device writes
through the map without a sync gave 0 mismatches in 120 checks, but both syncs are cheap enough to keep. (A native worker also removes the Python/numpy overhead in the copy loop.)

### CPU accounting restated (per frame, not one percentage)
Measured: 11 dispatches + 10 host copies in Python = 2.03 ms CPU (0.71 ms dispatches at ~65 us each, 1.32 ms copies + syncs + numpy overhead). Not yet measured natively: input conversion into parity planes (numpy took 2.5 ms;
native C++ for 307k elements is expected to be a few hundred us), head decode (0.16 ms in numpy), ZMQ handling. A realistic native total is ~1.5-3 ms of CPU per frame, against ~47 ms of CPU per frame for the
model on one CPU thread (about 15-30x less CPU) and ~60 ms of CPU-thread time with 4 threads (15.4 ms wall x 4): that is the real measure of "freeing CPU". As a share of one core that is 2.5-6% at 20-30 fps and <2% at Frigate-typical
5-10 fps. The earlier single assumed gate (>= 30 fps at < 5% of a core) is therefore borderline at 30 fps and comfortably met at lower frame rates; report CPU-ms per frame and the fps range, not one number.

### 3x3 readers of channel slots: a 4-D walk, no extra fills and no drain-twice (`kernels/conv3x3_pitch.py`, `bench_pitch.py`)
The earlier concern (a 3x3 reader of a slot at pixel pitch P != Cin loses "3*Cin contiguous", needing 9 fills or a second drain) is solved by making dx its own outer dimension: for each dy, one fill
with sizes `(3, Cin/32, m, 32)` and strides `(P, 32, P, 1)` from element offset `base + P*(O - 2 + (dy-1)*Wp + blk*m) + c0`. It emits [dx][channel chunk][row][col] order, matching weights packed
[dy][dx][c], keeps 3 fills per row block, and passes `device.dma_bd_fits` for the shim. Also found: `_rebase` kept the *dense* strides of `tile_matrices` (row stride N for C), which is silently wrong
for any pitch != N (the dense C tap printed stride 128 where the pitch-256 region needs 256), so C drains and A walks are now built explicitly from (region base, pitch, channel offset).
Hardware (m=128, 4 A shims): layer 0 drains into **channels [128, 256) of a pitch-256 region**, layer 1 reads it with the 4-D walk: layer errors 3.9e-3 / 1.9e-3 (identical to the pitch-128 pair),
0 non-zero border/garbage/spill values and **no stray writes in the other 128 channels**, 100 runs 0 mismatches, 20 changing-input runs worst 4.4e-3, **666 us/layer** (vs 677 us dense), `xrt-smi` healthy.
Consequence for residual Adds: the 43 slot readers need no workaround, so the Add-as-slots plan costs only the duplicated weight rows (+14.9% conv MACs) plus a pitch rule for the padded drains.

### One xclbin for dissimilar segments (`kernels/unified_gen.py`, `axlf_diff.py`)
`unified_gen.py` is a generator whose layer table lives only in the runtime sequence: per layer `kind (t = 3x3 taps, p = 1x1) : H : Cin : N : mode : in_buf : in_base : in_P : in_c0 : out_base :
out_P : out_c0 : weight_offset`, explicit region descriptors, 1x1 walks with an A repeat for R = N/128 n-passes, 3x3 layers require R = 1 (2 stride-2 layers need splitting); the core is
`barrier -> RTPs -> tiles` with no layer loop and no table-dependent parameter. Compiled three variants from one full table [3x3 40x40x128->128, 1x1 20x20 128->256 (R = 2)]: segment 0 only, segment 1
only, both. All three xclbins are **200,431 bytes**; mapping every differing byte to the axlf section table (`topology_main` 88 B, `partition_main` 194,392 B at 0x338, four small metadata
sections): 66-67 bytes differ, 50-51 in the header / trailing identity fields (unique id, timestamp, uuid) and **16 bytes inside `partition_main` at 0x2fa30..0x2fa3f**. CORRECTION on what
those are: two builds with identical arguments are **byte-identical (0 differing bytes)**, so the build is deterministic and the 16 bytes (and header ids) are *derived from the design inputs*
(a content hash of the generated design incl. the instruction stream), not clock noise. The rest of the 194 KB partition (PDI, core ELFs) is identical across tables, and hardware showed the
xclbins interchangeable (an instruction stream built for one xclbin ran correctly on another build's xclbin), but to be safe the executor uses **one xclbin built once** and takes only
instruction streams from other builds. So there is no per-layer PDI / core-ELF difference visible: one xclbin and one hw_context serve any segmenting (hardware correctness of dissimilar segments is part of the layer-by-layer harness below).

### Narrow N: real width per layer, pad-only tiles drained into a scratch sink (`unified_gen.py` field 13 `Nreal`, `sink_base`, `bench_narrow.py`)
Every layer drains four 32-wide column tiles (N_pad = 128 x R); the plan gives own regions pitch up32(C) (64 for N=48, 32 for N=18), so a 128-column drain would run into the next pixels (84 layers
have pad-only tiles, 35 a partial tile). Fix, entirely in the runtime sequence: per layer carry N_real; for each shim column, passes whose n-tile `[(j*cols + col)*n, +n)` starts at or past N_real
drain into a scratch sink region (so cores never see backpressure and the A broadcast is untouched), the rest drain into the layer's region; partial tiles drain at the full 32 columns into their own
up32 padding (the zero weight columns and zero bias make the pad channels exactly 0). Hardware (m=128): layer 0 = 3x3 128 -> **48 real channels** into a pitch-64 region (col 0 real, col 1 partial 16 + 16 pad, cols 2-3
pad-only to the sink), layer 1 = 3x3 reading it as 64 stored channels (zero weight rows for 48..63) -> 128: errors **2.5e-3 / 3.5e-3** (edges 1.3e-3 / 1.8e-3), **0 non-zero values in the pad channels 48..63 or at any
border/garbage/spill position**, 100 runs 0 mismatches, 20 changing-input runs worst 5.1e-3, warning-free. Timing in the same session: 1005 us for the pair vs 1494 us for the dense pair (layer 1 has K = 576).
Not yet needed / built: a partial second pass (N = 192 -> 256, R = 2) splitting each column's drain into per-pass taps (the current code already splits real vs pad passes by `jr`), and the stride-2 layers' split.

### Mask as runtime column bounds, shared-border layout, and the stride-2 `s` kind on hardware (`kernels/unified_gen.py`, `bench_s.py`, `tools/xdna1/plan.py`)
- The epilogue kernel's border rule is now `valid = c_lo <= r % wp <= c_hi and r < hwp` with `c_lo`, `c_hi` RTPs (11 -> 13 kernel arguments): std layout (wp = W + 2, rows start at data (0,-1)) uses (1, W);
  the shared-border layout (wp = W + 1, rows start at data (0,0)) uses (0, W-1). Regression on hardware (unified generator, two std 3x3 layers, m=128): layer errors **3.9e-3 / 1.9e-3 (identical to before)**,
  0 non-zero border values, 60 runs 0 mismatches.
- Layer kind **`s` (3x3 stride 2 from parity planes)**: for each dy one fill with sizes (3, Cin/32, m, 32), strides (P, 32, 2P, 1) (two pixels per output row) from the odd-row plane O' at `2r` (dy = 0), the even-row
  plane E at `2r` (dy = 1) and O' at `2r + Wp_in` (dy = 2); output in the shared-border layout (Wo + 1 pitch). Hardware: host-built planes of a 40x40x128 std map, one `s` layer -> 20x20x128: max rel err **2.4e-3**
  (edges 2.4e-3), **0 non-zero values at any border / garbage / spill position**, 60 runs 0 mismatches, 20 changing-input runs worst 2.7e-3, warning-free, 354 us per layer. This is the first hardware run of the
  stride-2 addressing (2r / 2r + Wp_in) and of the shared-border layout with the new mask bounds.
- **`tools/xdna1/plan.py`** is now the single owner of the map geometry (`geo`, `m_pad`, `pix_count`, `max_tap_pixel`) and of the layer-spec format (`LayerSpec`, `table_str`); `unified_gen.py` imports `geo` from it (the refactor produces a
  byte-identical instruction stream). `tests/unit/test_xdna1_plan.py` (hardware-free, part of `make test-unit`) pins the geometry to the hardware-verified layouts (std 40: Wp 42, O 87, M_pad 2048; shared 20: Wp 21, O 44, 512 rows),
  checks every tap of every level stays inside the allocated map (levels 10..160, both layouts, m = 64 and 128) and that valid rows never include a border column. Still to move into plan.py: region allocation, slot widths,
  the packed W blob, the emulator's per-layer golden ops, and `alloc_table.json` emission.

### Reproducibility: build and bench from the fork tree
The generators and benches no longer depend on scratch-container paths: `unified_gen.py` imports `plan.py` and finds the epilogue source (`kernels/aie/mm_bias_silu_bf16.cc`) relative to its own file; the benches load
`silu_sigtable.npy` (and the sweep data `silu_npu_sweep.npz`, 0.7 MB) from `tools/xdna1/`. Verified by mounting the fork into the dev container and rebuilding two earlier designs from it: the **instruction streams are
byte-identical to the scratch builds** and `bench_s.py` run from the fork passes; the xclbins differ only in the identity-derived bytes (55 header bytes + a 16-byte block in `partition_main`, shifted a little because the build
path strings differ), as established above.

### Shared-border layout for stride-1 layers (`bench_st.py`)
One dispatch: stride-2 `s` layer (host-built parity planes, 40x40x128 -> 20x20x128, shared-border output) feeding a **stride-1 3x3 `t` layer on the shared-border layout** (Wp = W + 1, rows start at data (0,0), mask bounds (0, W-1)):
layer errors **1.4e-3** (edges 1.4e-3) and **2.0e-3** (edges 9.8e-4) against the CPU reference, **0 non-zero values at any border / garbage / spill position of either map**, 60 runs 0 mismatches, 20 changing-input runs
worst 4.3e-3, 547 us for both layers, warning-free, `xrt-smi` healthy. This exercises the two shr-specific cases: column 0's left neighbour is the previous row's border pixel (zeroed by the mask) and row 0's top neighbour is the
never-written top border row. **Decision: every level after a stride-2 stays in the shared-border layout; the four shr -> std re-layout passes disappear** (host passes left: 4 plane splits fused with their AvgPool, 2 resizes, the SPPF
max-pools; concat inputs at a level are all in one layout). `plan.py` now also owns the parity-plane geometry (`plane_pix`, `max_plane_pixel`) with bounds tests (tests/unit/test_xdna1_plan.py, 9 tests).

### First real layers on hardware: the 80x80 block `/m/model.2` with real weights and a real frame (`tools/xdna1/block_plan.py`, `inject_block.py`, `plan.py`)
`plan.py` gained the host numerics every harness shares (bf16 rounding, the measured table SiLU with exact saturation outside the table, `pack_weights` for the epilogue core's (K+32) x N blob with the bias tile, zero rows/columns for padded
channels, `golden_layer` = float64 reference from bf16 weights + table SiLU), all unit-tested (tests/unit/test_xdna1_plan.py, 14 tests, part of `make test-unit`). `block_plan.py` plans the RepNCSPELAN4 block at the 80x80 shared-border
level (Wp 81, 6990 pixels per map, M_pad 6656 rows): cv1 1x1 64->64 -> concat region [Y(64) | a(32) | b(32)] at pitch 128, cv2 3x3 on the Y1 slice (channels 32..63 of the concat region, 4-D walk), cv3 3x3 on a, cv4 1x1 on the whole
concat region -> own region (pitch 64); every layer drains its real width and sends pad-only tiles to the sink. Built from the fork tree: the chain (161.6 KB) and four per-layer instruction streams, all warning-free; xclbins differ
only in identity bytes. `inject_block.py` (run under `timeout`, device healthy afterwards): **inject mode** writes ORT's golden activations (bf16) into every region a layer reads, zeroes that layer's own output channels, runs only that layer's
instruction stream (same xclbin and context), and compares with the float64 reference built from the golden inputs, also counting any change outside the layer's output channels and any non-zero value at a border/garbage/spill position.
Result on the real frame 000000000139 (80x80, m = 128): **L0 1x1 64->64: 2.0e-3, L1 3x3 32->32: 3.6e-3, L2 3x3 32->32: 3.1e-3, L3 1x1 128->64: 1.5e-3 (vs ORT fp32: 5.1e-3 / 3.6e-3 / 6.3e-3 / 6.0e-3), 0 stray writes, 0 non-zero at borders/spill.**
**Chain mode** (one dispatch from the golden block input only): per-layer error vs the reference fed by the device's previous layer 2.0e-3 / 3.6e-3 / 3.1e-3 / 3.0e-3, block output vs ORT fp32 **6.0e-3**, 0 non-zero border values in the concat and output maps,
**20/20 identical re-runs without re-zeroing the arena**, **2.77 ms (p50; min 2.68 ms) for the four layers at 80x80**. A reference bug found on the way: layer 0's pre-activation reaches -80 and +30.5 (1,116 elements beyond the table's +-24), where the first reference
returned 0; the device was right (matches ORT), so `silu_npu` now falls back to exact SiLU outside the measured table (unit-tested). This is the first end-to-end evidence on real layers: slot reader (3x3 on a channel range of a concat region), narrow N
(64, 32 real channels), 1x1 over a concat region, and the shared-border layout, all with the in-epilogue mask as the only re-zero.

### Whole-model plan, static checks and a CPU executor (`plan_model.py`, `plan_exec.py`, `check_plan_exec.py`, `eval_plan.py`, `postproc.py`)
Following the review, everything is now one **shared-border** layout (std stays for tests only) and the plan owns every address.
- **Walks in one place.** `plan.a_walks` / `plan.c_walks` build every A fill (kinds `t`, `s`, `p`) and every C drain (real tiles and pad-only tiles to the sink); `unified_gen.py` calls them and also runs `plan.check_layer` on every spec while
  compiling, so what is checked is what is emitted. The refactored generator reproduces **all seven hardware-verified instruction streams byte-for-byte** (the model.2 chain and four layers, the stride-2 layer, the stride-2 + shared-border pair).
- **`plan_model.build(onnx_model, m)`** derives from the graph: stored->logical channel maps `li` per tensor (every slot rounded up to 32, pad channels = -1; Add stores [x | y] with the same logical channels twice; Concat concatenates; Slice/Split are
  32-aligned contiguous views, asserted), slot assignment into parent regions (Slice sources inherit), region pitches, arena bases, parity-plane regions for the stride-2 convs, per-layer `LayerSpec`s (R-split of the two N>128 stride-2 3x3 layers
  into N=128 entries, identity mode for the 6 head convs, dense block-diagonal expansion of the grouped convs, `stored_weights` for duplicated Add rows and zero pad rows), host passes and the NPU segments. Real model: **209 stored tensors in 90 regions,
  0 copy fallbacks, 140 NPU layer entries (6 `s`, 50 `p`, 84 `t`; layer 0 special), 7 NPU segments, 8 host passes (1 plane split, 3 average-pool plane splits, 3 max-pools, 2 resizes), arena 31.7 MB, weights 22.7 MB (bf16, incl. duplicated Add rows).**
- **Static check (hardware-free, `make test-unit`):** every layer's A walks / C drains (real + sink) stay inside their buffers, `c0 + Cin <= P`, drained spans (up32) stay inside the pitch, slots of different tensors never overlap and fit the pitch.
  Whole model: **0 errors**. `tests/unit/test_xdna1_plan_model.py` (synthetic graph with Add/Concat/Slice/head always; the real-model check when `MODEL` points at the ONNX) plus `test_xdna1_plan.py`; the unit suite passes (562 tests).
- **CPU executor (`plan_exec.py`)** runs the whole plan through one flat arena exactly as the hardware would: the plan's own A/C walks (numpy `as_strided` on the arena), packed weights with the bias tile, epilogue (bias + table SiLU + bf16 + border mask),
  parity planes with the fused 2x2 AvgPool (last row/column zero), max-pool, nearest resize; layer 0 is computed on the host for now. **fp32 mode, real frame: all 138 compared tensors within median 1.05e-6 / worst 2.05e-5 of ORT fp32**
  (so every address, slot, duplicated Add row, R-split, narrow-N pad channel and host pass in the plan is right). **Detections** (`eval_plan.py`, head decoded by ORT from the six head-conv outputs): fp32 3 frames IoU 1.000; **bf16 weights/activations
  + table SiLU, 50 frames: 46/46 reference detections matched, IoU mean 0.997 / min 0.987 / p10 0.994, |score delta| mean 0.003 / max 0.009** (same quality as the earlier emulator, now through the real plan).

### Hardware: every layer of the whole-model plan, inject mode (`inject_plan.py`, `build_layers.sh`, log `docs/xdna1_inject_all_layers.log`)
For each plan layer the CPU executor supplies the full arena **before** the layer (upstream layers, parity planes and the other host passes applied) and **after** it; the device runs only that layer's instruction stream (one xclbin, one context; the full 140-entry table,
`--segment l:l+1`, all 140 streams build in ~35 s, warning-free) on the before-arena, and the whole 31.7 MB arena is compared: exact equality outside the layer's own output channels (stray writes), numerics inside (relative to the layer's max), and exact zeros wherever the
CPU result is zero (border / garbage / spill / pad channels). Result on a real frame (000000000139.jpg), `timeout`-wrapped, `xrt-smi` healthy: **all 140 layers PASS: worst layer error 5.6e-3 (bf16 level), 0 stray writes, 0 non-zero values where the CPU is zero.**
This covers every kind and path of the real model on hardware: 1x1 (50), 3x3 (84) and stride-2 (6: parity planes, the three AvgPool-fused plane splits, the two R-split entries at N = 192 / 256), the 1x1 layers with two n-passes (N = 192 / 256: mask row formula with rn = 2 and the per-column pass split),
the grouped convs as dense block-diagonal weights, the consumers of residual Add sums with duplicated weight rows (3x3 and 1x1), narrow N (18..96 real channels, partial tiles), the head convs in identity mode (N = 64 at 1e-4 level; N = 18 bit-exact), at levels 80 / 40 / 20 / 10 (layer 0 and the host passes remain on the CPU).
**Per-layer timing (p50 of 9 dispatches each, incl. ~128 us fixed dispatch overhead):** sum over the 140 layers = **50.9 ms** (min 47.1 ms). A chained segment does not pay the overhead per layer (check: the four model.2 layers sum to 3.35 ms here, minus 4 x 128 us = 2.83 ms, vs 2.77 ms measured as one dispatch), so the
**fused NPU time for the 140 layers is about 29.6-33.4 ms**, before layer 0 on the NPU (~3 ms expected, one large stride-2 layer) and the host passes (~1-2 ms of copies, ~7 segments). By level: 40x40 3x3 layers 15.1 ms (32 layers, ~470 us each), 20x20 3x3 9.6 ms (32 layers, ~300 us), 40x40 1x1 6.5 ms, 10x10 3x3 5.6 ms,
20x20 1x1 4.6 ms, 10x10 1x1 3.3 ms, 80x80 layers ~4 ms (5 layers); slowest single layers are the 80x80 3x3 / stride-2 ones (~1 ms). Overall that is **roughly 35-38 ms per frame (~26-28 fps)** unless the small-M layers are tuned; at levels 20 and 10 each layer is one tile per core and costs ~170-250 us net, which looks latency-bound (awaited A/B fills, one K loop per core)
rather than bandwidth-bound; ideas to test: removing the per-fill waits where safe, fewer/larger layers per segment, smaller tiles at small levels.

### The whole frame on hardware: 7 NPU segments + CPU host passes (`build_segments.sh`, `run_frame_hw.py`)
The plan's 7 segments are built from the one 140-entry table (`--segment a:b`, one shared xclbin, instruction streams 5.8-489 KB, all warning-free). `run_frame_hw.py` runs a frame as: layer 0 on the CPU, then for each plan step either a CPU host pass (parity-plane splits with the fused AvgPool, max-pools, resizes) on the
arena or one NPU segment dispatch (one hw_context, one xclbin, a different instruction stream per segment), then decodes the head from the six head-conv outputs with ORT and compares detections with ORT fp32. **8 real frames: 9/9 reference detections matched (IoU > 0.5), IoU mean 0.998 / min 0.995, |score delta| mean 0.004 / max 0.010, device healthy
afterwards.** Device time per frame (sum of the seven segment medians): **31.1 ms** = 3.59 (layers 0-4, the 80x80 level) + 6.43 (5-27) + 3.54 (28-51) + 3.81 (52-76) + 0.43 (77) + 4.18 (78-105) + 9.08 ms (106-139, the 40x40 neck and head); this agrees with the 29.6-33.4 ms fused estimate from the per-layer timings.
This Python harness is not optimized (it converts and copies the whole 31.7 MB arena around every host pass: ~612 ms of host time per frame), so it demonstrates correctness and NPU time, not host CPU cost.

### Host side on a mapped buffer (`run_frame_fast.py`)
The same 7-segment frame, but the arena lives in one mapped buffer and each host pass converts (bf16 <-> fp32) and range-syncs only the regions it reads and writes. **8 frames: 9/9 detections, IoU 0.998 (unchanged). Median per frame: device 32.0 ms | all host passes + syncs + head readback 15.7 ms (plain numpy, unoptimized) |
layer 0 on the CPU 25 ms (numpy fp64 loop) | layer-0 push 1.1 ms** (was 612 ms of host time with whole-arena copies). So today ~74 ms/frame wall with ~41 ms of CPU work in Python/numpy; layer 0 is the largest remaining host item, so moving it onto the NPU (one more stride-2 layer, ~3 ms device) is the next step and would leave
roughly device 35 ms + ~16 ms host passes (numpy; a native implementation should be several times cheaper).

### CPU core-time (the go/no-go for the offload goal) (`run_frame_fast.py`, `bench_ort_cpu.py`)
Method: per-frame CPU of the whole pipeline (layer 0, host passes, syncs, device waits, ORT head decode; the ORT reference run excluded) via `time.thread_time()` / `process_time()`, single-threaded BLAS/ORT with ORT spinning disabled. A first measurement read 850 core-ms per frame and 210 core-ms
"during the waits": that was **ORT / BLAS worker threads spinning** (process-wide CPU time), not the NPU wait; with spinning off the numbers below hold.
- **`r.wait()` blocks, it does not spin: 0.7 core-ms per frame over all 7 waits** (32 ms of wall). The 32 ms of NPU time is free CPU time.
- **Whole pipeline today (Python/numpy, layer 0 still on the CPU): 39 core-ms main thread / 43 core-ms process per frame** (wall ~70 ms: device 31, host passes 14, layer 0 20, head decode and the rest).
- ORT CPU baseline (same model): **1 thread 47 core-ms (47 ms wall); 4 threads 62-65 core-ms (16-20 ms wall); 8 threads 87-96 core-ms (12-18 ms wall)**; ORT's own spinning is not what makes it expensive, the parallel overhead is.
- So the NPU path is already **~1.1x cheaper than ORT 1 thread and ~1.5x cheaper than ORT 4 threads in core-ms**, before layer 0 moves onto the NPU (-20 ms) and before any native host code; with layer 0 on the NPU the pipeline is ~19 core-ms (about 2.5x cheaper than 1-thread ORT, ~3.3x vs 4 threads), at ~50 ms wall.
- Per-frame arena clear (`dev16[:] = 0`, 31.7 MB sync + `ex.arena[:] = 0`) is **not needed: head outputs are bit-identical on all 8 frames without it** (zero once at startup); NOCLEAR is now the default path to use (the flag stays to re-verify).

### Layer 0 on the NPU
Layer 0 (3x3 stride 2, Cin = 3, 320x320 -> 160x160x32) is now an ordinary `s` layer: the image is split by the host into row-parity planes with a **32-element pitch (3 real channels, the other 29 stay zero and are written once)**, weights stored with 29 zero rows (K = 288, 9x more MACs than needed, which is
irrelevant at this size). New host pass `planes_img` (written straight into the mapped buffer, only the 3 real channels per pixel). The plan is now **141 layer entries in 8 segments** (layer 0 is its own segment: its output needs the host plane split for layer 1), arena 38.4 MB, weights 22.8 MB; static check 0 errors; fp32 CPU executor unchanged (worst 2.05e-5 vs ORT), bf16 plan 10 frames 11/11.
Hardware: inject test of layer 0 PASS (err 3.4e-3, 0 stray, 0 non-zero-where-zero), **3.08 ms** (p50; min 3.02) for the 160x160 layer.
**Whole frame (16 real frames, `run_frame_fast.py`, 8 NPU segments): 13/13 detections matched, IoU mean 0.998 / min 0.993, |score delta| max 0.009. Wall 54.6 ms per frame (~18 fps; NPU 34.3 ms, host passes + syncs + head readback 16.9 ms), main-thread CPU 21.1 core-ms (process 25.0), of which 1.0 core-ms during the device waits.**
Against ORT on this CPU: **47 core-ms (1 thread) / 62-65 core-ms (4 threads, 16-20 ms wall) -> about 2x cheaper than 1-thread ORT and ~2.8x cheaper than 4-thread ORT in process core-ms (system-wide check below)**, still with the host passes and head decode in plain numpy/ORT. Latency is ~3x ORT's 4-thread wall time, i.e. a CPU-offload trade, not a speed-up.

### System-wide CPU, clear check and soak (`measure_system_cpu.py`)
- **Clear vs no-clear on the 141-layer plan: head outputs bit-identical on all 8 frames** (the plane pad rows/columns that `planes_img` does not write stay zero from the startup clear), so the per-frame clear stays removed; zero the arena once at allocation.
- **`/proc/stat` system-wide busy time is unusable on this host**: even idle it burns 2.4-4.4 cores of unrelated load, varying between windows, which swamps a ~25 core-ms/frame signal (it returned negative values for the NPU path). Replaced by (a) own-process CPU (user + system, includes the syscall time of
  ioctls and waits) and (b) CPU of all kernel threads (`kworker`, `ksoftirqd`, `irq/*`: where driver submit/completion work would show up; container run with `--pid=host`), net of an idle window of the same length. 300 frames x 3 interleaved repeats, production path only (no ORT reference, no dumps),
  head decode = ORT 1 thread without spinning + NMS, BLAS threads 1.
- **Result, medians:** NPU path **21.9 core-ms/frame in the process + 0.8 core-ms in kernel threads (noise range -2.8..+3.0)** at 55.5 ms wall; ORT 1 thread 45.9 (+0.8) core-ms at 46.0 ms wall; ORT 4 threads 62.6 core-ms at 20.2 ms wall.
  **So the NPU path uses ~2.0x fewer core-ms than 1-thread ORT and ~2.8x fewer than 4-thread ORT (>= 1.8x / 2.5x even if all of the +3 core-ms upper bound of kernel-thread noise were real), at roughly 1-thread-ORT latency (55 vs 46 ms), i.e. about half the CPU for the same latency.** Driver-side CPU is not a significant cost.
- **Soak (900 frames over the run, 8 segments): no drift** (every segment's first-third and last-third medians are equal to 0.01 ms), p99 within ~25% of the median (e.g. the 9.0 ms segment: p99 9.8 ms), `xrt-smi` healthy afterwards.
- Production requirements for the sidecar: zero the arena once at buffer allocation (XRT does not promise zeroed buffers); head-decode ORT single-threaded with `session.intra_op.allow_spinning=0`; BLAS/OpenMP threads set to 1 (env or threadpoolctl) in the worker launch, otherwise spinning worker threads inflate CPU by tens of times
  (the 850 core-ms artefact); block on the NPU (the XRT wait blocks, 1.0 core-ms per frame over eight waits).

### Host passes: profile and native implementation (`profile_host.py`, `hostpass.c/.py`, `test_hostpass.py`)
Profile of the numpy host passes (median ms/frame, 11 passes + head, 18.4 ms total): **range syncs are negligible (<= 0.15 ms per pass, 0.4 ms in all)**; the cost is numpy compute (~11 ms: per-channel Python loops in the stored<->logical maps, fp32 temporaries) and bf16 <-> fp32 conversion (~5 ms). Per pass: planes_img 0.9, planes 2.7,
planes_avg 2.2 / 1.6 / 1.1, maxpool 1.3 / 0.8 / 0.8, resize 1.4 / 2.7, head readback + unpack 1.6, ORT head decode 1.3, NMS 0.1.
**Native passes** (`hostpass.c`, gcc -O3 -march=x86-64-v3, ctypes front end): all passes work in place on the bf16 arena (no fp32 detour): parity planes with the fused 2x2 AvgPool, image planes, 5x5 max-pool, nearest resize (the channel gather for Add duplicates / pad channels is a per-slot index vector), and head unpack straight to NCHW float32.
**Bit-exact with the numpy executor on every host pass of the real plan, including whole-destination-range comparison (no stray writes), and on all six head unpacks** (`test_hostpass.py`; `tests/unit/test_xdna1_hostpass.py` runs it when gcc and `MODEL` are present).
**Result (300 frames x 3 interleaved repeats, production path, own-process CPU / kernel threads / wall):**

| path | own-process core-ms | kernel threads | wall ms/frame |
|---|---|---|---|
| NPU, numpy host passes | 22.0 | 0.5 | 55.5 |
| **NPU, native host passes** | **6.0** | **0.9** (noise range -0.3..+2.0) | **39.4 (~25 fps)** |
| ORT 1 thread | 45.8 | 0.5 | 45.9 |
| ORT 4 threads | 58.8 | -0.3 | 18.9 |

**The NPU path now uses ~7.6x fewer core-ms than 1-thread ORT and ~9.8x fewer than 4-thread ORT, at lower wall latency than 1-thread ORT (39 vs 46 ms).** Detections of the native path vs ORT fp32: 3/3 on the 8 measurement frames (IoU 0.998, score delta <= 0.002); the numpy path it is bit-identical to matched 13/13 on 16 frames. Soak unchanged (no drift, p99 within ~25% of the median).
What remains in the 6 core-ms: ORT head decode ~1.3, NMS and unpacking ~0.5, range syncs ~0.4, Python overhead and the remaining native passes (~1 ms of C in total).

### Evidence for the native path, hardening, lint (`npu_pipeline.py`, `eval_native_hw.py`)
- **Frame-level equivalence on hardware (one process, one device, one arena): native host path vs numpy host path vs native again, 16/16 frames bit-identical head outputs.** This covers what the per-pass random-data test cannot: the native planes skip pad columns/rows and rely on the startup zeroing, the numpy executor rewrites them.
- **Native hardware path vs ORT fp32, 50 frames: 46/46 reference detections matched, IoU mean 0.997 / min 0.989 / p10 0.995, |score delta| mean 0.003 / max 0.011** (same as the emulator and the numpy path).
- `NpuPipeline` (`npu_pipeline.py`) is the core of a worker: plan + weights + segments + native passes + ORT head decode (1 thread, no spinning) + NMS; `describe()` lists the NPU segments and the **explicit CPU work** (10 host passes, head decode) for the manifest / status; the arena is zeroed once;
  **every dispatch waits with a timeout (`NpuTimeout`, 5 s default): a hung NPU raises instead of blocking** (recovery needs the user's sudo, never retried blindly). `planes_img` now reads Frigate's NCHW float32 directly (`hp_planes_img_chw`), no transpose. `hostpass.py` refuses maps wider than the C stack buffers (2048 channels).
- Lint: the CI command (`ruff check src recipes tools packaging tests schemas`) passes. `tools/xdna1/**` is exempt from E/I/UP (dense research-script style) and `tools/xdna1/kernels/**` also from F (adapted from mlir-aie examples) via per-file ignores in `pyproject.toml`; pyflakes findings elsewhere in `tools/xdna1` were fixed. `make test-unit`: whole suite passes.

### Power (the user's actual goal: less power and wasted compute on the Radeon 780M) (`measure_power.py`)
Sensor: amdgpu hwmon `power1_input` (label PPT) = socket power of the whole APU (CPU + GPU + NPU), readable without root (RAPL `energy_uj` is root-only). 20 Hz sampling, 20 s windows, 4 interleaved repeats, per-window median; the host carries unrelated load (idle 22.4-26.8 W between windows), so only differences between interleaved windows mean anything.
**Flat out (consistent across repeats):** idle 22.8 W; NPU path 26.7 W (**+3.9 W at 25.1 fps = 157 mJ/frame**); ORT 1 thread 34.3 W (+11.5 W at 21.1 fps = 546 mJ/frame); ORT 4 threads 43.2 W (+20.5 W at 49.4 fps = 414 mJ/frame).
So per frame the NPU path takes **~2.6x less energy than the best CPU configuration (ORT 4 threads) and ~3.5x less than 1 thread**, and draws a fifth of the extra power of 4-thread ORT.
**Paced at 10 fps (the realistic Frigate regime) is NOT reliable with this sensor**: marginal watts came out +4.6 (NPU), +7.2 (ORT 1), +2.9 (ORT 4), with ORT 4 threads below ORT 1 thread and the NPU above its own flat-out rate in one repeat; the SoC's own power states, background load and a ~1 s sensor response swamp 2-5 W differences.
Do not quote the paced rows. A proper paced number needs a quieter machine or the root-only RAPL counters (`sudo chmod a+r /sys/class/powercap/intel-rapl:0/energy_uj` per boot, user's call) or a wall-socket meter.
**Not measured: the 780M itself.** That is the comparison the user cares about and there is no GPU inference path on this host yet (Frigate's ROCm/MIGraphX ONNX detector would be the reference); the NPU path's +3.9 W at 25 fps is the number to compare against Frigate's GPU detector running the same model.
Framing note (from the user): the upstream maintainer's README is latency-focused; power and CPU offload are the user's goals for this fork and are not an upstream selling point. The NPU path's latency (39 ms/frame) is similar to 1-thread ORT and ~2x 4-thread ORT.

### Sidecar: the whole chain through the real manager (`npu_pipeline.py`, `plan_io.py`, `fxdna_worker_xdna1.py`, `compile_model.py`, `compiler/xdna1.py`, `e2e_sidecar.sh`, `frigate_client.py`)
- **Artifact (`model.rai`, 25 MB tar, `plan_io.py`):** manifest with the serialized runtime plan, the xclbin, one instruction stream per segment, packed bf16 weights, and `head.onnx` (the six head-conv outputs -> [1, 22, 2100], the CPU part). `NpuPipeline.from_artifact` loads it; **outputs bit-identical to the model-driven pipeline on 8/8 frames**.
- **Worker (`fxdna-worker-xdna1` + `fxdna_worker_xdna1.py`):** speaks the supervisor IPC (LOAD / INFER / STATUS / SHUTDOWN, minimal child environment; the launcher resolves the interpreter from `python.path`), decodes with the repo's own `decode_yolo_raw`, returns the 480-byte `[20,6]`. A dispatch timeout becomes `DEVICE_FAULT` and the worker exits (never keeps using a possibly hung device).
  Through `NativeWorker.spawn`: LOAD 0.7 s, 12 frames 13/13 detections matched, wrong shape / NaN tensor / wrong generation / wrong class count refused with the right error codes, still serving afterwards, clean retire (exit 0).
- **Compile (`compile_model.py`, `Xdna1CompileJob`):** plan -> 8 stream builds, 4 at a time -> pack; **~9 s end to end** (inside the 30 s model-operation window), never touches the NPU (so it can run while another model serves). The 8 builds must agree on the design: the xclbins differ only in ~60 bytes of build metadata / UUIDs, anything beyond 128 bytes fails the compile.
  Cache identity (`--identity`): hash of the planner / generator / kernel sources + mlir-aie and llvm-aie versions, so code or toolchain changes invalidate cached artifacts.
- **Supervisor wiring:** `FXDNA_BACKEND=xdna1` (plus `FXDNA_XDNA1_PYTHON` = the toolchain interpreter, optional `_TOOLS`, `_JOBS`, `_LIBS`, `_XRT_ROOT`) selects the backend; compile key, artifact manifest and native-check records use the per-backend identity (vendor values stay the default, covered by a test); worker spawn uses the system XRT; **activation retires the old worker before spawning the new one** (one NPU context at a time, an explicit swap, never a hot swap).
- **End to end (`e2e_sidecar.sh`: `fxdna serve` -> `prepare --wait` -> `activate --wait` -> `frigate_client.py`, in the dev container, real NPU):** prepare 11 s; stock-Frigate wire contract (model_request -> model_data -> `model_saved/model_loaded: true`, then raw float32 [1,3,320,320] requests): **40/40 reference detections matched over zmq, round trip p50 42.1 ms / p99 49.5 ms**;
  the handshake's re-activation (worker generation 2) worked, so the swap path is exercised; device healthy afterwards. 13 of the 40 replies are all-zero frames: images with nothing above the decoder's 0.25 threshold (all reference detections >= 0.6 were matched).
- Tests: `tests/unit/test_xdna1_backend.py` (config, identity, job lifecycle incl. failure and timeout kill, supervisor selection, vendor default unchanged), `test_xdna1_plan*.py`, `test_xdna1_hostpass.py`; `make test` passes; the CI lint command is clean.
- **Decision (prepare-time / image):** the runtime image carries the AIE toolchain venv (mlir-aie + llvm-aie wheels) and compiles at `prepare` (9 s), as upstream's flow expects; no per-model prebuilt artifacts. `hostpass.c` is compiled at image build time (`HOSTPASS_BUILD`), not on first import. Licensing: mlir-aie (Apache-2.0 with LLVM exception) and llvm-aie wheels, no AMD vendor binaries, XRT from the distro.

### Review fixes after the end-to-end run
- **Zero frames are "no objects", not "no detector" (proved, not assumed):** the client now decodes ORT at the manager's own 0.25 threshold and fails any all-zero reply for a frame where ORT sees something (0 of 15 zero replies were wrong), and the daemon's transport counters after 50 requests over two connections are **accepted 50 / success 50 / zero 0 / rejected 0 / timeout 0, no inhibition** (`fxdna`'s admin `infer_stats`; `zero` and `success` are separate counters, so a not-ready window cannot hide).
- **Readiness:** `fxdna status` is a read-only offline view and always says `ready: false` ("no live worker projection offline") by design; the Compose gate is `fxdna health --ready`, which asks the live daemon: **exit 0 while serving** (now part of `e2e_sidecar.sh`).
- **A timed-out request could be answered with the previous frame's late result: real, now fixed.** `NativeWorker._exchange` did not compare `request_id`, and a TIMEOUT keeps the worker (one slow request is not a device fault), so the next request would have received the late RESULT (INTERFACES forbids this). Reproduced first with a failing test (fixture worker gained `--sleep-once` and `--frame rid`), then fixed in `_exchange` (replies for another request id are discarded within the remaining budget and counted in `stale_discarded`); applies to every backend; the whole unit suite passes.
- **Re-activation:** the frontend only re-activates when its own `_active_artifact` is empty, so the second activation happened once per daemon lifetime after an operator-side `fxdna activate` (not on every Frigate connect). On XDNA1 `activate_worker` is now a no-op when the requested key is already live, loaded and uninhibited (a swap would retire + spawn + LOAD on the only NPU context): **one activation in the serve log (was two); handshakes 139 ms and 100 ms** for two back-to-back connections; unit-tested.
- Remaining gaps stated plainly: the runtime still depends on the `tools/xdna1` tree and a gcc-built `hostpass` at run time (to be moved into the package and built at image build time), and the toolchain-in-the-runtime-image / compile-at-prepare choice is my default for the user to override (it fixes image size and the licensing story: mlir-aie Apache-2.0 + LLVM exception, llvm-aie, no AMD vendor binaries).

### Licences, documentation and the maintainer's protocol
- **Notices:** `THIRD_PARTY_NOTICES.md` now lists the 13 files derived from mlir-aie (Apache-2.0 WITH LLVM-exception, AMD), each with a "Modified for frigate-xdna" notice and the licence text in `licenses/` (copied verbatim from the `mlir_aie` wheel); the toolchain wheels, runtime packages and what is deliberately not shipped (driver, firmware, model weights, sample images; open-xdna / OGX consulted, no source copied).
  Verified from sources rather than assumed: the `llvm-aie` wheel carries no licence file or metadata (the LLVM licence was read from its source repository at the wheel's commit), the AIE API headers are MIT, XRT userspace is Apache-2.0, no model or image is tracked in the repository.
- **Documentation:** root `README.md` (XDNA1 status corrected, side-by-side table in the maintainer's own format), `docs/XDNA1.md` (operator guide: scope, run-from-source steps with the tested versions, variables, behaviour, troubleshooting), `docs/YOLOV9-320-XDNA1.md` (results in the format of `YOLOV9-320-SCALING.md`, including an observation record in the compatibility-matrix format; the matrix itself is the maintainers' curated table and its tests pin O-001..O-004, so it is not edited), `docs/SOURCES.md` (S9-S12).
- **Maintainer-format benchmark (`e2e_bench.sh`, `bench_sidecar.py`, `rss_peak.py`):** four cold-compile runs: p50 40.6-42.0 / p95 42.8-45.3 / p99 44.4-48.5 ms, 23.5-24.3 req/s, cold prepare 9.5-10.5 s, peak compile-tree RSS 1.4-2.0 GiB, artifact 25.0 MB, sidecar CPU 7.3-8.2 core-ms/request, person 0.914 (ORT fp32 0.913). XDNA2 YOLOv9-S 320 for reference: 8.98 ms, 110.3 req/s.
- **Found while writing it, and fixed:** (1) the planner did not validate its input: an unsupported operator inside the backbone would have been silently skipped (wrong plan, wrong detections) and other graphs crashed with a traceback. It now rejects anything outside its supported operator / attribute set (`PlanError`), and an unsupported model ends `prepare` as `UNSUPPORTED_CONTRACT` (exit 5) with the reason in the daemon log; covered by tests and `e2e_unsupported.sh`.
  Also: the failure reason of a failed compile was always empty (`reason={}`); the planner depends on the detect-head node names (`/model.29/`), so other YOLOv9 sizes are refused, not mis-planned. (2) `fxdna host-info` described the vendor appliance for the XDNA1 backend; it now reports the distro XRT and the `xdna1-bf16-v1` recipe. (3) The Containerfile pointed at moved scripts.
- **Idle wake-up (measured, `probe_idle.py` and through the sidecar):** gaps up to 3 s cost nothing; after 8 s or more the first dispatch takes ~140 ms longer (141 ms vs 3 ms for segment 0), i.e. the 5 s runtime autosuspend; the request after it is normal. An earlier reading of this as "not autosuspend" was a confound in the probe order (its "2 s" gap followed a 20 s idle).
  The manager does not enforce its documented 150 ms inference budget (`INFERENCE_BUDGET_S` is unused; every request gets the 25 s operation deadline), so the 180 ms first frame is served, but it leaves ~20 ms margin against Frigate's default 200 ms zmq timeout.

### Pre-publication review round
- **Private paths:** `git grep` for the user's home directory, username, the session scratchpad and `/tmp/claude` over tracked files is now empty (the hits were `tools/xdna1/run_fork3.sh`, committed in `189b266`, and `/sp/...` scratch defaults in three old emulators). The history still contains them in `189b266`; whether to squash or rewrite before any upstream push is the user's decision. The drivers take their layout from `REPO` (derived from the script's location), `VENV`, `WORK`, `MODELS`, `IMAGES`, `MODEL_NAME`, and `tools/xdna1/dev-container.sh` replaces the private launcher.
- **Documented steps executed as written:** images built with `--no-cache` from `Containerfile` / `Containerfile.dev` (the Containerfile path fix works; `xrt-smi` sees `RyzenAI-npu1`, firmware 1.5.5.391), a fresh venv, the pinned mlir-aie / llvm-aie wheels from the two indexes (both pinned builds were still available), then `e2e_sidecar.sh` on the final commit: new compile key, `RESULT: PASS` twice (40/40 and 12/12), `health --ready` exit 0, counters accepted 50 / success 50 / zero 0 / rejected 0 / timeout 0, one worker activation, handshakes 139 ms and 86 ms.
  `e2e_bench.sh` on the final commit (run 5): p50 41.27 / p95 44.11 / p99 48.12 ms, 23.9 req/s, 7.8 core-ms/request, prepare 10.5 s, 25.0 MB: inside the earlier ranges. The one number that moved is the compile tree's peak summed RSS: 1.97 GiB over 50 processes in the fresh venv against 1.41 GiB over 13 in the warm-cache runs; every document now says 1.4-2.0 GiB.
  Found and fixed on the way: `opencv-python-headless` was missing from the documented pip list (check scripts only), the shell drivers hard-coded the private mount layout.
- **Apache-2.0 4(d):** no NOTICE file exists in `Xilinx/mlir-aie` at `0b57a9b` or `Xilinx/llvm-aie` at `f09f544d`; the committed licence text is byte-identical to the mlir-aie repository `LICENSE`.

### Remaining
1. Packaging: the XDNA1 image (distro XRT + python3-xrt, toolchain venv, `tools/xdna1` + `src`, hostpass built at image build time, `python.path`), compose example with `health --ready` as the gate, SBOM / licence files shipped in the image, `fxdna doctor` checks for the NPU1 target (PCI 1022:1502, firmware, memlock), the explicit CPU steps in `fxdna status`.
2. Move the runtime pieces (plan geometry helpers, hostpass, pipeline, worker) from `tools/xdna1` into the package so the image does not depend on the tools tree; resource limits on the compile child (memory allowance).
3. A real stock-Frigate run (the wire contract is exercised only by a stand-in client), a longer soak through the sidecar, and the recovery path (`DEVICE_FAULT` -> inhibition) exercised with a deliberately failing dispatch where safe.
4. Other YOLOv9 sizes / the WongKinYiu export (80 classes) through the planner: generalise the detect-head boundary (currently the node-name prefix `/model.29/`); then re-run the maintainer-format table per size.
5. NPU time is the lever for fps (34 ms of ~41 ms per request): tune the 40x40 3x3 layers (15 ms) and 20x20 3x3 layers (9.6 ms); extend the SiLU sweep to +-128. An idle-wake keep-alive option (power vs first-frame latency) and the 780M power baseline if the user wants the comparison.

### Follow-up: multi-size YOLOv9 support & latency/CPU optimizations (branch cleanup)
- **Cleanup & lint:** Removed 72 superseded bring-up/prototype scripts, kernel drafts and raw logs under `tools/xdna1/` and `docs/`, dropped `tools/xdna1/**` ignores from `pyproject.toml`, fixed unbounded `seg_ms` growth (`collections.deque(maxlen=512)`), and made `ruff check src recipes tools packaging tests schemas` pass across all files.
- **Multi-size YOLOv9 & resolution generalization (`plan_model.py`, `plan_io.py`, `plan_exec.py`, `hostpass.c`, `make_artifact.py`):**
  - Replaced hardcoded `/model.29/` detect-head matching with structural backward reachability (`_split_head`) from the output graph and generalized input shapes `[1,3,H,H]` (`64 <= H <= 1024`, `H % 32 == 0`, any input name, weights up to 8192 channels).
  - Added unaligned `Slice`/`Split` 32-aligned channel-view coalescing, `Sum` multi-input support, `MaxPool 3x3 s2 p1` and standalone `AveragePool` (`avgpool` + odd-level parity padding), `Resize` `x2/x4/x8` via `scales` or `sizes`, and multi-consumer slot `HostPass("copy", ...)` fallback.
  - Added unit tests exercising synthetic T/S/M/C/E topologies (80 classes, 320 and 640); only **T-320 and S-320** are hardware-verified on `/dev/accel/accel0` (M/C/E and 640 remain synthetic planner + CPU `Exec` verified only).
- **Host / IPC CPU & latency reductions:**
  - Native C DFL head decode + NMS directly from the bf16 arena (`hp_decode_dfl_heads` in `hostpass.c`, triggered when `detect_dfl_head` verifies standard 3-scale DFL head constants in `make_artifact.py`), avoiding per-frame ORT head execution and extra unpack copies.
  - Preallocated `bytearray` + `recv_into` zero-copy IPC tensor receive in `src/frigate_xdna/runtime/ipc.py`, combined header send, fused input NaN/Inf check in `hp_planes_img_chw_checked`, and precompiled `_exec_ops`/`_head_syncs` in `npu_pipeline.py`.
- **NPU epilogue & `4x1` independent per-column execution (`mm_bias_silu_bf16.cc`, `plan.py`, `unified_gen.py`):**
  - Epilogue optimization: replaced per-group `r % wp` modulo with a single `r0 % wp` outside the loop plus incremental column tracking, bitmask `aie::mask<16>::from_uint32`, zero-mask group fast-skip before SiLU, hoisted `mode == 0` and vector constants, and `AIE_TRY_INITIATION_INTERVAL(37)` delayed-store pipelining.
  - Switched A FIFOs from row-shared `1x4` to per-column `4x1` independent split (`A_L3L2_{col}` -> `A_L2L1_{col}_{0..3}`) driven by `plan.col_schedule`, `plan.b_walk`, and `plan.c_walk_col`: narrow `N=32`/`N=64` layers parallelize M-blocks across columns, `N = up32` compacts weights/eliminates sink drains, and an A/B benchmark confirmed `DEFAULT_TILE_M = 64` beats `128` by 5.9 ms p50 (`36.89-37.25 ms` vs `42.80 ms` on S-320).
- **Measured hardware results (`e2e_sidecar.sh`, `eval_native_hw.py`, `e2e_bench.sh`):**
  - YOLOv9-S 320: `p50 36.89-37.25 ms` (`p95 39.39-40.46`, `p99 42.45-42.93`), **26.2-26.6 req/s**, **4.6-4.9 core-ms/req** (down from 7.3-8.2 core-ms/req), `15.7 MB` `.rai`, `9.6-10.0 s` cold prepare; `46/46` matches vs ORT fp32 (IoU mean `0.997`), `16/16` native vs numpy bit-identical & DFL match.
  - YOLOv9-T 320: `p50 25.54 ms` (`p95 27.78`, `p99 29.49`), **38.0 req/s**, **4.1 core-ms/req**, `6.4 MB` `.rai`, `8.9 s` cold prepare; `28/28` matches vs ORT fp32 (IoU mean `0.996`), `16/16` native vs numpy bit-identical & DFL match.
