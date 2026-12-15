# YOLOv9 320 on XDNA1 (Phoenix, Ryzen 9 7940HS, 2026-12-13)

Scope: YOLOv9 T/S/M/C/E at 320 (80-class Frigate-route exports) and dbro's Frigate-trained
S/M/C (18 classes) on **one XDNA1 host**, through the XDNA1 backend (`xdna1-bf16-v1`,
`FXDNA_BACKEND=xdna1`). Side-by-side with XDNA2: [SCALING-COMPARISON.md](SCALING-COMPARISON.md).
640 results: [YOLOV9-640-XDNA1.md](YOLOV9-640-XDNA1.md). No 24 h soak.

Measured on 2026-12-13 on an image built from a working tree of this change, before its rebase onto
#46, #48, #50 and #51. The hardware figures below have not all been repeated since; the
[full 320 re-sweep](#full-320-re-sweep-2026-12-15) re-measured the lineup on 2026-12-15 with
later commits.

Method: offline compile verification across all 16 static models (`check_stream.py`: 0 problems
on every segment), then fresh data directory per model -> `fxdna serve` -> `prepare --wait` ->
`activate --wait` -> `health --ready` = 0 -> ZMQ handshake with the Frigate wire contract ->
known-crop inference -> fixed-tensor sequential benchmark (N=300 + 20 warmup, one 1x3x320x320
float32 tensor, CPU from the appliance container's cgroup: `cpu.stat` `usage_usec` read around
the driver run and divided by all 320 requests; the driver's own `/proc` figure is not used) -> 20 real frames compared with ONNX Runtime
fp32 (`decode_yolo_raw`). p50/p95/p99 are client-observed per-request latencies; sustained req/s is
N/total. Backend uses `NC32HW` activations, `2x2` A-broadcast across 4 columns, zero-RTP
segment header tiles, fused 1/2/3-tap `mm_dx*` AIE2 kernels, `lut_map_bf16` epilogue,
`open_groups` BD batching, AVX2 `hostpass.c`, and zero-copy `memfd` worker IPC. Driver:
`tools/xdna1/bench_sidecar.py` and the ZMQ ORT verification harness against the appliance image;
the client is a protocol stand-in, not stock Frigate. No peak FPS is derived by reciprocating latency.

## Host and runtime

```text
CPU/APU:     Ryzen 9 7940HS (Phoenix)
NPU:         1022:1502 rev 0x00, subsystem 1f4c:b002, XDNA1 (AIE2, 4 usable columns)
board/BIOS:  "Venus series" F7BSC, AMI 1.09 (2023-11-20)
kernel:      7.0.14-30-pve (in-kernel amdxdna, srcversion 164AA59DE545F6F8216470A)
NPU FW:      1.5.5.391
power:       control=auto, autosuspend_delay_ms=5000

Runtime (appliance image; nothing installed on the host)
  XRT / shim:  2.21.75 (Ubuntu 26.04 packages libxrt-npu2, python3-xrt)
  toolchain:   mlir-aie 1.4.6.dev116+g0b57a9b, llvm-aie 22.0.0.2026120415+f09f544d
  recipe:      xdna1-bf16-v1 (bf16 weights/activations, fp32 accumulation)
```

## Results: 80-class Frigate-route exports

Weights from [oritromax/YOLOv9-onnx](https://github.com/oritromax/YOLOv9-onnx): same sizes as the
XDNA2 files, different hashes.

| Var | ONNX SHA-256 | Compile s | .rai MB | ZMQ p50 / p95 / p99 (ms) | Sustained req/s | CPU (core-ms) | Accuracy vs ORT |
|---|---|---|---|---|---|---|---|
| T | `dd182859…` | 9.7 | 8.0 | 19.20 / 20.25 / 20.94 | 50.7 | 5.6 | 15/15 |
| S | `d5647702…` | 9.9 | 20.8 | 23.60 / 24.87 / 25.42 | 41.5 | 6.2 | 21/21 |
| M | `047ceb5d…` | 11.5 | 48.0 | 41.10 / 43.38 / 44.23 | 24.0 | 12.3 | 27/27 |
| C | `577a8d6e…` | 15.0 | 54.6 | 44.87 / 47.03 / 48.54 | 22.1 | 11.8 | 23/23 |
| E | `836dd820…` | 26.5 | 133.6 | 94.33 / 97.55 / 99.98 | 10.5 | 22.1 | 26/26 |

Full SHA-256: T `dd1828592a0e83c0735f92ff00da28f611457477e6919db092783ef4f3884083`,
S `d56477025ce2b74d21cd04e48454a983d44df4aae443e6f4ae2d92d27eab3e67`,
M `047ceb5ddef22f5c818b08afdb816a559a42a5b76b45fece79e710ba33cd11d6`,
C `577a8d6ebde75a51718888ff9a57359e453e648bfdaae4baed6577d1e2bdc72f`,
E `836dd82022f37170f25971ea6e8f69376e1ef468d5b6b2f0e05271e5fa60311d`.

* Every run: `prepare` (CPU) -> `activate` -> `health --ready` = 0 -> benchmark -> 20-frame ORT
  check (`0` wrongly zero replies across all five models, `RESULT: PASS`); no inhibition,
  no faults, clean stop, device idle afterwards.
* The first request after the 20 s idle window is 166–173 ms for T/S/M/C and 242 ms for E
  (runtime autosuspend, below).
* Peak compile RSS was not measured. No Frigate replay was run on this build.
* Offline planner validation (`plan_model.build` + `plan_model.check`) and stream safety check
  (`tools/xdna1/check_stream.py`: 0 problems on every segment) passed before the hardware sweep.

## Results: dbro v2.2 (Frigate-trained, 18 classes)

From [dbro/frigate-detector-edgetpu-yolo9](https://github.com/dbro/frigate-detector-edgetpu-yolo9).

| Var | ONNX SHA-256 | Compile s | .rai MB | ZMQ p50 / p95 / p99 (ms) | Sustained req/s | CPU (core-ms) | Check vs ORT |
|---|---|---|---|---|---|---|---|
| S | `50a97658…` | 7.8 | 14.9 | 17.84 / 18.57 / 18.98 | 54.8 | 3.6 | 6/6 (20f); 77/77 (180f) |
| M | `5ddaa527…` | 12.1 | 49.3 | 44.72 / 46.75 / 48.07 | 22.1 | 9.9 | 7/7 |
| C | `cce32112…` | 18.8 | 54.5 | 42.91 / 45.14 / 47.01 | 23.0 | 10.0 | 7/7 |
| T* | `31bb8404…` | 8.9 | 6.4 | 25.54 / 27.78 / 29.49 | 38.0 | 4.1 | 28/28 (50f, earlier build) |

\* `dbro` T (`31bb8404…`) was not present in the local model cache for the 2026-12-13 sweep, so
its row retains the earlier 2026-12-08 measurement. Full SHA-256:
T `31bb840430708cf0a9497fde6b1799e42923858fa4e969a94bf00d88c47d2366`,
S `50a97658a7522187260f4f9f8ab71b0db2eecea23f6111127492b62b524b3bd7`,
M `5ddaa527020b2d88f40ff641db7210cfab5677db2f834b1eb6bfaf2fa932c2e9`,
C `cce32112e317aa1c338eff0a09574c1ca361b0141726f3d116d518f942899271`.

Counterbalanced 3-round interleaved A/B on `dbro` S-320 (N=300 + 20 warmup per round against the
pre-optimization `memtile2` baseline):
* **New (`phaseb3`):** p50 **17.75 / 17.78 / 17.73 ms** (min 17.02 ms), **54.9 / 54.5 / 54.7 req/s**,
  cgroup CPU **3.59 / 3.63 / 3.63 core-ms/req** (`520–552 MiB`).
* **Baseline (`memtile2`):** p50 25.45 / 25.36 / 25.50 ms, 38.5 / 38.6 / 38.4 req/s, cgroup CPU
  4.73 / 4.67 / 4.73 core-ms/req (`640–664 MiB`).
* **180-frame ORT accuracy (`ab-phaseb3`):** 77/77 reference detections >= 0.4 matched, 0 missed,
  0 without ORT counterpart (>= 0.25), `|dscore| mean 0.0051 max 0.109` (`PASS`).

## Full 320 re-sweep (2026-12-15)

Current XDNA1 numbers, measured on the appliance image built from `xdna1-m320-latency`
(`8fb8c37`, stacked on #47) with `packaging/xdna1/Dockerfile` ([XDNA1.md](XDNA1.md)); same
protocol and per-model gates as the tables above (0 wrongly-zero replies everywhere, device
idle at the end). The branch's M-320 kernel/host-path work cuts dbro M-320 p50 by 14.4% and
cgroup CPU by 34% against the #47 baseline; the experiment history is in the branch's commits.

| Model | prep s | .rai MB | ZMQ p50 / p95 / p99 (ms) | Sustained req/s | CPU (core-ms) | Mem (MiB) | ORT check (20f) |
|---|---|---|---|---|---|---|---|
| ori T | 16.0 | 8.0 | 18.04 / 18.99 / 20.58 | 53.8 | 5.2 | 565 | 15/15 |
| ori S | 14.9 | 20.7 | 22.61 / 24.18 / 28.48 | 43.0 | 6.2 | 780 | 21/21 |
| ori M | 18.9 | 47.9 | 36.86 / 39.24 / 44.38 | 26.6 | 10.7 | 1121 | 27/27 |
| ori C | 18.6 | 54.5 | 40.77 / 43.33 / 45.53 | 24.1 | 11.6 | 1300 | 23/23 |
| ori E | 27.5 | 133.3 | 85.32 / 89.07 / 91.28 | 11.6 | 21.6 | 2529 | 26/26 |
| dbro S | 13.2 | 14.9 | 17.16 / 18.02 / 18.63 | 56.4 | 3.5 | 637 | 6/6 |
| dbro M | 13.7 | 49.1 | 38.24 / 39.48 / 39.96 | 25.8 | 6.5 | 879 | 7/7 |
| dbro C | 19.8 | 54.4 | 39.85 / 42.57 / 44.26 | 24.7 | 10.4 | 1231 | 7/7 |
| WongKinYiu T | 13.1 | 8.0 | 16.45 / 17.09 / 17.75 | 58.9 | 3.5 | 438 | 15/15 |
| WongKinYiu C | 15.9 | 54.5 | 37.93 / 39.56 / 41.09 | 26.0 | 8.4 | 1237 | 23/23 |

The two WongKinYiu rows are the exports supplied with #46 — the same public files as the XDNA2
table in [YOLOV9-320-SCALING.md](YOLOV9-320-SCALING.md) (T `338ba4ad…`, C `c7009a1c…`) — and
behave identically to the `ori` T/C on this runtime.

## Verdict and recommendation

* **All five 80-class 320 variants (T through E) and dbro S/M/C run end to end on XDNA1 under
  Frigate's default 200 ms zmq timeout on warm requests** (`16.5–85.3 ms` p50).
* First request after idle is `152–239 ms` (runtime autosuspend).
* **Practical choice on XDNA1: S-320** (`43`–`56 req/s`, `17.2`–`22.6 ms`), or **M-320 / C-320**
  (`24`–`27 req/s`, `37`–`41 ms`) when detection quality matters more. **E-320** (`11.6 req/s`,
  `85.3 ms`) is now viable if the NPU is kept awake or occasional idle-wake timeouts are
  acceptable.
* Size the detector from the measured req/s against your own camera count, frame rate and motion
  gating; no claim is made for eight cameras at 15 fps on the larger variants. Quality figures are
  upstream's COCO AP at 640; none was measured here.

## Hardware bandwidth floor (dbro S-320 profile)

In-process stage breakdown (`N=200`, `dbro` S-320): wall **17.04 ms**, NPU wait **14.991 ms**
(sum of 8 segment medians **15.114 ms**, min **14.754 ms**), host passes **0.648 ms**, `im2col_img`
**0.320 ms**, DFL decode+NMS **0.304 ms**, BO sync to/from **0.344 ms**, process CPU **2.21 core-ms/req**.
While fused `mm_dx2`/`mm_dx3` loops hit 100% AIE2 VMAC utilization (**5.25 ms** total core
compute across 141 layers), all layers remain DDR-bandwidth-bound on **125.75 MB** of Shim DMA
transfers (`A=67.39 MB`, `B=37.80 MB`, `C=20.56 MB`) at **~8.3–9.1 GB/s** on Phoenix XDNA1,
establishing a ~15 ms NPU (~17.7 ms ZMQ) hardware floor under the current `2x2` MemTile dataflow.

## Accuracy of the earlier dbro S/T runs (2026-12-08)

On 50 held-out frames (earlier build) via `tools/xdna1/eval_native_hw.py`:
* **YOLOv9-S 320:** **46/46 reference detections (score >= 0.6) matched, IoU mean 0.997 /
  min 0.989 / p10 0.995, |score delta| mean 0.003 / max 0.011.** Native host path vs
  numpy executor: 16/16 frames bit-identical; native C `hp_decode_dfl_heads` vs
  `decode_yolo_raw`: 16/16 match. Over two ZMQ connections (`e2e_sidecar.sh`): 40/40 and
  12/12 matched; counters accepted 50 / success 50 / zero 0 / rejected 0 / timeout 0.
* **YOLOv9-T 320:** **28/28 reference detections matched, IoU mean 0.996 / min 0.986 / p10
  0.994, |score delta| mean 0.005 / max 0.017.** Native host vs numpy: 16/16 bit-identical;
  native DFL decode vs `decode_yolo_raw`: 16/16 match. Over ZMQ (`e2e_sidecar.sh`): 19/19
  and 7/7 matched; counters accepted 50 / success 50 / zero 0 / rejected 0 / timeout 0.

## CPU and power (dbro S-320)

* **CPU:** with AVX2 host passes (`hostpass.c`), native C DFL decode (`hp_decode_dfl_heads`),
  zero-copy `memfd` supervisor-worker tensor transfer, and fused input validation, container
  cgroup CPU across `fxdna` manager + worker is **3.6 core-ms/req** on `dbro` S-320 (down from
  4.7 core-ms/req in `memtile2` and 7.3–8.2 core-ms/req initially). ONNX Runtime fp32 on
  S-320 on the same CPU: 45.9 core-ms (1 thread, 46 ms) and 62.6 core-ms (4 threads, 20 ms).
* **Power (earlier 2026-12-08 windows):** the only sensor readable without root is whole-APU socket
  power (`amdgpu` hwmon `PPT`) on a noisy host (+-2 W). Interleaved 4x baseline windows gave
  +3.9 W over idle (22.8 W idle -> 26.7 W) on S-320 against +11.5 W (1T ORT) and +20.5 W (4T ORT).
  The Radeon 780M running the same model was **not** measured.

## First request after an idle gap

The NPU is runtime-power-managed (`autosuspend_delay_ms=5000`). Measured through
the sidecar on `dbro` S-320 (`sweep-phaseb3`), each gap preceded by a warm request:

| idle gap | first request | next request |
|---|---|---|
| 1 s | 18.2 ms | 17.5 ms |
| 3 s | 17.9 ms | 17.8 ms |
| 8 s | 164.0 ms | 17.9 ms |
| 30 s | 153.0 ms | 18.7 ms |

After the device autosuspends, the first dispatch costs about 135–146 ms more (`128–190 ms`
for T/S/M/C 320, `236–242 ms` for E-320).
Frigate's default zmq inference timeout is 200 ms, so a frame after a quiet
period has little margin. Options (not applied here, both are the operator's
call): `echo on > /sys/bus/pci/devices/<NPU>/power/control` on the host (root;
trades idle power), or a keep-alive. The manager does not currently enforce its
documented 150 ms inference budget (`INFERENCE_BUDGET_S` is defined but
unused; every request gets the 25 s operation deadline).

## What is and is not verified

* Verified on XDNA1 hardware: YOLOv9 T/S/M/C/E 320 (80 classes) and dbro S/T/M/C 320 (18 classes):
  cold compile through `prepare`, activation, the Frigate ZMQ wire contract with a stand-in
  client, readiness (`health --ready` exit 0), unsupported-model refusal
  (`e2e_unsupported.sh`), clean retire/respawn, and N=300 benchmark runs. Stock Frigate 0.18.3
  ran S-320 for ~6 min as a third detector (2149/2149 completed); no other Frigate runs.
* 640x640: see [YOLOV9-640-XDNA1.md](YOLOV9-640-XDNA1.md). Other class counts: CPU / synthetic only.
* Not verified: stock Frigate 0.18.0, Frigate+ models, a long soak, multiple Frigate
  instances, power against the GPU.
* One NPU hardware context exists at a time on XDNA1, so a model switch retires the old worker
  before the new one starts (an explicit swap, never a hot swap).

Reproduce: `tools/xdna1/bench_sidecar.py` and `frigate_client.py` against the appliance image
([XDNA1.md](XDNA1.md)).
