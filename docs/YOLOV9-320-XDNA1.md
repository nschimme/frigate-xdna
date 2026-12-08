# YOLOv9-S 320 on XDNA1 (Phoenix, Ryzen 9 7940HS, 2026-12-08)

Scope: **one model** (dbro's fine-tuned YOLOv9-S, 320, 18 classes) on **one XDNA1
host**, through the XDNA1 backend (`xdna1-bf16-v1`, FXDNA_BACKEND=xdna1). No
other YOLOv9 variant, no 640, no stock Frigate, no 24 h soak. This is the
XDNA1 counterpart of [YOLOV9-320-SCALING.md](YOLOV9-320-SCALING.md) and uses
its protocol so the numbers can be read side by side; where it differs, the
difference is listed.

Method: fresh data directory (cold compile) → `fxdna serve` → `prepare --wait`
(inspect, plan, 8 NPU instruction-stream builds, pack) → `activate --wait` →
ZMQ handshake with the stock Frigate wire contract → known-crop inference
(person check) → fixed-tensor sequential benchmark (N=300 + 20 warmup, one
1x3x320x320 float32 tensor). p50/p95/p99 are client-observed per-request
latencies; sustained req/s is N/total, measured. Driver: `tools/xdna1/e2e_bench.sh`
(`bench_sidecar.py`), run inside the development container
(`packaging/xdna1`), Ubuntu 26.04 XRT userspace. No peak FPS is derived by
reciprocating latency.

Differences from the XDNA2 report: the client is a protocol stand-in
(`tools/xdna1/frigate_client.py` / `bench_sidecar.py`), **not stock Frigate**
(so no "Frigate events" or "Frigate-reported ms" column); the model is the
18-class dbro export, not the 80-class WongKinYiu export (same YOLOv9-S
architecture and compute; only the final 1x1 head convolutions differ in
channel count, and both pad to one 128-wide NPU tile).

## Host and runtime

```text
CPU/APU:     Ryzen 9 7940HS (Phoenix)
NPU:         1022:1502 rev 0x00, subsystem 1f4c:b002, XDNA1 (AIE2, 4 usable columns)
board/BIOS:  "Venus series" F7BSC, AMI 1.09 (2023-11-20)
kernel:      7.0.14-30-pve (in-kernel amdxdna, srcversion 164AA59DE545F6F8216470A)
NPU FW:      1.5.5.391
power:       control=auto, autosuspend_delay_ms=5000

Runtime R-002 (inside the dev container; nothing installed on the host)
  XRT / shim:  2.21.75 (Ubuntu 26.04 packages libxrt-npu2, python3-xrt)
  toolchain:   mlir-aie 1.4.6.dev116+g0b57a9b, llvm-aie 22.0.0.2026120415+f09f544d
  python:      3.14.4; onnxruntime 1.32.0, numpy 2.5.5, pyzmq 27.3.0
  recipe:      xdna1-bf16-v1 (bf16 weights/activations, fp32 accumulation)
```

## Model

`yolov9-s-v22-best_320.onnx`, SHA-256
`50a97658a7522187260f4f9f8ab71b0db2eecea23f6111127492b62b524b3bd7`, 20.8 MB,
input `images [1,3,320,320]` float32, output `[1,22,2100]` (4 box + 18 classes),
497 nodes (140 Conv, SiLU as Sigmoid+Mul, Add, Concat, Slice, Split, AvgPool,
MaxPool, Resize). From
[dbro/frigate-detector-edgetpu-yolo9](https://github.com/dbro/frigate-detector-edgetpu-yolo9).

## Results

Five complete cold-compile + benchmark runs (the first used a frame with no
detectable object, so it has no person check; run 5 is on the final commit, in a
fresh container image, a fresh venv and an empty work directory):

| Run | Cold prepare | Peak RSS (compile tree) | .rai MB | ZMQ p50 / p95 / p99 (ms) | Sustained req/s | Sidecar CPU (core-ms/req) | Person top | Errors |
|---|---|---|---|---|---|---|---|---|
| 1 | n/m (11 s in a separate run) | n/m | 25.0 | 41.96 / 45.30 / 48.48 | 23.5 | 8.2 | n/a | none |
| 2 | 9.5 s | 1409 MiB | 25.0 | 41.59 / 44.73 / 47.69 | 23.7 | 8.0 | 0.914 | none |
| 3 | 10.1 s | 1412 MiB | 25.0 | 41.33 / 44.64 / 46.91 | 23.8 | 7.8 | 0.914 | none |
| 4 | 9.5 s | 1413 MiB | 25.0 | 40.62 / 42.79 / 44.36 | 24.3 | 7.3 | 0.914 | none |
| 5 | 10.5 s | 1968 MiB (50 processes) | 25.0 | 41.27 / 44.11 / 48.12 | 23.9 | 7.8 | 0.914 | none |

* **Latency 40.6-42.0 ms p50, 23.5-24.3 req/s sustained over the five runs.** For comparison,
  YOLOv9-S 320 on Strix Halo (XDNA2) is 8.98 ms p50 / 110.3 req/s: the XDNA1
  path is about 4.6x slower per request. The two paths differ in hardware and
  in software (this backend is hand-written bf16 kernels on 16 compute tiles,
  4 columns x 4 rows; the XDNA2 path uses AMD's compiler stack), so the
  comparison is not decomposed further here.
* Of the ~41 ms per request, ~34 ms is NPU execution (8 dispatches, 141
  layers), ~4.6 ms is host work inside the pipeline (parity-plane splits,
  max-pool, resize, head decode, NMS) and ~3 ms is ZMQ and the manager /
  worker process hops.
* **Cold prepare ~10 s** (the XDNA2 reports above: 7-16 minutes), peak summed RSS of
  the compile process tree 1.4-2.0 GiB (sum of per-process RSS, an upper bound; the
  first compile in a fresh venv spawned more helper processes than the warm-cache
  runs).
  The compile runs on the CPU only and never opens the NPU.
* "Person top" is the highest score of class 0 on the crop
  `000000002685.jpg` (COCO val); ONNX Runtime fp32 gives 0.913 on the same
  frame.
* RSS and prepare time were not recorded for run 1 (that driver only
  printed the benchmark).
* The maximum single request was 165-185 ms in every run: it is always the
  first request after an idle window (below).

### Accuracy against ONNX Runtime fp32

Same model, 50 held-out frames, the native hardware path (not the sidecar):
**46/46 reference detections (score >= 0.6) matched, IoU mean 0.997 / min
0.989, |score delta| mean 0.003 / max 0.011.** Weights and activations are bf16
with fp32 accumulation and a table-based SiLU; int8 post-training quantization
was tried first and lost the detections on this SiLU model. Through the full
ZMQ path, 52/52 reference detections (score >= 0.6) were matched over two
connections, with no wrongly-zero reply (every all-zero reply was a frame where
ONNX Runtime also finds nothing above the manager's 0.25 threshold) and the
daemon's own counters at accepted 50 / success 50 / zero 0 / rejected 0 /
timeout 0.

### CPU and power

* **CPU:** the whole sidecar (manager + worker, user+system) uses **7.3-8.2
  core-ms per request**. ONNX Runtime on the same CPU, same model, same
  accounting: 45.9 core-ms (1 thread, 46 ms) and 62.6 core-ms (4 threads,
  20 ms). Driver kernel threads add < 1 core-ms (noise range -3 to +3).
* **Power:** the only sensor readable without root is the whole-APU socket
  power (amdgpu hwmon `PPT`), on a host with 2-4 cores of unrelated load, so
  only differences between interleaved windows mean anything. Flat out,
  interleaved four times: idle 22.8 W; NPU pipeline +3.9 W (157 mJ/frame at
  25 fps); ONNX Runtime 1 thread +11.5 W (546 mJ/frame at 21 fps); 4 threads
  +20.5 W (414 mJ/frame at 49 fps). Through the sidecar the same measure read
  +2.0 to +5.4 W over idle in three runs (noise range about +-2 W). Paced at
  10 req/s the sensor gave contradictory results and those rows are not
  quoted. The Radeon 780M running the same model was **not** measured.

### First request after an idle gap

The NPU is runtime-power-managed (`autosuspend_delay_ms=5000`). Measured through
the sidecar, each gap preceded by a warm request:

| idle gap | first request | next request |
|---|---|---|
| 1 s | 43.0 ms | 46.4 ms |
| 3 s | 43.2 ms | 41.3 ms |
| 8 s | 167.7 ms | 40.8 ms |
| 30 s | 187.4 ms | 48.0 ms |

After the device autosuspends, the first dispatch costs about 125-145 ms more.
Frigate's default zmq inference timeout is 200 ms, so a frame after a quiet
period has little margin. Options (not applied here, both are the operator's
call): `echo on > /sys/bus/pci/devices/<NPU>/power/control` on the host (root;
trades idle power), or a keep-alive. The manager does not currently enforce its
documented 150 ms inference budget (`INFERENCE_BUDGET_S` is defined but
unused; every request gets the 25 s operation deadline).

## What is and is not verified

* Verified: this one model, cold compile through `prepare`, activation, the
  stock-Frigate **wire contract** (model_request / model_data / inference
  frames) with a stand-in client, readiness (`health --ready` exit 0), clean
  retire/respawn, refusals (wrong shape, NaN tensor, wrong generation, wrong
  class count), late-reply handling, and 4 x 320 benchmark requests through the
  sidecar without drift (the pipeline alone showed none over 900 frames).
* Not verified: stock Frigate itself, other YOLOv9 sizes (T/M/C/E) or 640
  input (the planner is written for this model's operator set and fixed
  geometry; a graph it cannot plan fails `prepare` before anything is built),
  Frigate+ models, a long soak, multiple Frigate instances, power against the
  GPU.
* One NPU hardware context exists at a time on XDNA1, so a model switch
  retires the old worker before the new one starts (an explicit swap, never a
  hot swap).

## Observation record (compatibility-matrix format)

`docs/COMPATIBILITY.md` is the maintainers' curated matrix and is not edited
here. This record is in its format so a maintainer can promote it if they wish
(runtime ID and observation ID would be assigned there).

```text
Observation ID: (to be assigned)
Evidence class: project-observed (agent-run on the project owner's host)

Hardware
  CPU/APU:          Ryzen 9 7940HS (Phoenix, XDNA1)
  NPU PCI ID:       1022:1502
  NPU revision:     0x00
  Subsystem ID:     1f4c:b002
  board:            Venus series, F7BSC (DMI)

BIOS
  BIOS:             AMI 1.09 (2023-11-20)
  AMD PI / AGESA:   not captured

uname -a:           Linux 7.0.14-30-pve #1 SMP PREEMPT_DYNAMIC PMX
                    7.0.14-30 (2026-11-16T21:55Z) x86_64
amdxdna srcversion: 164AA59DE545F6F8216470A
amdxdna vermagic:   not recorded
NPU firmware:       1.5.5.391

power/control
  control:           auto
  runtime_status:    suspended when idle
  autosuspend_delay_ms: 5000

Runtime:            R-002 as defined above (XDNA1 backend, development
                    container, run from source; no image published)
frigate-xdna
  version:           development build of the xdna1-bringup branch
                     (0.1.0.dev0)

Model
  family/variant:   YOLOv9-S fine-tuned (dbro, 18 classes), source sha256
                    50a97658a7522187260f4f9f8ab71b0db2eecea23f6111127492b62b524b3bd7
  resolution:       320

Test/workload
  client:            a stand-in speaking Frigate's ZMQ wire contract
                     (tools/xdna1/frigate_client.py, bench_sidecar.py);
                     NOT stock Frigate
  protocol:          cold prepare; known-crop person check; N=300 +
                     20 warmup sequential fixed-tensor requests, 4 runs
  results:           p50 40.6-42.0 ms, p95 42.8-45.3, p99 44.4-48.5;
                     23.5-24.3 req/s; cold prepare 9.5-10.5 s; compile
                     tree peak RSS 1.4-2.0 GiB; sidecar CPU 7.3-8.2
                     core-ms/request; person top 0.914 (ONNX Runtime
                     fp32: 0.913)
  correctness:       52/52 reference detections matched over two
                     connections; counters accepted 50 / success 50 /
                     zero 0 / rejected 0 / timeout 0
  concurrent GPU:    none

Result
  outcome:           LIMITED
  reset reason:      none; no faults, no inhibition, xrt-smi healthy
                     after every run
  notes:             first request after more than ~5 s idle costs
                     125-145 ms extra (runtime autosuspend). One model,
                     no stock Frigate, no soak beyond 4 x 320 requests
                     through the sidecar.
```

Reproduce: `tools/xdna1/e2e_bench.sh` inside the development container
(`docs/XDNA1.md`); raw per-layer and per-segment measurements and every design
decision are in [XDNA1-FEASIBILITY.md](XDNA1-FEASIBILITY.md).
