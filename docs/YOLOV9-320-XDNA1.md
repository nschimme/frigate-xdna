# YOLOv9 320 on XDNA1 (Phoenix, Ryzen 9 7940HS, 2026-12-09)

Scope: YOLOv9 T/S/M/C/E at 320 (80-class Frigate-route exports) and dbro's Frigate-trained
S/T/M/C (18 classes) on **one XDNA1 host**, through the XDNA1 backend (`xdna1-bf16-v1`,
`FXDNA_BACKEND=xdna1`). Side-by-side with XDNA2: [SCALING-COMPARISON.md](SCALING-COMPARISON.md).
640 results: [YOLOV9-640-XDNA1.md](YOLOV9-640-XDNA1.md). No 24 h soak.

Method: fresh data directory (cold compile) -> `fxdna serve` -> `prepare --wait` ->
`activate --wait` -> ZMQ handshake with the Frigate wire contract -> known-crop inference ->
fixed-tensor sequential benchmark (N=300 + 20 warmup, one 1x3x320x320 float32 tensor) -> 20
real frames compared with ONNX Runtime fp32. p50/p95/p99 are client-observed per-request
latencies; sustained req/s is N/total. Driver: `tools/xdna1/bench_sidecar.py` and
`frigate_client.py` against the appliance image; the client is a protocol stand-in, not stock
Frigate. No peak FPS is derived by reciprocating latency.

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

| Var | ONNX SHA-256 | Compile s | .rai MB | ZMQ p50 / p95 / p99 (ms) | Sustained req/s | Errors |
|---|---|---|---|---|---|---|
| T | `dd182859…` | 11.1 | 8.8 | 34.72 / 37.25 / 38.98 | 28.2 | none |
| S | `d5647702…` | 12.3 | 21.8 | 48.87 / 51.97 / 52.68 | 20.3 | none |
| M | `047ceb5d…` | 14.6 | 49.3 | 86.41 / 91.19 / 93.53 | 11.5 | none |
| C | `577a8d6e…` | 17.2 | 56.1 | 104.54 / 111.39 / 114.60 | 9.5 | none |
| E | `836dd820…` | 30.9 | 136.4 | 236.91 / 247.39 / 250.05 | 4.2 | none |

Full SHA-256: T `dd1828592a0e83c0735f92ff00da28f611457477e6919db092783ef4f3884083`,
S `d56477025ce2b74d21cd04e48454a983d44df4aae443e6f4ae2d92d27eab3e67`,
M `047ceb5ddef22f5c818b08afdb816a559a42a5b76b45fece79e710ba33cd11d6`,
C `577a8d6ebde75a51718888ff9a57359e453e648bfdaae4baed6577d1e2bdc72f`,
E `836dd82022f37170f25971ea6e8f69376e1ef468d5b6b2f0e05271e5fa60311d`.

* Every run: `prepare` (CPU) -> `activate` -> `health --ready` = 0 -> benchmark; no inhibition,
  no faults, clean stop, device idle afterwards. Class 0 detected on the known crop in every run.
* The first request after the idle window is 175-377 ms in every run (autosuspend, below).
* Peak compile RSS was not measured. No Frigate replay was run.
* Plan vs ONNX Runtime, fp32 plan executor, all six head tensors, max relative error:
  T 6.3e-6, S 3.0e-5, M 4.3e-6, C 3.7e-6 (checked on the host *after* those runs; their plan
  fingerprints are identical on the final code) and E 7.6e-6 (*before* its run; bf16 executor
  finite, 7.7e-2).
* Accuracy against ORT on the NPU, 20 real frames: only E was run with it (26/26 reference
  detections matched, none wrongly zero).
* E ran on the final code; T/S/M/C ran on an earlier build whose plans are unchanged.

## Results: dbro v2.2 (Frigate-trained, 18 classes)

From [dbro/frigate-detector-edgetpu-yolo9](https://github.com/dbro/frigate-detector-edgetpu-yolo9).

| Var | ONNX SHA-256 | Compile s | .rai MB | ZMQ p50 / p95 / p99 (ms) | Sustained req/s | Check |
|---|---|---|---|---|---|---|
| T | `31bb8404…` | 8.9 | 6.4 | 25.54 / 27.78 / 29.49 | 38.0 | 28/28 vs ORT |
| S | `50a97658…` | 9.6-10.0 | 15.7 | 36.89 / 39.39 / 42.45 | 26.2-26.6 | 46/46 vs ORT |
| M | `5ddaa527…` | 15.0 | 50.9 | 97.02 / 101.73 / 103.14 | 10.3 | 7/7 vs ORT |
| C | `cce32112…` | 19.2 | 55.9 | 102.60 / 109.78 / 112.36 | 9.7 | class 0 only |

T and S ran on an earlier build in the development container (2026-12-08), before the
appliance image; their checks are 50-frame runs of `eval_native_hw.py`. M ran on the final code.
Full SHA-256: T `31bb840430708cf0a9497fde6b1799e42923858fa4e969a94bf00d88c47d2366`,
S `50a97658a7522187260f4f9f8ab71b0db2eecea23f6111127492b62b524b3bd7`,
M `5ddaa527020b2d88f40ff641db7210cfab5677db2f834b1eb6bfaf2fa932c2e9`,
C `cce32112e317aa1c338eff0a09574c1ca361b0141726f3d116d518f942899271`.
Plan vs ORT (fp32): M 5.3e-7, C 8.4e-7 (checked after its run).

## Verdict and recommendation

* **All five 80-class variants run end to end on XDNA1** (T through E).
* **Frigate's default zmq timeout is 200 ms.** E (p50 237 ms) exceeds it on every request, and
  the first request after the NPU idles is 236-377 ms for M, C and E (175-180 ms for T and S).
* **Practical choice on XDNA1: S-320** (20 req/s, 49 ms), or **M-320** (11.5 req/s, 86 ms) if
  detection quality matters more and the NPU is kept awake. C (9.5 req/s) runs, but has
  little headroom; E is not live-usable at the default timeout.
* Even T sustains only 28 req/s. Size the detector from the measured req/s against your own
  camera count, frame rate and motion gating; no claim is made for eight cameras at 15 fps.
  Quality figures are upstream's COCO AP at 640; none was measured here.

## Accuracy of the earlier dbro S/T runs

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

## CPU and power (dbro S/T, earlier build)

* **CPU:** with native C DFL decode (`hp_decode_dfl_heads`), zero-copy IPC receive and
  fused input validation, sidecar CPU is **4.6-4.9 core-ms/req** on S-320 and
  **4.1 core-ms/req** on T-320 (down from 7.3-8.2 core-ms/req on S-320). ONNX Runtime
  fp32 on S-320 on the same CPU: 45.9 core-ms (1 thread, 46 ms) and 62.6 core-ms
  (4 threads, 20 ms).
* **Power:** the only sensor readable without root is whole-APU socket power
  (amdgpu hwmon `PPT`) on a noisy host (+-2 W). Interleaved 4x baseline windows gave
  +3.9 W over idle (22.8 W idle -> 26.7 W) on S-320 against +11.5 W (1T ORT) and
  +20.5 W (4T ORT); the latest sidecar benchmark runs read +0.6 to +3.0 W over idle on
  S-320 and +1.8 W on T-320 (all within the +-2 W host noise band). The Radeon 780M
  running the same model was **not** measured.

## First request after an idle gap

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
