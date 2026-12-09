# YOLOv9 640 on XDNA1 (Phoenix, Ryzen 9 7940HS, 2026-12-09)

Scope: YOLOv9 T/S/M/C/E at **640 only** on one XDNA1 host, through the XDNA1 backend
(`xdna1-bf16-v1`), plus dbro's Frigate-trained S/M/C (18 classes). Side-by-side with XDNA2:
[SCALING-COMPARISON.md](SCALING-COMPARISON.md). 320 results: [YOLOV9-320-XDNA1.md](YOLOV9-320-XDNA1.md).
Method, host and runtime are the same as the 320 report (appliance image, `prepare` -> `activate` ->
N=300 + 20 warmup, one fixed tensor, then 20 real frames against ONNX Runtime fp32).
`BENCH_SIZE=640`. Not run: stock Frigate, a Frigate replay, power.

Before each NPU run the fp32 plan executor matched ONNX Runtime on all six head tensors
(max relative error <= 1.0e-4) and the bf16 executor was finite, on every graph below.

## Results

| Var | ONNX SHA-256 | Compile s | .rai MB | ZMQ p50 / p95 / p99 (ms) | Sustained req/s | 640/320 p50 | Accuracy vs ORT | First request after idle |
|---|---|---|---|---|---|---|---|---|
| T | `580b4520…` | 14.6 | 10.9 | 87.50 / 92.64 / 95.65 | 11.4 | 2.5x | 13/13 | 228 ms |
| S | `f63d58e1…` | 16.2 | 24.6 | 127.90 / 132.45 / 135.35 | 7.8 | 2.6x | 23/23 | 253 ms |
| M | `5f64f655…` | 29.4 | 53.4 | 250.00 / 255.13 / 258.39 | 4.0 | 2.9x | 24/24 | 395 ms |
| C | `3e9cf461…` | 36.1 | 60.7 | 308.12 / 315.32 / 321.65 | 3.2 | 2.9x | 26/26 | 440 ms |
| E | `9700852b…` | 82.3 | 145.8 | 696.67 / 706.70 / 716.87 | 1.4 | 2.9x | 32/32 | 827 ms |

dbro v2.2 (Frigate-trained, 18 classes):

| Var | ONNX SHA-256 | Compile s | .rai MB | ZMQ p50 / p95 / p99 (ms) | Sustained req/s | Accuracy vs ORT |
|---|---|---|---|---|---|---|
| S | `a2fffd93…` | 17.6 | 18.3 | 104.17 / 107.37 / 109.22 | 9.5 | 8/8 |
| M | `ef25f4bd…` | 30.5 | 53.2 | 243.34 / 248.09 / 252.16 | 4.1 | 8/8 |
| C | `f2ab4456…` | 36.0 | 60.5 | 301.36 / 308.38 / 313.38 | 3.3 | 9/9 |

Full SHA-256 (oritromax/YOLOv9-onnx, 80 classes):
T `580b45204e6edbf1f134bc40a3cdce4b13a500f0f2b13b11caa6071216ccd6e3`,
S `f63d58e1f047e961100fb6ba5d085d83c46e7f67c2959e2e69f704f92ab5e700`,
M `5f64f655d8f3f2f59794befec8c77b4bc66ac383d2c1237e92451131dedaed13`,
C `3e9cf46173e788960e263e74cf0a240631d463b8445c50655f6cb144bb3899e1`,
E `9700852bc06cd68f2ebfdb818b5a1fa34e9958ec15e957b51591653995d234de`.
dbro v2.2: S `a2fffd93c6574f87a45122c0d06d5627103fe7c3f2c3fbd202e3d9bcc49d3cdb`,
M `ef25f4bd27bab96e9d4271daf722f48e28b15a2ea08033a888f3b914b80c04cf`,
C `f2ab445655ab601829871c12661837630b8f839365ed70837ae3991262af932f`.

Every run: `health --ready` = 0, no inhibition, no faults, "wrongly zero" replies 0, clean stop,
device idle afterwards. Peak compile RSS was not measured.

## Verdict

* All eight 640 graphs compile and serve correctly, T-640 included (87.5 ms, 13/13 matched).
* 640 costs about 2.5-2.9x the 320 latency.
* Against Frigate's default 200 ms zmq timeout, only **T (87.5 ms), S (127.9 ms) and dbro S
  (104.2 ms)** fit with margin. M, C and E exceed it on every request. The first request after
  an idle gap exceeds 200 ms for all variants (228-827 ms).
* **Recommendation:** use 320 on XDNA1 ([YOLOV9-320-XDNA1.md](YOLOV9-320-XDNA1.md)); Frigate
  crops the motion region to the detector size, so 640 mainly adds latency here. If 640 is
  needed, S-640 (7.8 req/s) is the largest variant that stays under the timeout.
