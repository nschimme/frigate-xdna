# YOLOv9 640 on XDNA1 (Phoenix, Ryzen 9 7940HS, 2026-12-13)

Scope: YOLOv9 T/S/M/C/E at **640 only** on one XDNA1 host, through the XDNA1 backend
(`xdna1-bf16-v1`), plus dbro's Frigate-trained S/M/C (18 classes). Side-by-side with XDNA2:
[SCALING-COMPARISON.md](SCALING-COMPARISON.md). 320 results: [YOLOV9-320-XDNA1.md](YOLOV9-320-XDNA1.md).
Method, host and runtime match the 320 report (offline `check_stream.py` = 0 problems across
every segment, appliance image, `prepare` -> `activate` -> `health --ready` = 0 -> N=300 + 20
warmup, one fixed tensor, CPU from the container's cgroup `cpu.stat`, then 20 real frames against ONNX
Runtime fp32). Measured on 2026-12-13, before the rebase (see the 320 report). `BENCH_SIZE=640`. Not run: stock Frigate, a Frigate replay, power.

Before the hardware sweep, `plan_model.build`, `plan_model.check`, offline `compile_model`, and
`check_stream.py` passed with 0 problems on every graph below.

## Results

| Var | ONNX SHA-256 | Compile s | .rai MB | ZMQ p50 / p95 / p99 (ms) | Sustained req/s | CPU (core-ms) | 640/320 p50 | Accuracy vs ORT | First request after idle |
|---|---|---|---|---|---|---|---|---|---|
| T | `580b4520…` | 10.4 | 9.5 | 51.69 / 54.56 / 56.68 | 19.1 | 14.7 | 2.7x | 13/13 | 187 ms |
| S | `f63d58e1…` | 11.0 | 22.3 | 66.73 / 70.06 / 71.76 | 14.8 | 16.7 | 2.8x | 23/23 | 211 ms |
| M | `5f64f655…` | 14.6 | 49.7 | 123.81 / 129.04 / 130.81 | 8.0 | 30.8 | 3.0x | 24/24 | 258 ms |
| C | `3e9cf461…` | 18.9 | 56.3 | 134.99 / 139.65 / 141.96 | 7.4 | 27.0 | 3.0x | 26/26 | 285 ms |
| E | `9700852b…` | 38.6 | 137.8 | 292.86 / 299.42 / 302.15 | 3.4 | 55.0 | 3.1x | 32/32 | 441 ms |

dbro v2.2 (Frigate-trained, 18 classes):

| Var | ONNX SHA-256 | Compile s | .rai MB | ZMQ p50 / p95 / p99 (ms) | Sustained req/s | CPU (core-ms) | Accuracy vs ORT | First request after idle |
|---|---|---|---|---|---|---|---|---|
| S | `a2fffd93…` | 11.2 | 16.4 | 52.22 / 54.52 / 55.87 | 18.9 | 8.8 | 8/8 | 187 ms |
| M | `ef25f4bd…` | 14.3 | 49.6 | 115.60 / 121.07 / 121.91 | 8.6 | 23.4 | 8/8 | 246 ms |
| C | `f2ab4456…` | 18.1 | 56.2 | 127.50 / 131.44 / 132.59 | 7.8 | 19.6 | 9/9 | 265 ms |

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

* All eight 640 graphs compile in 10.4–38.6 s, pass `check_stream.py` with 0 problems, and match
  ONNX Runtime on every reference detection (`RESULT: PASS`, 0 wrongly zero replies).
* 640 costs 2.7–3.1x the 320 latency (`2.0–2.4x` faster than the initial XDNA1 release).
* Against Frigate's default 200 ms zmq timeout, **T (51.7 ms), S (66.7 ms), dbro S (52.2 ms),
  M (123.8 ms), dbro M (115.6 ms), C (135.0 ms), and dbro C (127.5 ms)** all stay under 200 ms on
  warm requests; **E-640 (292.9 ms)** still exceeds it. The first request after idle exceeds
  200 ms for S/M/C/E-640 (`211–441 ms`), while T-640 and dbro S-640 stay at `187 ms`.
* **Recommendation:** use 320 on XDNA1 ([YOLOV9-320-XDNA1.md](YOLOV9-320-XDNA1.md)); Frigate
  crops the motion region to the detector size, so 640 mainly adds latency here. When 640 is
  needed, S-640 (`14.8–18.9 req/s`) or M/C-640 (`7.4–8.6 req/s` when kept awake) run reliably
  under the timeout.
