# XDNA2 vs XDNA1: YOLOv9 scaling

The only page where the two platforms share a table. Per-platform results, setup and
caveats live on their own pages:

| | XDNA2 (Ryzen AI Max, Strix Halo) | XDNA1 (Ryzen 7040/8040, Phoenix / Hawk Point) |
|---|---|---|
| Results | [320](YOLOV9-320-SCALING.md), [640](YOLOV9-640-SCALING.md) | [320](YOLOV9-320-XDNA1.md), [640](YOLOV9-640-XDNA1.md) |
| Setup | [README](../README.md) | [XDNA1.md](XDNA1.md) |

Same protocol on both (fresh cache, `prepare`, `activate`, N=300 + 20 warmup sequential
requests, one fixed tensor over ZMQ). Weights: the XDNA1 runs use the 80-class Frigate-route
exports of [oritromax/YOLOv9-onnx](https://github.com/oritromax/YOLOv9-onnx), which have the
same sizes as the XDNA2 files but different hashes. Hosts differ (Strix Halo vs one
Ryzen 9 7940HS), so this is a platform comparison, not a controlled one.

## 320x320

XDNA1 p50/req/s from the 2026-12-15 re-sweep; XDNA2 and XDNA1 640 from 2026-09-24 / 2026-12-13.

| Var | XDNA2 p50 | XDNA2 req/s | XDNA1 p50 | XDNA1 req/s | XDNA1 slower |
|---|---:|---:|---:|---:|---:|
| T | 7.37 ms | 134.0 | 18.04 ms | 53.8 | 2.4x |
| S | 8.98 ms | 110.3 | 22.61 ms | 43.0 | 2.5x |
| M | 13.13 ms | 75.4 | 36.86 ms | 26.6 | 2.8x |
| C | 14.09 ms | 70.6 | 40.77 ms | 24.1 | 2.9x |
| E | 69.36 ms | 14.4 | 85.32 ms | 11.6 | 1.2x |

## 640x640

| Var | XDNA2 p50 | XDNA2 req/s | XDNA1 p50 | XDNA1 req/s | XDNA1 slower |
|---|---:|---:|---:|---:|---:|
| T | refused (non-finite probe, twice) | - | 51.69 ms | 19.1 | - |
| S | 20.00 ms | 49.8 | 66.73 ms | 14.8 | 3.3x |
| M | 34.44 ms | 28.9 | 123.81 ms | 8.0 | 3.6x |
| C | 35.19 ms | 28.3 | 134.99 ms | 7.4 | 3.8x |
| E | 224.81 ms | 4.4 | 292.86 ms | 3.4 | 1.3x |

## Cold compile

| Var | XDNA2 320 | XDNA1 320 | XDNA2 640 | XDNA1 640 |
|---|---:|---:|---:|---:|
| T | 434.0 s | 9.7 s | refused | 10.4 s |
| S | 547.4 s | 9.9 s | 906.1 s | 11.0 s |
| M | 595.8 s | 11.5 s | 1190.8 s | 14.6 s |
| C | 631.8 s | 15.0 s | 941.3 s | 18.9 s |
| E | 968.9 s | 26.5 s | 1498.5 s | 38.6 s |

## What differs in practice

* **Recommended model:** C-320 on XDNA2 (the quality/performance inflection); S-320, or
  M-320 / C-320 if quality matters more, on XDNA1: T/S/M/C/E-320 (`18–85 ms`) and T/S/M/C-640
  (`52–135 ms`) all fit under Frigate's 200 ms default zmq timeout on warm requests, while E-640
  (`293 ms`) exceeds it. Keep the NPU awake if first-after-idle timeouts (`166–441 ms`) matter.
* **Capacity:** XDNA1 sustains 11.6–53.8 req/s at 320 (up to 56.4 req/s on 18-class `dbro` S-320)
  and 3.4–19.1 req/s at 640; XDNA2 sustains 14–134 req/s at 320. Size the detector from the
  measured req/s against your own camera count, frame rate and motion gating.
* **Compile:** XDNA1's open toolchain compiles in 10–39 s; XDNA2's vendor flow takes 7–25 minutes.
* **First request after an idle gap:** 128–441 ms on XDNA1 (runtime autosuspend); not
  characterized on XDNA2.
* Power was not measured on XDNA2; on XDNA1 only a noisy whole-APU sensor was read.
