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

| Var | XDNA2 p50 | XDNA2 req/s | XDNA1 p50 | XDNA1 req/s | XDNA1 slower |
|---|---:|---:|---:|---:|---:|
| T | 7.37 ms | 134.0 | 34.72 ms | 28.2 | 4.7x |
| S | 8.98 ms | 110.3 | 48.87 ms | 20.3 | 5.4x |
| M | 13.13 ms | 75.4 | 86.41 ms | 11.5 | 6.6x |
| C | 14.09 ms | 70.6 | 104.54 ms | 9.5 | 7.4x |
| E | 69.36 ms | 14.4 | 236.91 ms | 4.2 | 3.4x |

## 640x640

| Var | XDNA2 p50 | XDNA2 req/s | XDNA1 p50 | XDNA1 req/s | XDNA1 slower |
|---|---:|---:|---:|---:|---:|
| T | refused (non-finite probe, twice) | - | 87.50 ms | 11.4 | - |
| S | 20.00 ms | 49.8 | 127.90 ms | 7.8 | 6.4x |
| M | 34.44 ms | 28.9 | 250.00 ms | 4.0 | 7.3x |
| C | 35.19 ms | 28.3 | 308.12 ms | 3.2 | 8.8x |
| E | 224.81 ms | 4.4 | 696.67 ms | 1.4 | 3.1x |

## Cold compile

| Var | XDNA2 320 | XDNA1 320 | XDNA2 640 | XDNA1 640 |
|---|---:|---:|---:|---:|
| T | 434.0 s | 11.1 s | refused | 14.6 s |
| S | 547.4 s | 12.3 s | 906.1 s | 16.2 s |
| M | 595.8 s | 14.6 s | 1190.8 s | 29.4 s |
| C | 631.8 s | 17.2 s | 941.3 s | 36.1 s |
| E | 968.9 s | 30.9 s | 1498.5 s | 82.3 s |

## What differs in practice

* **Recommended model:** C-320 on XDNA2 (the quality/performance inflection); S-320, or M-320
  if quality matters more, on XDNA1, because Frigate's default zmq timeout is 200 ms: E-320
  exceeds it, C-320 has little headroom (first request after idle: 240 ms), and 640 exceeds
  it above S.
* **Capacity:** XDNA1 sustains 4-28 req/s at 320; XDNA2 sustains 14-134. Size the detector
  from the measured req/s against your own camera count, frame rate and motion gating.
* **Compile:** XDNA1's open toolchain compiles in seconds; XDNA2's vendor flow takes 7-25 minutes.
* **First request after an idle gap:** 175-827 ms on XDNA1 (runtime autosuspend); not
  characterized on XDNA2.
* Power was not measured on XDNA2; on XDNA1 only a noisy whole-APU sensor was read.
