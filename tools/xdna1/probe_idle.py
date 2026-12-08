"""Where does the first request after an idle gap spend its extra time? Per-segment device time and host time of a frame right after a gap vs a warm frame.
usage: probe_idle.py XCLBIN STREAMS [GAP_S ...]   env MODEL IMAGES"""
import glob
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import npu_pipeline

xb, sdir = sys.argv[1], sys.argv[2]; gaps = [float(g) for g in sys.argv[3:]] or [0.5, 2, 10]
MODEL = os.environ.get("MODEL", "/model/yolov9-s-v22-best_320.onnx"); img = sorted(glob.glob(os.path.join(os.environ.get("IMAGES", "/images"), "*.jpg")))[0]
x = np.ascontiguousarray((cv2.resize(cv2.cvtColor(cv2.imread(img), cv2.COLOR_BGR2RGB), (320, 320)).astype(np.float32) / 255.0).transpose(2, 0, 1)[None])
p = npu_pipeline.NpuPipeline.from_model(MODEL, xb, sdir)
for _ in range(20): p.infer_raw(x)
def one():
    n0 = len(p.seg_ms[p.P.segments[0]]); t = time.perf_counter(); p.infer_raw(x); tot = (time.perf_counter() - t) * 1e3
    seg = [v[n0] for v in p.seg_ms.values()]
    return tot, sum(seg), seg
tot, dev, seg = one(); print(f"warm            : total {tot:6.1f} ms = device {dev:5.1f} + host {tot - dev:5.1f}")
for g in gaps:
    time.sleep(g); tot, dev, seg = one()
    print(f"after {g:>4.1f} s idle: total {tot:6.1f} ms = device {dev:5.1f} + host {tot - dev:5.1f}; segments " + " ".join(f"{s:.1f}" for s in seg))
    tot, dev, seg = one(); print(f"  next frame    : total {tot:6.1f} ms = device {dev:5.1f} + host {tot - dev:5.1f}")
