"""Hardware test of the XDNA1 worker through the production spawn path (frigate_xdna.runtime.native.NativeWorker): LOAD a model.rai, INFER real frames, check detections against
ORT fp32 (same decoder), exercise the refusals, retire cleanly.  usage: test_worker_hw.py MODEL.rai WORKER_BIN [N]   env MODEL IMAGES"""
import glob
import os
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from frigate_xdna.models.contracts import RawYoloProfile, decode_yolo_raw
from frigate_xdna.runtime import native

rai, wbin = sys.argv[1], sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 12
MODEL = os.environ.get("MODEL", "/model/yolov9-s-v22-best_320.onnx"); imgs = sorted(glob.glob(os.path.join(os.environ.get("IMAGES", "/images"), "*.jpg")))[-N:]
def load(p): return np.ascontiguousarray((cv2.resize(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB), (320, 320)).astype(np.float32) / 255.0).transpose(2, 0, 1)[None])
so = ort.SessionOptions(); so.log_severity_level = 3; ref = ort.InferenceSession(MODEL, so, providers=["CPUExecutionProvider"])
prof = RawYoloProfile(layout="cxcywh", coordinate_units="pixels", class_count=18)
def iou(a, b):
    y1, x1, y2, x2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]); i = max(0, y2 - y1) * max(0, x2 - x1)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)
w = native.NativeWorker.spawn(wbin, ["/usr/lib/x86_64-linux-gnu"], xrt_root="/usr")
t0 = time.time(); w.load(rai, 1, "digest", 18, timeout_s=60); print(f"LOAD ok in {time.time() - t0:.1f} s")
fails = 0; matched = refs = 0; lat = []
for p in imgs:
    x = load(p); t0 = time.perf_counter(); out = np.frombuffer(w.infer(x.tobytes(), [1, 3, 320, 320], 1, 5.0), dtype="<f4").reshape(20, 6); lat.append(time.perf_counter() - t0)
    want = decode_yolo_raw(ref.run(None, {"images": x})[0][0].astype(np.float64), prof, (320.0, 320.0))
    for r in want[want[:, 1] >= 0.6]:
        refs += 1; cand = [(iou(r[2:6], o[2:6]), o[1]) for o in out if o[1] > 0 and o[0] == r[0]]
        if cand and max(cand)[0] > 0.5: matched += 1
    if not (np.isfinite(out).all() and (np.diff(out[:, 1]) <= 1e-7).all()): fails += 1
print(f"{len(imgs)} frames via IPC: {matched}/{refs} reference detections matched (IoU > 0.5, same class); malformed frames: {fails}; per-request latency p50 {np.median(lat) * 1e3:.1f} ms max {max(lat) * 1e3:.1f} ms")
def expect(label, fn, code):
    try: fn(); print(f"  {label}: NOT refused"); return 1
    except native.WorkerError as e: ok = e.code == code; print(f"  {label}: {e.code} {'ok' if ok else 'UNEXPECTED (wanted ' + code + ')'}"); return 0 if ok else 1
x = load(imgs[0]); bad = 0
bad += expect("wrong shape", lambda: w.infer(np.zeros((1, 3, 640, 640), np.float32).tobytes(), [1, 3, 640, 640], 1, 5.0), "INVALID_TENSOR")
bad += expect("NaN tensor", lambda: w.infer(np.full((1, 3, 320, 320), np.nan, np.float32).tobytes(), [1, 3, 320, 320], 1, 5.0), "INVALID_TENSOR")
bad += expect("wrong generation", lambda: w.infer(x.tobytes(), [1, 3, 320, 320], 2, 5.0), "INVALID_ARGS")
print("still serves after refusals:", np.frombuffer(w.infer(x.tobytes(), [1, 3, 320, 320], 1, 5.0), dtype="<f4").shape == (120,))
w.retire(); print("retired, child exit code", w._proc.returncode)
w2 = native.NativeWorker.spawn(wbin, ["/usr/lib/x86_64-linux-gnu"], xrt_root="/usr")
bad += expect("LOAD with wrong class_count", lambda: w2.load(rai, 1, "digest", 80, timeout_s=60), "INVALID_MODEL"); w2.retire()
print("RESULT:", "PASS" if not bad and not fails and matched == refs else "FAIL")
