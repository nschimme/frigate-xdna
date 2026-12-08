"""Marginal SoC power of the detector paths from the amdgpu hwmon PPT sensor (socket power of the whole APU incl. CPU, GPU, NPU; readable without root).
Interleaved windows of: idle, NPU path, ORT 1 / 4 threads, each flat out and paced at RATE fps; 20 Hz sampling, per-window median; marginal W = window - the median of the idle windows around it.
usage: measure_power.py XCLBIN STREAMS [WINDOW_S] [REPEATS] [RATE]    env MODEL IMAGES"""
import glob
import os
import sys
import threading
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import npu_pipeline

xb, sdir = sys.argv[1], sys.argv[2]; WIN = float(sys.argv[3]) if len(sys.argv) > 3 else 20; REP = int(sys.argv[4]) if len(sys.argv) > 4 else 4; RATE = float(sys.argv[5]) if len(sys.argv) > 5 else 10
MODEL = os.environ.get("MODEL", "/model/yolov9-s-v22-best_320.onnx"); imgs = sorted(glob.glob(os.path.join(os.environ.get("IMAGES", "/images"), "*.jpg")))[:8]
hw = next(os.path.join("/sys/class/hwmon", d) for d in os.listdir("/sys/class/hwmon") if open(os.path.join("/sys/class/hwmon", d, "name")).read().strip() == "amdgpu")
def watts(kind="power1_input"): return int(open(os.path.join(hw, kind)).read()) / 1e6
pipe = npu_pipeline.NpuPipeline.from_model(MODEL, xb, sdir)
def sess(th):
    so = ort.SessionOptions(); so.log_severity_level = 3; so.intra_op_num_threads = th; so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(MODEL, so, providers=["CPUExecutionProvider"])
o1, o4 = sess(1), sess(4)
frames = [np.ascontiguousarray((cv2.resize(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB), (320, 320)).astype(np.float32) / 255.0).transpose(2, 0, 1)[None]) for p in imgs]
fns = {"npu": lambda x: pipe.infer(x), "ort1": lambda x: o1.run(None, {"images": x}), "ort4": lambda x: o4.run(None, {"images": x})}
def window(fn, paced):
    """returns (median W over the window, frames done, seconds)"""
    samples = []; stop = threading.Event()
    def sampler():
        while not stop.is_set(): samples.append(watts()); time.sleep(0.05)
    th = threading.Thread(target=sampler); th.start(); t0 = time.perf_counter(); n = 0; nxt = t0
    while time.perf_counter() - t0 < WIN:
        if fn is None: time.sleep(0.05); continue
        fn(frames[n % len(frames)]); n += 1
        if paced: nxt += 1.0 / RATE; d = nxt - time.perf_counter(); time.sleep(d) if d > 0 else None
    dt = time.perf_counter() - t0; stop.set(); th.join()
    return float(np.median(samples)), n, dt, float(np.mean(samples))
plan = [("idle", None, False)] + [(f"{k} flat", fns[k], False) for k in ("npu", "ort1", "ort4")] + [(f"{k} @{RATE:g}/s", fns[k], True) for k in ("npu", "ort1", "ort4")]
for k in fns:
    for i in range(10): fns[k](frames[i % len(frames)])          # warm
res = {name: [] for name, _, _ in plan}; idle_w = []
for rep in range(REP):
    for name, fn, paced in plan:
        w, n, dt, mean = window(fn, paced); res[name].append((w, n / dt)); 
        if name == "idle": idle_w.append(w)
        print(f"rep {rep} {name:12s}: median {w:5.2f} W (mean {mean:5.2f}), {n / dt:5.1f} fps", flush=True)
base = float(np.median(idle_w)); print(f"\nidle median {base:.2f} W (windows: {', '.join(f'{v:.1f}' for v in idle_w)})")
print(f"{'path':14s} {'W (median)':>10s} {'marginal W':>10s} {'fps':>6s} {'mJ/frame':>9s}")
for name, _, _ in plan[1:]:
    w = float(np.median([a for a, _ in res[name]])); fps = float(np.median([b for _, b in res[name]])); mw = w - base
    print(f"{name:14s} {w:10.2f} {mw:10.2f} {fps:6.1f} {mw / fps * 1e3:9.0f}")
