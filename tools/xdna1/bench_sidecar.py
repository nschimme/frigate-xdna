"""Benchmark of a running XDNA1 sidecar in the protocol of docs/YOLOV9-320-SCALING.md.

ZMQ handshake -> known-crop person check -> fixed-tensor sequential benchmark
(N requests after WARMUP warmups, one 1x3xSZxSZ tensor, SZ from env BENCH_SIZE,
default 320); client-observed p50/p95/p99,
sustained req/s = N / total. Also: CPU time of the sidecar processes (manager + worker)
per request, and the SoC power sensor (amdgpu PPT) during the run against idle windows
before and after.

usage: bench_sidecar.py ENDPOINT MODEL.onnx IMAGE [N] [WARMUP]
"""

import json
import os
import sys
import threading
import time

import cv2
import numpy as np
import zmq

endpoint, model_path, image = sys.argv[1], sys.argv[2], sys.argv[3]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 300
WARM = int(sys.argv[5]) if len(sys.argv) > 5 else 20
SZ = int(os.environ.get("BENCH_SIZE", "320"))

ctx = zmq.Context()
sock = ctx.socket(zmq.REQ)
sock.setsockopt(zmq.RCVTIMEO, 60000)
sock.setsockopt(zmq.LINGER, 0)
sock.connect(endpoint)

name = os.path.basename(model_path)
sock.send_json({"model_request": True, "model_name": name})
sock.recv()
with open(model_path, "rb") as f:
    model_bytes = f.read()
sock.send_multipart(
    [json.dumps({"model_data": True, "model_name": name}).encode(), model_bytes]
)
r = json.loads(sock.recv())
if not (r.get("model_saved") and r.get("model_loaded")):
    print("handshake failed:", r)
    sys.exit(3)

rgb = cv2.cvtColor(cv2.imread(image), cv2.COLOR_BGR2RGB)
x = np.ascontiguousarray(
    (cv2.resize(rgb, (SZ, SZ)).astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
)
hdr = json.dumps(
    {"shape": [1, 3, SZ, SZ], "dtype": "float32", "model_type": "yologeneric"}
).encode()
body = x.tobytes()


def req():
    sock.send_multipart([hdr, body])
    return np.frombuffer(sock.recv(), dtype="<f4").reshape(20, 6)


det = req()
top = [(int(d[0]), round(float(d[1]), 3)) for d in det[:3] if d[1] > 0]
print("known-crop check: top detections (class, score):", top)


def sidecar_pids():
    out = []
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                with open(f"/proc/{d}/cmdline", "rb") as f:
                    c = f.read().replace(b"\0", b" ").decode()
            except OSError:
                continue
            if "frigate_xdna serve" in c or "fxdna_worker_xdna1" in c:
                out.append(int(d))
    return out


def cpu_s(pids):
    t = 0.0
    for p in pids:
        try:
            with open(f"/proc/{p}/stat") as f:
                st = f.read()
            fields = st[st.rindex(")") + 2 :].split()
            t += (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
        except OSError:
            pass
    return t


hw = None
for d in os.listdir("/sys/class/hwmon"):
    with open(os.path.join("/sys/class/hwmon", d, "name")) as f:
        if f.read().strip() == "amdgpu":
            hw = os.path.join("/sys/class/hwmon", d)
            break


def watts():
    with open(os.path.join(hw, "power1_input")) as f:
        return int(f.read()) / 1e6


def window(fn):
    samples = []
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            samples.append(watts())
            time.sleep(0.05)

    th = threading.Thread(target=sampler)
    th.start()
    res = fn()
    stop.set()
    th.join()
    return res, float(np.median(samples))


for _ in range(WARM):
    req()
pids = sidecar_pids()


def idle():
    time.sleep(20)


_, p_idle0 = window(idle)


def run():
    c0 = cpu_s(pids)
    t0 = time.perf_counter()
    lat = []
    for _ in range(N):
        t = time.perf_counter()
        req()
        lat.append(time.perf_counter() - t)
    return lat, time.perf_counter() - t0, cpu_s(pids) - c0


(lat, total, cpu), p_run = window(run)
_, p_idle1 = window(idle)
lat = np.array(lat) * 1e3
p50, p95, p99 = (np.percentile(lat, q) for q in (50, 95, 99))
print(f"N={N} (+{WARM} warmup), sequential, one fixed 1x3x{SZ}x{SZ} tensor over zmq")
print(
    f"client-observed latency p50 {p50:.2f} / p95 {p95:.2f} / p99 {p99:.2f} ms "
    f"(min {lat.min():.2f}, max {lat.max():.2f}); sustained {N / total:.1f} req/s"
)
print(
    f"slowest request: #{int(np.argmax(lat)) + 1} of {N} ({lat.max():.1f} ms), "
    f"the first request after the idle window was {lat[0]:.1f} ms"
)

# NPU runtime power management: device autosuspends after ~5 s idle
gaps = {}
for gap in (1, 3, 8, 30):
    req()
    time.sleep(gap)
    t = time.perf_counter()
    req()
    first = time.perf_counter() - t
    t = time.perf_counter()
    req()
    second = time.perf_counter() - t
    gaps[gap] = (first * 1e3, second * 1e3)
print(
    "first / second request after an idle gap:",
    {f"{g}s": f"{a:.1f} / {b:.1f} ms" for g, (a, b) in gaps.items()},
)
print(
    f"sidecar CPU (manager + worker, user+system, pids {pids}): "
    f"{cpu / N * 1e3:.1f} core-ms per request"
)
p_delta = p_run - (p_idle0 + p_idle1) / 2
print(
    f"SoC power (amdgpu PPT, 20 Hz median): idle before {p_idle0:.1f} W, "
    f"during the run {p_run:.1f} W, idle after {p_idle1:.1f} W -> "
    f"+{p_delta:.1f} W (noisy host: +-2 W)"
)
