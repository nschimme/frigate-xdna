"""A stand-in for Frigate's zmq detector client (frigate/detectors/plugins/zmq_ipc.py
wire contract, docs/INTERFACES.md section 3): model handshake, model transfer, then
inference requests of raw float32 [1,3,320,320] answered by a 480-byte [20,6] frame.
Compares the detections with ORT fp32 on the same frames.

usage: frigate_client.py ENDPOINT MODEL.onnx [N]   env IMAGES
"""

import glob
import json
import os
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort
import zmq

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src")
)
from frigate_xdna.models.contracts import RawYoloProfile, decode_yolo_raw  # noqa: E402

endpoint, model_path = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 40
imgs = sorted(
    glob.glob(os.path.join(os.environ.get("IMAGES", "/images"), "*.jpg"))
)[-N:]

ctx = zmq.Context()
sock = ctx.socket(zmq.REQ)
sock.setsockopt(zmq.RCVTIMEO, 60000)
sock.setsockopt(zmq.LINGER, 0)
sock.connect(endpoint)

name = os.path.basename(model_path)
with open(model_path, "rb") as f:
    data = f.read()
sock.send_json({"model_request": True, "model_name": name})
r = json.loads(sock.recv())
print("model_request ->", r)

t_hs = time.perf_counter()
sock.send_multipart(
    [json.dumps({"model_data": True, "model_name": name}).encode(), data]
)
r = json.loads(sock.recv())
print(f"model_data    -> {r}  (handshake {(time.perf_counter() - t_hs) * 1e3:.0f} ms)")
if not (r.get("model_saved") and r.get("model_loaded")):
    print("model not loaded:", r)
    sys.exit(3)


so = ort.SessionOptions()
so.log_severity_level = 3
ref = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
in_meta = ref.get_inputs()[0]
out_meta = ref.get_outputs()[0]
in_name = in_meta.name
sz = int(in_meta.shape[2])
cc = int(out_meta.shape[1]) - 4
prof = RawYoloProfile(layout="cxcywh", coordinate_units="pixels", class_count=cc)


def load(p):
    rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
    arr = (cv2.resize(rgb, (sz, sz)).astype(np.float32) / 255.0).transpose(2, 0, 1)
    return np.ascontiguousarray(arr[None])


def iou(a, b):
    y1, x1 = max(a[0], b[0]), max(a[1], b[1])
    y2, x2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, y2 - y1) * max(0, x2 - x1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / (union + 1e-9)


lat, refs, matched, zero, nodetector = [], 0, 0, 0, 0
for p in imgs:
    x = load(p)
    hdr = {"shape": [1, 3, sz, sz], "dtype": "float32", "model_type": "yologeneric"}
    t0 = time.perf_counter()
    sock.send_multipart([json.dumps(hdr).encode(), x.tobytes()])
    out = sock.recv()
    lat.append(time.perf_counter() - t0)
    det = np.frombuffer(out, dtype="<f4").reshape(20, 6)
    want = decode_yolo_raw(
        ref.run(None, {in_name: x})[0][0].astype(np.float64),
        prof,
        (float(sz), float(sz)),
    )
    if not det.any():
        zero += 1
        # ORT sees something at the manager's 0.25 threshold, yet reply is zero
        if want[:, 1].max() > 0:
            nodetector += 1
    for rw in want[want[:, 1] >= 0.6]:
        refs += 1
        c = [iou(rw[2:6], o[2:6]) for o in det if o[1] > 0 and o[0] == rw[0]]
        matched += bool(c) and max(c) > 0.5

lat = np.array(lat) * 1e3
p50 = np.median(lat[3:])
p99 = np.percentile(lat[3:], 99)
print(
    f"{len(imgs)} frames over zmq: {matched}/{refs} reference detections matched; "
    f"all-zero replies: {zero} (of which wrongly zero, ORT sees objects >= 0.25: "
    f"{nodetector}); round trip p50 {p50:.1f} ms p99 {p99:.1f} ms (first 3 excluded)"
)
ok = matched == refs and refs > 0 and nodetector == 0 and zero < len(imgs)
print("RESULT:", "PASS" if ok else "FAIL")
