"""(1) Frame-level equivalence of the native and numpy host paths on real hardware,
one process / one arena / one device: head outputs must be bit-identical on N frames
(native, numpy, native again, interleaved).
(2) Detection accuracy of the native path vs ORT fp32 on M frames.

usage: eval_native_hw.py XCLBIN STREAMS [N_EQ] [N_EVAL]  env MODEL IMAGES
"""

import glob
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import cv2
import numpy as np
import onnx
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src")
)
import npu_pipeline  # noqa: E402
import postproc  # noqa: E402

from frigate_xdna.models.contracts import RawYoloProfile, decode_yolo_raw  # noqa: E402

xb, sdir = sys.argv[1], sys.argv[2]
N_EQ = int(sys.argv[3]) if len(sys.argv) > 3 else 16
N_EV = int(sys.argv[4]) if len(sys.argv) > 4 else 50
MODEL = os.environ.get("MODEL", "/model/yolov9-s-v22-best_320.onnx")
imgs = sorted(glob.glob(os.path.join(os.environ.get("IMAGES", "/images"), "*.jpg")))

pipe = npu_pipeline.NpuPipeline.from_model(MODEL, xb, sdir)
pipe.attach_exec(onnx.shape_inference.infer_shapes(onnx.load(MODEL)))
print(
    "explicit CPU work:",
    pipe.describe()["cpu_host_passes"],
    "|",
    pipe.describe()["cpu_head_decode"],
)
sz = int(getattr(pipe.P, "input_size", 320))


def load(p):
    im = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
    arr = (cv2.resize(im, (sz, sz)).astype(np.float32) / 255.0).transpose(2, 0, 1)
    return np.ascontiguousarray(arr[None])


same = 0
dfl_same = 0

prof = RawYoloProfile(
    layout="cxcywh", coordinate_units="pixels", class_count=pipe.class_count
)
for p in imgs[:N_EQ]:
    x = load(p)
    a = pipe.infer_raw(x)
    b = pipe.infer_raw_numpy(x)
    c = pipe.infer_raw(x)
    same += bool(np.array_equal(a, b) and np.array_equal(a, c))
    d_c = pipe.infer_detections(x)
    d_ref = decode_yolo_raw(
        np.asarray(a[0], dtype=np.float64), prof, (float(sz), float(sz))
    )
    dfl_same += bool(np.allclose(d_c, d_ref, atol=1e-4, rtol=1e-4))
print(
    f"frame-level equivalence (native vs numpy vs native, same arena): "
    f"{same}/{N_EQ} frames bit-identical; native DFL decode matches decode_yolo_raw: "
    f"{dfl_same}/{N_EQ}"
)

so = ort.SessionOptions()
so.log_severity_level = 3
ref_s = ort.InferenceSession(MODEL, so, providers=["CPUExecutionProvider"])
in_name = ref_s.get_inputs()[0].name
ious, ds, nref = [], [], 0
for p in imgs[-N_EV:]:
    x = load(p)
    out = pipe.infer_raw(x)
    ref = ref_s.run(None, {in_name: x})[0]
    r = postproc.dets(ref, 0.6)
    i_, d_ = postproc.match_stats(r, postproc.dets(out, 0.3))
    ious += i_
    ds += d_
    nref += len(r)
ious, ds = np.array(ious), np.array(ds)
matched = int((ious > 0.5).sum())
print(
    f"native hardware path vs ORT fp32, {N_EV} frames: {matched}/{nref} reference "
    f"detections matched; IoU mean {ious.mean():.3f} min {ious.min():.3f} "
    f"p10 {np.percentile(ious, 10):.3f}; |score delta| mean {ds.mean():.3f} "
    f"max {ds.max():.3f}"
)
print(
    "segment medians (ms):",
    {f"{a}:{b}": round(float(np.median(v)), 2) for (a, b), v in pipe.seg_ms.items()},
)
