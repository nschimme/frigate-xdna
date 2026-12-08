"""Hardware check of the artifact path: build model.rai from the compiled files, load it with NpuPipeline.from_artifact (the worker's path) and require outputs
bit-identical to the from_model pipeline on N frames.  usage: test_artifact.py XCLBIN STREAMS [N]  env MODEL IMAGES"""
import glob
import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_artifact
import npu_pipeline

xb, sdir = sys.argv[1], sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 8
MODEL = os.environ.get("MODEL", "/model/yolov9-s-v22-best_320.onnx"); imgs = sorted(glob.glob(os.path.join(os.environ.get("IMAGES", "/images"), "*.jpg")))[:N]
out = os.path.join(tempfile.mkdtemp(), "model.rai"); make_artifact.build_artifact(MODEL, xb, sdir, out); print("artifact", round(os.path.getsize(out) / 1e6, 1), "MB")
def load(p): return np.ascontiguousarray((cv2.resize(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB), (320, 320)).astype(np.float32) / 255.0).transpose(2, 0, 1)[None])
a, mf = npu_pipeline.NpuPipeline.from_artifact(out)
ya = [a.infer_raw(load(p)) for p in imgs]
del a
b = npu_pipeline.NpuPipeline.from_model(MODEL, xb, sdir); yb = [b.infer_raw(load(p)) for p in imgs]
print(f"artifact pipeline vs model pipeline: {sum(bool(np.array_equal(x, y)) for x, y in zip(ya, yb))}/{N} frames bit-identical")
