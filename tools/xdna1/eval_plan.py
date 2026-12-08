"""Whole-model CPU evaluation of the plan with bf16 weights/activations and the table SiLU on N frames, with the detection metric against ORT fp32 (the model's own detections).
usage: eval_plan.py N [fp32|bf16] ; env MODEL, IMAGES (glob dir)"""
import glob, os, sys, time
import numpy as np, onnx, onnxruntime as ort, cv2
from onnx import shape_inference, utils
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan, plan_model, plan_exec, postproc

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
mode = sys.argv[2] if len(sys.argv) > 2 else "bf16"
MODEL = os.environ.get("MODEL", "/model/yolov9-s-v22-best_320.onnx"); IMGS = sorted(glob.glob(os.path.join(os.environ.get("IMAGES", "/images"), "*.jpg")))[-N:]
model = shape_inference.infer_shapes(onnx.load(MODEL)); P = plan_model.build(model, 128)
assert not plan_model.check(P)
heads = [l.out_tensor for l in P.layers if l.spec.mode == 0]
utils.extract_model(MODEL, "/tmp/head.onnx", heads, ["output"])
so = ort.SessionOptions(); so.log_severity_level = 3
head = ort.InferenceSession("/tmp/head.onnx", so, providers=["CPUExecutionProvider"]); full = ort.InferenceSession(MODEL, so, providers=["CPUExecutionProvider"])
ious, ds, nref, t_exec = [], [], 0, 0.0
for p in IMGS:
    im = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB); x = (cv2.resize(im, (320, 320)).astype(np.float32) / 255.0).transpose(2, 0, 1)[None].copy()
    ex = plan_exec.Exec(P, model, fp32=(mode == "fp32"))
    t0 = time.time(); ex.run(x[0].transpose(1, 2, 0)); t_exec += time.time() - t0
    feed = {h.name: ex.get(h.name).transpose(2, 0, 1)[None] for h in head.get_inputs()}
    out = head.run(None, feed)[0]; ref = full.run(None, {"images": x})[0]
    r = postproc.dets(ref, 0.6); i_, d_ = postproc.match_stats(r, postproc.dets(out, 0.3)); ious += i_; ds += d_; nref += len(r)
ious, ds = np.array(ious), np.array(ds)
print(f"{mode}: {len(IMGS)} frames, plan executed at {t_exec / len(IMGS):.1f} s/frame; reference detections (>= 0.6): {nref}")
if nref: print(f"  matched IoU>0.5: {int((ious > 0.5).sum())}/{nref}; IoU mean {ious.mean():.3f} min {ious.min():.3f} p10 {np.percentile(ious, 10):.3f}; |score delta| mean {ds.mean():.3f} max {ds.max():.3f}")
