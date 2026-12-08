"""Run the whole-model plan on the CPU (plan_exec) and compare every layer with ORT fp32.  usage: check_plan_exec.py [fp32|bf16] [image] ; env MODEL"""
import os, sys, time
import numpy as np, onnx, onnxruntime as ort, cv2
from onnx import helper, TensorProto, shape_inference
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan, plan_model, plan_exec

mode = sys.argv[1] if len(sys.argv) > 1 else "fp32"
IMAGE = sys.argv[2] if len(sys.argv) > 2 else "/images/000000000139.jpg"
MODEL = os.environ.get("MODEL", "/model/yolov9-s-v22-best_320.onnx")
model = shape_inference.infer_shapes(onnx.load(MODEL))
t0 = time.time(); P = plan_model.build(model, 128)
errs = plan_model.check(P); print(f"plan built in {time.time() - t0:.1f}s: {len(P.layers)} layer entries, {len(P.segments)} segments, static check errors: {len(errs)}")
ex = plan_exec.Exec(P, model, fp32=(mode == "fp32"))
names = [l.out_tensor for l in P.layers if l.entry == 0] + [P.layer0["out"]]
ext = onnx.ModelProto(); ext.CopyFrom(model)
for t in names: ext.graph.output.append(helper.make_tensor_value_info(t, TensorProto.FLOAT, None))
so = ort.SessionOptions(); so.log_severity_level = 3
sess = ort.InferenceSession(ext.SerializeToString(), so, providers=["CPUExecutionProvider"])
im = cv2.cvtColor(cv2.imread(IMAGE), cv2.COLOR_BGR2RGB); x = (cv2.resize(im, (320, 320)).astype(np.float32) / 255.0).transpose(2, 0, 1)[None].copy()
ref = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, {"images": x})))
t0 = time.time(); ex.run(x[0].transpose(1, 2, 0)); print(f"plan executed in {time.time() - t0:.1f}s ({mode})")
res = []
for l in P.layers:
    if l.entry != 0 or l.out_tensor in [r[0] for r in res]: continue
    got = ex.get(l.out_tensor); want = ref[l.out_tensor][0].transpose(1, 2, 0)
    res.append((l.out_tensor, float(np.abs(got - want).max() / (np.abs(want).max() + 1e-9)), l.spec.kind, l.node))
worst = sorted(res, key=lambda r: -r[1])[:8]
print(f"{len(res)} tensors compared against ORT fp32 ({mode}); median rel err {np.median([r[1] for r in res]):.2e}, worst:")
for t, e, k, n in worst: print(f"   {e:.2e}  [{k}] {t}")
