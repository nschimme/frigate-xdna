import sys; sys.argv=[""]
import numpy as np, onnx, onnxruntime as ort
from onnx import helper, TensorProto
import emulate_int8 as E
m = onnx.load(E.MODEL); pts, convs, silu = E.find_points(m.graph)
mc = onnx.ModelProto(); mc.CopyFrom(m)
for t in pts: mc.graph.output.append(helper.make_tensor_value_info(t, TensorProto.FLOAT, None))
so = ort.SessionOptions(); so.log_severity_level = 3
cal = ort.InferenceSession(mc.SerializeToString(), so, providers=["CPUExecutionProvider"])
names = [o.name for o in cal.get_outputs()]
mx = {t: 0.0 for t in pts}
for p in E.IMGS[:6]:
    o = dict(zip(names, cal.run(None, {"images": E.load(p)})))
    for t in pts: mx[t] = max(mx[t], float(np.percentile(np.abs(o[t]), 99.99)))
sr = ort.InferenceSession(E.MODEL, so, providers=["CPUExecutionProvider"])
# pick eval image with most reference detections
best = max(E.IMGS[6:], key=lambda p: len(E.dets(sr.run(None, {"images": E.load(p)})[0], 0.6)))
x = E.load(best); r = sr.run(None, {"images": x})[0]
conf = r[0,4:].max(0) > 0.3
print("image", best, "confident anchors", int(conf.sum()), "ref dets", len(E.dets(r, 0.6)))
order = {n.output[0]: i for i, n in enumerate(m.graph.node)}
res = []
for t in pts:
    sc = {t: float(max(mx[t], 1e-8)/127.0)}
    mq = E.build(m, sc, [], "pc_float")
    sess = ort.InferenceSession(mq.SerializeToString(), so, providers=["CPUExecutionProvider"])
    q = sess.run(None, {"images": x})[0]
    be = float(np.abs(q[0,:4,conf]-r[0,:4,conf]).mean())
    res.append((be, t, mx[t]))
res.sort(reverse=True)
print("worst single-point box error (px, confident anchors) | tensor | calibrated maxabs")
for be, t, m_ in res[:15]: print(f"{be:8.3f}  {t}  {m_:.2f}")
print("median over all points", np.median([b for b,_,_ in res]), " sum", sum(b for b,_,_ in res))
