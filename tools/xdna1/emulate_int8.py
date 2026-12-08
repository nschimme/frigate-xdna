"""CPU-only fake-quant emulation of an int8 NPU1-style pipeline for yolov9-s 320.

Not bit-exact: ORT QuantizeLinear rounds half-to-even, the AIE kernels round half-up. This is a
numerics go/no-go (do detections survive?), not the golden reference.

Quantization points: model input, every Conv output (pre-activation), every SiLU output, every
Add/Concat output. Weights are fake-quantized per tensor (pow2 scale) or per channel (float scale).
The 1-output-channel DFL conv and everything after the head convs stay float (CPU head).
"""
import glob
import math
import os
import sys

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, os.environ.get("DETECTOR_DIR", "."))   # the apple-silicon-detector `detector/` directory (model_util), research script only
from model_util import post_process_yolo  # noqa: E402

MODEL = os.environ.get("MODEL", "/model/yolov9-s-v22-best_320.onnx")
IMGS = sorted(glob.glob(os.path.join(os.environ.get("IMAGES", "/images"), "*.jpg")))
N_CAL = int(os.environ.get("N_CAL", "6"))
PCT = float(os.environ.get("PCT", "99.99"))


def load(p):
    im = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
    im = cv2.resize(im, (320, 320)).astype(np.float32) / 255.0
    return im.transpose(2, 0, 1)[None].copy()


def pow2_scale(maxabs):
    return float(2.0 ** math.ceil(math.log2(max(maxabs, 1e-8) / 127.0)))


def find_points(g):
    cons = {}
    for n in g.node:
        for i in n.input:
            cons.setdefault(i, []).append(n)
    silu = {}  # conv_out -> silu_out
    for n in g.node:
        if n.op_type == "Sigmoid":
            x = n.input[0]
            for m in cons.get(n.output[0], []):
                if m.op_type == "Mul" and set(m.input) == {x, n.output[0]}:
                    silu[x] = m.output[0]
    init = {i.name: i for i in g.initializer}
    pts, convs = [], []
    for n in g.node:
        if n.op_type == "Conv":
            w = init[n.input[1]]
            if w.dims[0] == 1 and w.dims[1] == 16:  # DFL expectation conv: stays float
                continue
            convs.append(n)
            pts.append(n.output[0])
            if n.output[0] in silu:
                pts.append(silu[n.output[0]])
        elif n.op_type in ("Add", "Concat") and "/model.29/" not in n.output[0]:
            pts.append(n.output[0])  # detect-head decode (model.29 Add/Concat) stays float on the CPU
    return pts, convs, silu


def bf16_round(a):
    u = a.astype(np.float32).view(np.uint32)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.view(np.float32)


def build(m, scales, convs, weight_mode, act_bf16=False):
    g = m.graph
    new_nodes, rename = [], {}
    init = {i.name: i for i in g.initializer}
    out_inits = [i for i in g.initializer]
    for c in convs:  # fake-quantize weights
        w = numpy_helper.to_array(init[c.input[1]]).astype(np.float32)
        if weight_mode == "bf16":
            wq = bf16_round(w)
        elif weight_mode == "pt_pow2":
            sw = pow2_scale(np.abs(w).max())
            wq = np.clip(np.round(w / sw), -128, 127) * sw
        else:  # per-channel float
            sw = np.maximum(np.abs(w).reshape(w.shape[0], -1).max(1), 1e-8) / 127.0
            sw = sw.reshape(-1, 1, 1, 1)
            wq = np.clip(np.round(w / sw), -128, 127) * sw
        for k, i in enumerate(out_inits):
            if i.name == c.input[1]:
                out_inits[k] = numpy_helper.from_array(wq.astype(np.float32), i.name)
    qp = set(scales)
    for t in list(scales):
        s = scales[t]
        out_inits.append(numpy_helper.from_array(np.array(s, np.float32), f"{t}_s"))
        out_inits.append(numpy_helper.from_array(np.array(0, np.int8), f"{t}_z"))
    for n in g.node:
        n2 = onnx.NodeProto()
        n2.CopyFrom(n)
        for k, i in enumerate(n2.input):
            if i in rename:
                n2.input[k] = rename[i]
        new_nodes.append(n2)
        for o in n.output:
            if o in qp and act_bf16:
                new_nodes.append(helper.make_node("Cast", [o], [f"{o}_b"], to=TensorProto.BFLOAT16))
                new_nodes.append(helper.make_node("Cast", [f"{o}_b"], [f"{o}_dq"], to=TensorProto.FLOAT))
                rename[o] = f"{o}_dq"
            elif o in qp:
                new_nodes.append(helper.make_node("QuantizeLinear", [o, f"{o}_s", f"{o}_z"], [f"{o}_q"]))
                new_nodes.append(helper.make_node("DequantizeLinear", [f"{o}_q", f"{o}_s", f"{o}_z"], [f"{o}_dq"]))
                rename[o] = f"{o}_dq"
    # model input quantization (pow2 2^-7)
    g2 = helper.make_graph(new_nodes, "q", list(g.input), list(g.output), out_inits)
    m2 = helper.make_model(g2, opset_imports=m.opset_import)
    m2.ir_version = m.ir_version
    return m2


def add_input_q(m2, in_name="images", s=2.0**-7, unsigned=False):
    g = m2.graph
    if unsigned:
        s = 1.0 / 255.0
    s_t = numpy_helper.from_array(np.array(s, np.float32), "in_s")
    z_t = numpy_helper.from_array(np.array(0, np.uint8 if unsigned else np.int8), "in_z")
    g.initializer.extend([s_t, z_t])
    for n in g.node:
        for k, i in enumerate(n.input):
            if i == in_name:
                n.input[k] = "in_dq"
    pre = [
        helper.make_node("QuantizeLinear", [in_name, "in_s", "in_z"], ["in_q"]),
        helper.make_node("DequantizeLinear", ["in_q", "in_s", "in_z"], ["in_dq"]),
    ]
    nodes = list(pre) + list(g.node)
    del g.node[:]
    g.node.extend(nodes)
    return m2


def dets(out, thr):
    d = post_process_yolo([out], 320, 320)
    return [(int(r[0]), float(r[1]), r[2:6].copy()) for r in d if r[1] >= thr]


def iou(a, b):
    y1, x1, y2, x2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, y2 - y1) * max(0, x2 - x1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


def match_stats(ref, test_low):
    """For each reference detection, best same-class IoU and score delta among test detections (>=0.3)."""
    ious, ds = [], []
    for c, sc, b in ref:
        best, bs = 0.0, None
        for c2, s2, b2 in test_low:
            if c2 == c:
                v = iou(b, b2)
                if v > best:
                    best, bs = v, s2
        ious.append(best)
        ds.append(abs(sc - bs) if bs is not None else 1.0)
    return ious, ds


def compare(ref, test):
    tp = 0
    used = set()
    for c, s, b in test:
        for k, (c2, s2, b2) in enumerate(ref):
            if k not in used and c == c2 and iou(b, b2) > 0.5:
                used.add(k)
                tp += 1
                break
    return tp, len(test) - tp, len(ref) - tp  # tp, fp(extra), fn(missed)


def main():
    m = onnx.load(MODEL)
    pts, convs, silu = find_points(m.graph)
    if os.environ.get("SKIP_HEAD"):  # leave non-SiLU conv outputs (the 6 head convs) float
        head = [c.output[0] for c in convs if c.output[0] not in silu]
        pts = [t for t in pts if t not in head]
        print(f"head conv outputs left float: {len(head)}")
    print(f"quantization points {len(pts)}, quantized convs {len(convs)}, silu fused {len(silu)}")
    # float model exposing the points for calibration
    mc = onnx.ModelProto()
    mc.CopyFrom(m)
    have = {o.name for o in mc.graph.output}
    for t in pts:
        if t not in have:
            mc.graph.output.append(helper.make_tensor_value_info(t, TensorProto.FLOAT, None))
    so = ort.SessionOptions()
    so.log_severity_level = 3
    cal = ort.InferenceSession(mc.SerializeToString(), so, providers=["CPUExecutionProvider"])
    names = [o.name for o in cal.get_outputs()]
    mx = {t: 0.0 for t in pts}
    for p in IMGS[:N_CAL]:
        outs = dict(zip(names, cal.run(None, {"images": load(p)})))
        for t in pts:
            mx[t] = max(mx[t], float(np.percentile(np.abs(outs[t]), PCT)))
    ref_sess = ort.InferenceSession(MODEL, so, providers=["CPUExecutionProvider"])
    ev = IMGS[N_CAL:]
    print(f"calibration images {N_CAL}, evaluation images {len(ev)} (held out), pct={PCT}")
    ref_out = {p: ref_sess.run(None, {"images": load(p)})[0] for p in IMGS}
    for thr in (0.6,):
        n_ref = sum(len(dets(ref_out[p], thr)) for p in ev)
        print(f"fp32 reference detections >= {thr} on eval set: {n_ref}")
    # (weights, activations, input) ; input: None=float, "i8_7bit"=signed 2^-7, "u8"=uint8 at 1/255
    configs = [("pc_float", None, None), ("pc_float", None, "i8_7bit"), ("pc_float", None, "u8"),
               ("pc_float", "float", None), ("pc_float", "float", "u8"), ("pc_float", "float", "i8_7bit"),
               ("pc_float", "pow2", "u8"),
               ("bf16", "bf16", None), ("bf16", "bf16", "i8_7bit"), ("bf16", "bf16", "u8")]
    for wmode, amode, inmode in configs:
        scales = {}
        if amode == "bf16":
            scales = {t: 1.0 for t in pts}
        if amode in ("pow2", "float"):
            for t in pts:
                scales[t] = pow2_scale(mx[t]) if amode == "pow2" else float(max(mx[t], 1e-8) / 127.0)
        mm = build(m, scales, convs if wmode else [], wmode or "pc_float", act_bf16=(amode == "bf16"))
        if inmode == "i8_7bit":
            mm = add_input_q(mm)
        elif inmode == "u8":
            mm = add_input_q(mm, unsigned=True)
        sess = ort.InferenceSession(mm.SerializeToString(), so, providers=["CPUExecutionProvider"])
        ious, ds = [], []
        for p in ev:
            q = sess.run(None, {"images": load(p)})[0]
            i_, d_ = match_stats(dets(ref_out[p], 0.6), dets(q, 0.3))
            ious += i_
            ds += d_
        ious, ds = np.array(ious), np.array(ds)
        print(f"w={str(wmode):8s} a={str(amode):5s} in={str(inmode):8s}: refs={len(ious)} IoU>0.5: {int((ious>0.5).sum()):2d}  "
              f"mean IoU {ious.mean():.3f}  min IoU {ious.min():.3f}  mean|dscore| {ds.mean():.3f}  max|dscore| {ds.max():.3f}")


if __name__ == "__main__":
    main()
