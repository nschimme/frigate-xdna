"""Pack a compiled XDNA1 model into a model.rai artifact (see plan_io).

usage: make_artifact.py MODEL.onnx XCLBIN STREAM_DIR OUT.rai
The instruction streams and the xclbin come from unified_gen.py; this step is pure
packing and runs without the AIE toolchain.
"""

import hashlib
import os
import sys
import tempfile

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference, utils

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan_io  # noqa: E402
import plan_model  # noqa: E402


def _const_map(g):
    consts = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    for n in g.node:
        if n.op_type == "Constant" and n.output:
            for a in n.attribute:
                if a.name == "value":
                    consts[n.output[0]] = numpy_helper.to_array(a.t)
    return consts


def detect_dfl_head(model, P, heads):
    """Verify standard YOLOv9 DFL detect head and return its descriptor, or None."""
    try:
        g = model.graph
        consts = _const_map(g)
        prod = {o: n for n in g.node for o in n.output}
        head_set = set(heads)
        n_out = prod.get(P.output_name)
        if n_out is None or n_out.op_type != "Concat" or len(n_out.input) != 2:
            return None
        box_mul = prod.get(n_out.input[0])
        cls_sig = prod.get(n_out.input[1])
        if (
            box_mul is None
            or cls_sig is None
            or box_mul.op_type != "Mul"
            or cls_sig.op_type != "Sigmoid"
        ):
            return None
        wh_cat = prod.get(box_mul.input[0])
        stride_c = consts.get(box_mul.input[1])
        if wh_cat is None or wh_cat.op_type != "Concat" or stride_c is None:
            return None
        cxcy = prod.get(wh_cat.input[0])
        wh = prod.get(wh_cat.input[1])
        if cxcy is None or wh is None or cxcy.op_type != "Div" or wh.op_type != "Sub":
            return None
        two_c = consts.get(cxcy.input[1])
        add_xy = prod.get(cxcy.input[0])
        if (
            two_c is None
            or float(np.asarray(two_c).reshape(-1)[0]) != 2.0
            or add_xy is None
            or add_xy.op_type != "Add"
        ):
            return None
        x1y1 = prod.get(add_xy.input[0])
        x2y2 = prod.get(add_xy.input[1])
        if (
            x1y1 is None
            or x2y2 is None
            or x1y1.op_type != "Sub"
            or x2y2.op_type != "Add"
            or wh.input[0] != add_xy.input[1]
            or wh.input[1] != add_xy.input[0]
        ):
            return None
        anc_sub = consts.get(x1y1.input[0])
        anc_add = consts.get(x2y2.input[0])
        if anc_sub is None or anc_add is None:
            return None
        sp1 = prod.get(x1y1.input[1])
        if sp1 is None or sp1 != prod.get(x2y2.input[1]) or sp1.op_type != "Split":
            return None
        dfl_r1 = prod.get(sp1.input[0])
        if dfl_r1 is None or dfl_r1.op_type != "Reshape":
            return None
        dfl_conv = prod.get(dfl_r1.input[0])
        if dfl_conv is None or dfl_conv.op_type != "Conv":
            return None
        dfl_w = consts.get(dfl_conv.input[1])
        reg_max = 16
        if dfl_w is None or not np.array_equal(
            dfl_w, np.arange(reg_max, dtype=np.float32).reshape(1, reg_max, 1, 1)
        ):
            return None
        dfl_sm = prod.get(dfl_conv.input[0])
        dfl_tr = (
            prod.get(dfl_sm.input[0])
            if dfl_sm and dfl_sm.op_type == "Softmax"
            else None
        )
        dfl_r0 = (
            prod.get(dfl_tr.input[0])
            if dfl_tr and dfl_tr.op_type == "Transpose"
            else None
        )
        sp0 = (
            prod.get(dfl_r0.input[0])
            if dfl_r0 and dfl_r0.op_type == "Reshape"
            else None
        )
        if (
            sp0 is None
            or sp0 != prod.get(cls_sig.input[0])
            or sp0.op_type != "Split"
        ):
            return None
        cat3 = prod.get(sp0.input[0])
        if cat3 is None or cat3.op_type != "Concat":
            return None
        scales = []
        cc = None
        img_sz = float(P.input_size)
        for rs_name in cat3.input:
            rs = prod.get(rs_name)
            if rs is None or rs.op_type != "Reshape":
                return None
            sc_cat = prod.get(rs.input[0])
            if sc_cat is None or sc_cat.op_type != "Concat" or len(sc_cat.input) != 2:
                return None
            box_h, cls_h = sc_cat.input[0], sc_cat.input[1]
            if box_h not in head_set or cls_h not in head_set:
                return None
            bs, cs = P.slots[box_h], P.slots[cls_h]
            if bs.C != 4 * reg_max or bs.level != cs.level or cs.C <= 0:
                return None
            if cc is None:
                cc = cs.C
            elif cs.C != cc:
                return None
            scales.append(
                {
                    "box": box_h,
                    "cls": cls_h,
                    "level": int(bs.level),
                    "stride": img_sz / bs.level,
                }
            )
        if not scales:
            return None
        # Verify anchor center and stride constants match grid + 0.5.
        anc_cols, str_cols = [], []
        for sc in scales:
            lvl = sc["level"]
            gy, gx = np.meshgrid(
                np.arange(lvl, dtype=np.float32) + 0.5,
                np.arange(lvl, dtype=np.float32) + 0.5,
                indexing="ij",
            )
            anc_cols.append(np.stack([gx.reshape(-1), gy.reshape(-1)], axis=0))
            str_cols.append(np.full(lvl * lvl, sc["stride"], dtype=np.float32))
        want_anc = np.concatenate(anc_cols, axis=1)[None, :, :]
        want_str = np.concatenate(str_cols, axis=0)[None, :]
        if not (
            np.allclose(anc_sub, want_anc, atol=1e-5)
            and np.allclose(anc_add, want_anc, atol=1e-5)
            and np.allclose(stride_c, want_str, atol=1e-5)
        ):
            return None
        return {
            "img_w": img_sz,
            "img_h": img_sz,
            "reg_max": reg_max,
            "class_count": int(cc),
            "scales": scales,
        }
    except Exception:  # noqa: BLE001 - fall back to head.onnx cleanly
        return None


def build_artifact(model_path, xclbin, stream_dir, out, m=plan_model.DEFAULT_TILE_M):
    with open(model_path, "rb") as f:
        model_bytes = f.read()
    model = shape_inference.infer_shapes(onnx.load_from_string(model_bytes))
    P = plan_model.build(model, m)
    errs = plan_model.check(P)
    if errs:
        raise ValueError(f"plan static check failed: {errs[:3]}")
    heads = list(P.head_tensors)
    with tempfile.TemporaryDirectory() as d:
        hp = os.path.join(d, "head.onnx")
        utils.extract_model(model_path, hp, heads, [P.output_name])
        with open(hp, "rb") as f:
            head = f.read()
    streams = {}
    for a, b in P.segments:
        with open(os.path.join(stream_dir, f"seg{a}_{b}.bin"), "rb") as f:
            streams[(a, b)] = f.read()
    dfl_head = detect_dfl_head(model, P, heads)
    manifest = {
        "source_sha256": hashlib.sha256(model_bytes).hexdigest(),
        "plan": plan_io.runtime_plan(P, heads),
        "layers": len(P.layers),
        "sizes": {"weights_elems": int(P.w_elems), "arena_elems": int(P.act_elems)},
    }
    if dfl_head is not None:
        manifest["dfl_head"] = dfl_head
    with open(xclbin, "rb") as f:
        xclbin_bytes = f.read()
    plan_io.pack(out, manifest, xclbin_bytes, streams, plan_model.weights_blob(P), head)
    return manifest


if __name__ == "__main__":
    mf = build_artifact(*sys.argv[1:5])
    sz_mb = os.path.getsize(sys.argv[4]) / 1e6
    n_seg = len(mf["plan"]["segments"])
    print(
        f"wrote {sys.argv[4]}: {sz_mb:.1f} MB, {mf['layers']} layers, {n_seg} segments"
    )
