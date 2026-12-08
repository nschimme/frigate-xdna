"""Whole-model planner: ONNX graph -> layer specs, regions, slots, packed weights,
host passes and NPU segments, plus the static checks.

Everything is on the shared-border layout ('shr'). A tensor is stored in a *slot*: a
channel range [c0, c0 + width) of a region with pixel pitch P; width is its logical
channels rounded up to 32 (pad channels are exact zeros). Concat and Add children are
slots of their parent's region (concat: [a | b | ...], Add: [x | y] with duplicated
weight rows for the consumers, since conv(x + y) = conv(x) + conv(y)); Slice/Split
outputs are channel views of their source. `li` maps every stored channel to its
logical channel (-1 = pad).
"""

import os
import sys
from dataclasses import dataclass, field

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan  # noqa: E402

LAY = "shr"


def up32(c):
    return -(-c // 32) * 32


def up128(c):
    return -(-c // 128) * 128


@dataclass
class Slot:
    name: str
    level: int
    C: int
    li: list  # stored -> logical channel (-1 pad)
    region: str = ""
    c0: int = 0


@dataclass
class Layer:
    node: str
    spec: "plan.LayerSpec"
    w: np.ndarray  # stored weights (Cout_entry, Cin_store, kh, kw)
    b: np.ndarray
    out_tensor: str
    entry: int = 0  # R-split entry index
    out_off: int = 0  # first logical output channel of this entry


@dataclass
class HostPass:
    kind: str  # 'input', 'planes', 'planes_avg', 'resize', 'maxpool'
    src: str
    dst: str
    info: dict = field(default_factory=dict)


class ModelPlan:
    pass


def _graph(model):
    from onnx import numpy_helper

    g = model.graph
    init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    shapes = {}
    for v in list(g.value_info) + list(g.input) + list(g.output):
        shapes[v.name] = [d.dim_value for d in v.type.tensor_type.shape.dim]
    sig = {n.input[0]: n for n in g.node if n.op_type == "Sigmoid"}
    silu = {}
    for n in g.node:
        if n.op_type == "Mul":
            for a in n.input:
                if a in sig and sig[a].output[0] in n.input:
                    silu[a] = n.output[0]
    skip = set()
    for n in g.node:
        if n.op_type == "Sigmoid" and n.input[0] in silu:
            skip.add(n.name)
        if n.op_type == "Mul" and any(a in silu for a in n.input):
            skip.add(n.name)
    return g, init, shapes, silu, skip


def _dense(w, groups):
    if groups == 1:
        return w
    cout, cg, kh, kw = w.shape
    out = np.zeros((cout, cg * groups, kh, kw), w.dtype)
    og = cout // groups
    for gi in range(groups):
        out[gi * og : (gi + 1) * og, gi * cg : (gi + 1) * cg] = w[
            gi * og : (gi + 1) * og
        ]
    return out


def stored_weights(w_dense, li):
    """(Cout, Cin_log, kh, kw) -> (Cout, len(li), kh, kw).

    Each stored channel takes the weights of its logical channel (duplicated for Add
    sums); pad channels get zeros.
    """
    out = np.zeros((w_dense.shape[0], len(li)) + w_dense.shape[2:], w_dense.dtype)
    for i, ch in enumerate(li):
        if ch >= 0:
            out[:, i] = w_dense[:, ch]
    return out


class PlanError(ValueError):
    """Graph uses something the XDNA1 planner does not support."""


NPU_OPS = {
    "Conv",
    "Add",
    "Concat",
    "Slice",
    "Split",
    "AveragePool",
    "MaxPool",
    "Resize",
}


def _attr(n, name, default=None):
    for a in n.attribute:
        if a.name == name:
            from onnx import helper

            return helper.get_attribute_value(a)
    return default


def validate(model, nodes, init):
    """Strict check of everything the planner assumes.

    `nodes` are the nodes it will plan (SiLU pairs folded, detect head excluded);
    raises PlanError naming the first problem.
    """
    g = model.graph
    ins = [i for i in g.input if i.name not in init]
    if (
        len(ins) != 1
        or [d.dim_value for d in ins[0].type.tensor_type.shape.dim] != [1, 3, 320, 320]
        or ins[0].type.tensor_type.elem_type != 1
    ):
        raise PlanError("input must be a single float32 tensor of shape [1,3,320,320]")
    if ins[0].name != "images":
        raise PlanError(f"input must be named 'images' (found {ins[0].name!r})")
    produced = {o for n in g.node for o in n.output}
    for n in nodes:
        t, name = n.op_type, n.name or n.output[0]
        if t == "Conv" and n.input[1] in init and init[n.input[1]].shape[:2] == (1, 16):
            continue  # DFL expectation conv: part of CPU head (build() skips it too)
        if t not in NPU_OPS:
            raise PlanError(
                f"operator {t} (node {name}) is not supported on the NPU path; "
                f"only {sorted(NPU_OPS)} (plus SiLU = Sigmoid*x) can be planned "
                "before the detect head"
            )
        if any(
            i and i not in produced and i not in init and i != "images" for i in n.input
        ):
            raise PlanError(
                f"node {name} has an input that is neither an initializer "
                "nor produced by the graph"
            )
        if t == "Conv":
            if len(n.input) != 3 or n.input[1] not in init or n.input[2] not in init:
                raise PlanError(
                    f"Conv {name}: needs constant weights and a constant bias"
                )
            w = init[n.input[1]]
            kh, kw = w.shape[2], w.shape[3]
            strides = list(_attr(n, "strides", [1, 1]))
            pads = list(_attr(n, "pads", [0, 0, 0, 0]))
            if _attr(n, "auto_pad", b"NOTSET") not in (b"NOTSET", "NOTSET"):
                raise PlanError(f"Conv {name}: auto_pad is not supported")
            if list(_attr(n, "dilations", [1, 1])) != [1, 1]:
                raise PlanError(f"Conv {name}: dilation is not supported")
            if kh != kw or kh not in (1, 3):
                raise PlanError(
                    f"Conv {name}: kernel {kh}x{kw} is not supported (1x1 or 3x3)"
                )
            if pads != ([0] * 4 if kh == 1 else [1] * 4):
                raise PlanError(
                    f"Conv {name}: padding {pads} is not supported "
                    "(0 for 1x1, 1 for 3x3)"
                )
            if strides not in ([1, 1], [2, 2]) or (strides == [2, 2] and kh != 3):
                raise PlanError(
                    f"Conv {name}: strides {strides} are not supported "
                    "(1, or 2 with a 3x3 kernel)"
                )
            groups = _attr(n, "group", 1)
            if w.shape[0] % groups or w.shape[1] * groups > 4096:
                raise PlanError(
                    f"Conv {name}: group {groups} does not fit the weights"
                )
        elif t == "AveragePool":
            if (
                list(_attr(n, "kernel_shape", [])) != [2, 2]
                or list(_attr(n, "strides", [1, 1])) != [1, 1]
                or any(_attr(n, "pads", [0, 0, 0, 0]))
                or _attr(n, "ceil_mode", 0)
            ):
                raise PlanError(
                    f"AveragePool {name}: only 2x2, stride 1, no padding "
                    "(followed by a stride-2 3x3 Conv) is supported"
                )
        elif t == "MaxPool":
            if (
                list(_attr(n, "kernel_shape", [])) != [5, 5]
                or list(_attr(n, "strides", [1, 1])) != [1, 1]
                or list(_attr(n, "pads", [0, 0, 0, 0])) != [2, 2, 2, 2]
                or _attr(n, "ceil_mode", 0)
            ):
                raise PlanError(
                    f"MaxPool {name}: only 5x5, stride 1, padding 2 is supported"
                )
        elif t == "Resize":
            scales = init.get(n.input[2]) if len(n.input) > 2 else None
            if (
                _attr(n, "mode", b"nearest") not in (b"nearest", "nearest")
                or scales is None
                or [float(v) for v in scales] != [1.0, 1.0, 2.0, 2.0]
            ):
                raise PlanError(
                    f"Resize {name}: only nearest-neighbour x2 with constant scales "
                    "is supported"
                )
        elif t == "Concat" and _attr(n, "axis", 1) != 1:
            raise PlanError(f"Concat {name}: only the channel axis is supported")
        elif t in ("Slice", "Split") and (
            _attr(n, "axis", 1) != 1
            if t == "Split"
            else not (
                len(n.input) >= 4
                and n.input[3] in init
                and [int(v) for v in init[n.input[3]]] == [1]
            )
        ):
            raise PlanError(f"{t} {name}: only the channel axis is supported")


def build(model, m=128):
    g, init, shapes, silu, skip = _graph(model)
    P = ModelPlan()
    nodes = [
        n
        for n in g.node
        if n.name not in skip
        and "/model.29/" not in n.name
        or (n.op_type == "Conv" and "/model.29/" in n.name)
    ]
    validate(model, nodes, init)
    # ---- 1. stored channel maps (li) in graph order ----------------------------------
    slots = {}  # tensor -> Slot

    def level_of(t):
        s = shapes.get(t)
        return s[2] if s else 0

    def mk(name, C, level):
        slots[name] = Slot(name, level, C, list(range(C)) + [-1] * (up32(C) - C))

    npu_convs, host_nodes = [], []
    mk("images", 3, 320)
    for n in nodes:
        t = n.op_type
        if t == "Conv":
            w = init[n.input[1]]
            if w.shape[0] == 1 and w.shape[1] == 16:
                continue  # DFL expectation conv: CPU head
            out = silu.get(n.output[0], n.output[0])
            mk(out, w.shape[0], level_of(n.output[0]))
            npu_convs.append(n)
        elif t == "Add":
            a, b2 = slots[n.input[0]], slots[n.input[1]]
            slots[n.output[0]] = Slot(n.output[0], a.level, a.C, a.li + b2.li)
        elif t == "Concat":
            li, off = [], 0
            for i in n.input:
                c = slots[i]
                li += [(x + off if x >= 0 else -1) for x in c.li]
                off += c.C
            slots[n.output[0]] = Slot(
                n.output[0], slots[n.input[0]].level, off, li
            )
        elif t in ("Slice", "Split"):
            src = slots[n.input[0]]
            if t == "Slice":
                parts = [
                    (n.output[0], int(init[n.input[1]][0]), int(init[n.input[2]][0]))
                ]
            else:
                sizes = [int(v) for v in init[n.input[1]]]
                acc = 0
                parts = []
                for o, sz in zip(n.output, sizes):
                    parts.append((o, acc, acc + sz))
                    acc += sz
            for o, s_, e_ in parts:
                idx = [i for i, ch in enumerate(src.li) if s_ <= ch < e_]
                assert (
                    idx
                    and idx[-1] - idx[0] + 1 == len(idx)
                    and idx[0] % 32 == 0
                ), f"slice {o} of {src.name} is not a 32-aligned contiguous view"
                slots[o] = Slot(o, src.level, e_ - s_, [src.li[i] - s_ for i in idx])
                slots[o].region = "view:" + n.input[0]
                slots[o].c0 = idx[0]
        elif t in ("AveragePool", "MaxPool", "Resize"):
            src = slots[n.input[0]]
            lvl = level_of(n.output[0]) if t != "AveragePool" else src.level
            mk(n.output[0], src.C, lvl)
            host_nodes.append(n)
    P.slots = slots
    # ---- 2. slot assignment: concat / Add children live inside parent's region -------
    parents = [n for n in nodes if n.op_type in ("Concat", "Add")]
    assign = {}  # tensor -> (root region tensor, c0)
    copies = []
    for n in reversed(parents):
        out = n.output[0]
        root, base = assign.get(out, (out, 0))
        assign.setdefault(out, (root, base))
        c = 0
        for i in n.input:
            s = slots[i]
            target, c_t = i, c
            if s.region.startswith("view:"):
                src_name = s.region[5:]
                target, c_t = src_name, c - s.c0
            if target in assign and assign[target] != (root, base + c_t):
                copies.append((i, "already slotted elsewhere"))
            else:
                assign[target] = (root, base + c_t)
            c += len(s.li)
    P.copies = copies
    # ---- 3. regions ------------------------------------------------------------------
    regions = {}

    def region_for(t):
        slots[t]
        if t in assign:
            return assign[t]
        return (t, 0)

    for t, s in slots.items():
        if s.region.startswith("view:"):
            continue
        root, c0 = region_for(t)
        s.region, s.c0 = root, c0
    for t, s in slots.items():
        if s.region.startswith("view:"):
            src = slots[s.region[5:]]
            s.region, s.c0 = src.region, src.c0 + s.c0
    for t, s in slots.items():
        if t == "images":
            continue
        r = regions.setdefault(s.region, dict(level=s.level, pitch=0, members=[]))
        root_width = up32(len(slots[s.region].li)) if s.region in slots else 0
        r["pitch"] = max(r["pitch"], s.c0 + len(s.li), root_width)
        if not slots[t].region.startswith("view:"):
            r["members"].append(t)
    for rid, r in regions.items():
        r["level"] = slots[rid].level if rid in slots else r["level"]
    P.assign = assign
    P.regions = regions
    # ---- 4. arena: region bases, parity-plane regions, sink --------------------------
    base = 0
    for rid, r in regions.items():
        if (
            rid in slots
            and slots[rid].region == rid
            and any(
                h.output[0] == rid and h.op_type == "AveragePool" for h in host_nodes
            )
        ):
            r["skip"] = True  # AveragePool folded into host parity-plane split
            continue
        r["pix"] = plan.pix_count(r["level"], LAY, m)
        r["base"] = base
        base += r["pix"] * r["pitch"]
    # ---- 5. layers, planes, host passes, steps ---------------------------------------
    layers, steps, planes, w_off = [], [], {}, 0
    prod = {o: n for n in nodes for o in n.output}
    first_conv = True
    for n in nodes:
        t = n.op_type
        if t == "Conv" and n in npu_convs:
            attrs = {a.name: a for a in n.attribute}
            groups = attrs["group"].i if "group" in attrs else 1
            stride = list(attrs["strides"].ints) if "strides" in attrs else [1, 1]
            w, b = init[n.input[1]], init[n.input[2]]
            kh = w.shape[2]
            out = silu.get(n.output[0], n.output[0])
            mode = 1 if n.output[0] in silu else 0
            from_image = first_conv and n.input[0] == "images"
            if from_image:
                P.layer0 = dict(node=n.name, w=w, b=b, out=out)
            first_conv = False
            kind = "p" if kh == 1 else ("s" if stride == [2, 2] else "t")
            osl = slots[out]
            orr = regions[osl.region]
            wd = _dense(w, groups)
            if kind == "s" and from_image:
                li = [0, 1, 2] + [-1] * 29
                Hin = 320
                pl = plan.plane_pix(Hin, m)
                planes[n.name] = dict(
                    E=base, O=base + pl * 32, pitch=32, pix=pl,
                    src="images", avg=False, level=Hin,
                )
                base += 2 * pl * 32
                steps.append(
                    ("host", HostPass("planes_img", "images", n.name, planes[n.name]))
                )
                in_base = planes[n.name]["E"]
                in_P = 32
                in_c0 = 0
                ib2 = planes[n.name]["O"]
                lvl = Hin
            elif kind == "s":
                t_in = n.input[0]
                avg = (
                    prod.get(t_in) is not None
                    and prod[t_in].op_type == "AveragePool"
                )
                src_t = prod[t_in].input[0] if avg else t_in
                isl = slots[src_t]
                li = isl.li
                Hin = isl.level
                pl = plan.plane_pix(Hin, m)
                planes[n.name] = dict(
                    E=base, O=base + pl * len(li), pitch=len(li), pix=pl,
                    src=src_t, avg=avg, level=Hin,
                )
                base += 2 * pl * len(li)
                hp_kind = "planes_avg" if avg else "planes"
                steps.append(
                    ("host", HostPass(hp_kind, src_t, n.name, planes[n.name]))
                )
                in_base = planes[n.name]["E"]
                in_P = len(li)
                in_c0 = 0
                ib2 = planes[n.name]["O"]
                lvl = Hin
            else:
                isl = slots[n.input[0]]
                li = isl.li
                ir = regions[isl.region]
                in_base, in_P, in_c0, ib2, lvl = (
                    ir["base"], ir["pitch"], isl.c0, 0, isl.level
                )
            sw = stored_weights(wd, li)
            Cout = w.shape[0]
            ents = (
                [(0, Cout)]
                if kind == "p"
                else [(o, min(Cout, o + 128)) for o in range(0, Cout, 128)]
            )
            for e, (o0, o1) in enumerate(ents):
                N = up128(o1 - o0) if kind == "p" else 128
                spec = plan.LayerSpec(
                    kind, lvl, len(li), N, mode, 1,
                    in_base, in_P, in_c0,
                    orr["base"], orr["pitch"], osl.c0 + o0,
                    w_off, o1 - o0, LAY, ib2,
                )
                w_off += (spec.K + 32) * spec.N
                layers.append(Layer(n.name, spec, sw[o0:o1], b[o0:o1], out, e, o0))
                steps.append(("layer", len(layers) - 1))
        elif t in ("MaxPool", "Resize"):
            hp_kind = "maxpool" if t == "MaxPool" else "resize"
            steps.append(("host", HostPass(hp_kind, n.input[0], n.output[0], {})))
    P.layers, P.steps, P.planes = layers, steps, planes
    P.sink = base
    P.sink_size = 4 * m * 32 * 2
    P.act_elems = base + P.sink_size
    P.w_elems = w_off
    P.a_elems = 4096
    P.m = m
    segs, cur = [], []
    for st in steps:
        if st[0] == "layer":
            cur.append(st[1])
        elif cur and st[0] in ("host", "special"):
            segs.append((cur[0], cur[-1] + 1))
            cur = []
    if cur:
        segs.append((cur[0], cur[-1] + 1))
    P.segments = segs
    return P


def table(P):
    return plan.table_str([layer.spec for layer in P.layers])


def check(P):
    """Static, hardware-free checks of the whole plan. Returns error strings."""
    errs = []
    m = P.m
    for i, layer in enumerate(P.layers):
        for e in plan.check_layer(layer.spec, m, P.a_elems, P.act_elems, P.sink):
            errs.append(f"layer {i} ({layer.node}): {e}")
        if layer.spec.out_c0 + up32(layer.spec.Nreal) > layer.spec.out_P:
            errs.append(f"layer {i}: drained span exceeds pitch")
    by_region = {}
    for t, s in P.slots.items():
        if t == "images":
            continue
        by_region.setdefault(s.region, []).append((s.c0, s.c0 + len(s.li), t))
    for rid, lst in by_region.items():
        if rid not in P.regions or P.regions[rid].get("skip"):
            continue
        pitch = P.regions[rid]["pitch"]
        lst = sorted(lst)
        for (a0, a1, ta), (b0, b1, tb) in zip(lst, lst[1:]):
            if b0 < a1 and not _is_view(P, ta, tb):
                errs.append(
                    f"region {rid}: slots {ta} [{a0},{a1}) and {tb} [{b0},{b1}) overlap"
                )
        if lst[-1][1] > pitch:
            errs.append(f"region {rid}: slot exceeds pitch {pitch}")
    return errs


def _is_view(P, ta, tb):
    """True if one slot is an identical or nested range inside the other."""
    sa, sb = P.slots[ta], P.slots[tb]
    return sa.region == sb.region and (
        (sa.c0 <= sb.c0 and sb.c0 + len(sb.li) <= sa.c0 + len(sa.li))
        or (sb.c0 <= sa.c0 and sa.c0 + len(sa.li) <= sb.c0 + len(sb.li))
    )


def generator_args(P):
    return dict(
        layers=table(P),
        a_elems=P.a_elems,
        w_elems=P.w_elems,
        act_elems=P.act_elems,
        sink=P.sink,
    )


def weights_blob(P):
    return np.concatenate(
        [
            plan.pack_weights(
                layer.spec.kind, layer.w, layer.b, layer.spec.Cin, layer.spec.N
            )
            for layer in P.layers
        ]
    )


if __name__ == "__main__":
    import onnx
    from onnx import shape_inference

    P = build(shape_inference.infer_shapes(onnx.load(sys.argv[1])), 128)
    errs = check(P)
    assert not errs, errs[:5]
    a = generator_args(P)
    print(a["layers"], a["a_elems"], a["w_elems"], a["act_elems"], a["sink"])
