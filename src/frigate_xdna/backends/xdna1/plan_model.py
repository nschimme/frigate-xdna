"""Whole-model planner: ONNX graph -> layer specs, regions, slots, packed weights,
host passes and NPU segments, plus the static checks.

Everything is on the shared-border layout ('shr'). A tensor is stored in a *slot*: a
channel range [c0, c0 + width) of a region with pixel pitch P; width is its logical
channels rounded up to 32 (pad channels are exact zeros). Concat, Add and Sum children
are slots of their parent's region (concat: [a | b | ...], Add/Sum: [x | y | ...] with
duplicated weight rows for the consumers, since conv(x + y) = conv(x) + conv(y));
Slice/Split outputs are channel views of their source. `li` maps every stored channel
to its logical channel (-1 = pad).
"""

import sys
from dataclasses import dataclass, field

import numpy as np

from . import plan

LAY = "shr"
DEFAULT_TILE_M = 64


def up32(c):
    return -(-c // 32) * 32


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
    kind: str  # planes_img, planes, planes_avg, avgpool, maxpool, resize, copy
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
    skip = _fold_constants(g, init, shapes)
    sig = {n.input[0]: n for n in g.node if n.op_type == "Sigmoid"}
    silu = {}
    for n in g.node:
        if n.op_type == "Mul":
            for a in n.input:
                if a in sig and sig[a].output[0] in n.input:
                    silu[a] = n.output[0]
    for idx, n in enumerate(g.node):
        if n.op_type == "Sigmoid" and n.input[0] in silu:
            skip.add(idx)
        if n.op_type == "Mul" and any(a in silu for a in n.input):
            skip.add(idx)
    return g, init, shapes, silu, skip


def _fold_constants(g, init, shapes):
    """Fold Constant nodes and all-constant shape arithmetic into `init`.

    Exports that were not run through onnx-simplifier (opset <= 12 `Constant`
    nodes, `Shape -> Gather -> Add` chains) carry values that are constants for
    a static input. Only nodes whose inputs are all constant are folded, so a
    data-path node is never touched; anything not understood is left in place
    and the planner refuses it as before. Returns the folded node indexes.
    """
    from onnx import helper, numpy_helper

    def attr(n, name, default=None):
        for a in n.attribute:
            if a.name == name:
                return helper.get_attribute_value(a)
        return default

    def ints(n, k, name):
        if len(n.input) > k and n.input[k]:
            return [int(v) for v in init[n.input[k]].reshape(-1)]
        v = attr(n, name)
        return None if v is None else [int(x) for x in v]

    def one(n):
        t, x = n.op_type, [init.get(i) for i in n.input]
        if t == "Constant":
            val = [a for a in n.attribute if a.name == "value"]
            return numpy_helper.to_array(val[0].t) if len(val) == 1 else None
        if t == "Shape":
            d = shapes.get(n.input[0])
            return np.array(d, np.int64) if d and all(d) else None
        if any(v is None for v in x):
            return None
        if t == "Gather":
            return np.take(x[0], x[1], axis=attr(n, "axis", 0))
        if t in ("Add", "Sub", "Mul"):
            return {"Add": np.add, "Sub": np.subtract, "Mul": np.multiply}[t](
                x[0], x[1]
            )
        if t == "Div":
            return x[0] // x[1] if x[0].dtype.kind in "iu" else x[0] / x[1]
        if t == "Concat":
            return np.concatenate(x, axis=attr(n, "axis", 0))
        if t == "Squeeze":
            ax = ints(n, 1, "axes")
            return np.squeeze(x[0], axis=None if ax is None else tuple(ax))
        if t == "Unsqueeze":
            return np.expand_dims(x[0], tuple(ints(n, 1, "axes")))
        if t == "Reshape":
            return x[0].reshape([int(v) for v in x[1]])
        if t == "Cast":
            return x[0].astype(helper.tensor_dtype_to_np_dtype(attr(n, "to")))
        return None

    skip = set()
    for idx, n in enumerate(g.node):
        if len(n.output) != 1 or n.output[0] in init:
            continue
        try:
            v = one(n)
        except (ValueError, TypeError, IndexError, KeyError):
            v = None
        if v is not None:
            init[n.output[0]] = np.asarray(v)
            skip.add(idx)
    return skip


def normalize(model):
    """Return `model` with shape inference done and constant arithmetic folded.

    Folding runs to a fixpoint: a folded `Shape -> Gather -> Add` chain can be
    the `ends` of a Slice whose output shape inference could not otherwise
    resolve. A `Unsqueeze* -> Concat(0) -> ReduceSum(0)` group is rewritten to
    the equivalent `Sum` node. Input is not modified.
    """
    import onnx
    from onnx import helper, numpy_helper, shape_inference

    m = onnx.ModelProto()
    m.CopyFrom(model)
    m = shape_inference.infer_shapes(m)
    for _ in range(8):
        g = m.graph
        init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
        have = set(init)
        shapes = {}
        for v in list(g.value_info) + list(g.input) + list(g.output):
            shapes[v.name] = [d.dim_value for d in v.type.tensor_type.shape.dim]
        skip = _fold_constants(g, init, shapes)
        new = [g.node[i] for i in sorted(skip)]
        if not new:
            break
        keep = [n for i, n in enumerate(g.node) if i not in skip]
        for n in new:
            if n.output[0] not in have:
                g.initializer.append(
                    numpy_helper.from_array(init[n.output[0]], n.output[0])
                )
        del g.node[:]
        g.node.extend(keep)
        m = shape_inference.infer_shapes(m)
    _drop_identity_resizes(m.graph)
    _rewrite_sums(m.graph, helper)
    return shape_inference.infer_shapes(m)


def _drop_identity_resizes(g):
    """Rewire consumers of a nearest `Resize` whose output size equals its input."""
    from onnx import numpy_helper

    init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    shp = {
        v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
        for v in list(g.value_info) + list(g.input)
    }
    outs = {o.name for o in g.output}
    prod = {o: n for n in g.node for o in n.output}
    alias = {}
    for n in g.node:
        if n.op_type != "Resize" or n.output[0] in outs:
            continue
        src_node = prod.get(n.input[0])
        if src_node is not None and src_node.op_type in ("Slice", "Split"):
            continue  # a Split window is not a stored tensor: keep the Resize
        if any(a.name == "mode" and a.s != b"nearest" for a in n.attribute):
            continue
        sizes = init.get(n.input[3]) if len(n.input) > 3 and n.input[3] else None
        scales = init.get(n.input[2]) if len(n.input) > 2 and n.input[2] else None
        src = shp.get(n.input[0])
        same = (
            sizes is not None and src and [int(v) for v in sizes] == src and all(src)
        ) or (
            scales is not None
            and scales.size == 4
            and all(float(v) == 1.0 for v in scales)
        )
        if same:
            alias[n.output[0]] = n.input[0]
    if not alias:
        return
    keep = [n for n in g.node if not (n.op_type == "Resize" and n.output[0] in alias)]
    for n in keep:
        for k, i in enumerate(n.input):
            while i in alias:
                i = alias[i]
            n.input[k] = i
    del g.node[:]
    g.node.extend(keep)


def _rewrite_sums(g, helper):
    """`Unsqueeze* -> Concat(0) -> ReduceSum(0, keepdims 0)` becomes `Sum`."""
    from onnx import numpy_helper

    init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    prod = {o: n for n in g.node for o in n.output}
    uses = {}
    for n in g.node:
        for i in n.input:
            uses[i] = uses.get(i, 0) + 1

    def axes(n, k):
        if len(n.input) > k and n.input[k] in init:
            return [int(v) for v in init[n.input[k]].reshape(-1)]
        for a in n.attribute:
            if a.name == "axes":
                return [int(v) for v in a.ints]
        return None

    drop, repl = set(), {}
    for n in g.node:
        if n.op_type != "ReduceSum" or axes(n, 1) != [0]:
            continue
        kd = [a.i for a in n.attribute if a.name == "keepdims"]
        c = prod.get(n.input[0])
        if kd != [0] or c is None or c.op_type != "Concat" or uses[c.output[0]] != 1:
            continue
        if [a.i for a in c.attribute if a.name == "axis"] != [0]:
            continue
        us = [prod.get(i) for i in c.input]
        if any(
            u is None
            or u.op_type != "Unsqueeze"
            or axes(u, 1) != [0]
            or uses[u.output[0]] != 1
            for u in us
        ):
            continue
        repl[n.output[0]] = helper.make_node(
            "Sum", [u.input[0] for u in us], [n.output[0]], name=n.name + "_sum"
        )
        drop.update(id(x) for x in us + [c, n])
    if repl:
        out = []
        for x in g.node:
            if id(x) in drop:
                r = repl.get(x.output[0]) if x.op_type == "ReduceSum" else None
                if r is not None:
                    out.append(r)
            else:
                out.append(x)
        del g.node[:]
        g.node.extend(out)


def _is_dfl_conv(n, init):
    return (
        n.op_type == "Conv"
        and len(n.input) >= 2
        and n.input[1] in init
        and init[n.input[1]].shape[:2] == (1, 16)
    )


def _split_head(g, init):
    """Find the detect-head subgraph backward from the graph output.

    Non-Conv decode ops and the DFL expectation Conv belong to the head; every
    Conv immediately upstream of them is a head boundary tensor computed on the NPU.
    Returns (head_node_idxs, head_boundary_tensors_set, reachable_node_idxs).
    """
    if not g.output:
        return set(), set(), set()
    prod = {o: idx for idx, n in enumerate(g.node) for o in n.output}
    head_nodes = set()
    boundary = set()
    seen_head = set()
    stack = [g.output[0].name]
    while stack:
        t = stack.pop()
        if t in seen_head:
            continue
        seen_head.add(t)
        idx = prod.get(t)
        if idx is None:
            continue
        n = g.node[idx]
        if n.op_type == "Conv" and not _is_dfl_conv(n, init):
            boundary.add(t)
            continue
        head_nodes.add(idx)
        for inp in n.input:
            if inp:
                stack.append(inp)

    # All nodes reachable from the graph output (filters dead/auxiliary branches).
    reachable = set()
    seen_all = set()
    stack = [g.output[0].name]
    while stack:
        t = stack.pop()
        if t in seen_all:
            continue
        seen_all.add(t)
        idx = prod.get(t)
        if idx is None:
            continue
        reachable.add(idx)
        for inp in g.node[idx].input:
            if inp:
                stack.append(inp)
    return head_nodes, boundary, reachable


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

    Each stored channel takes the weights of its logical channel (duplicated for
    Add/Sum); pad channels get zeros.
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
    "Sum",
    "Concat",
    "Slice",
    "Split",
    "AveragePool",
    "MaxPool",
    "Resize",
}


def _slice_bounds(n, init):
    """Constant (start, end) of a one-axis channel Slice with step 1; anything
    else is refused rather than planned with guessed offsets."""
    for i in (1, 2):
        if n.input[i] not in init or len(init[n.input[i]]) != 1:
            raise PlanError(
                f"Slice {n.name}: starts/ends must be constant single values"
            )
    if len(n.input) >= 5 and n.input[4]:
        if n.input[4] not in init or [int(v) for v in init[n.input[4]]] != [1]:
            raise PlanError(f"Slice {n.name}: only step 1 is supported")
    return int(init[n.input[1]][0]), int(init[n.input[2]][0])


def _attr(n, name, default=None):
    for a in n.attribute:
        if a.name == name:
            from onnx import helper

            return helper.get_attribute_value(a)
    return default


def validate(model, nodes, init, shapes):
    """Strict check of everything the planner assumes.

    `nodes` are the nodes it will plan (SiLU pairs folded, detect head excluded);
    raises PlanError naming the first problem. Returns (input_name, input_size).
    """
    g = model.graph
    ins = [i for i in g.input if i.name not in init]
    if len(ins) != 1 or ins[0].type.tensor_type.elem_type != 1:
        raise PlanError("input must be a single float32 NCHW tensor")
    dims = [d.dim_value for d in ins[0].type.tensor_type.shape.dim]
    if (
        len(dims) != 4
        or dims[0] != 1
        or dims[1] != 3
        or dims[2] != dims[3]
        or dims[2] < 64
        or dims[2] > 1024
        or dims[2] % 32 != 0
    ):
        raise PlanError(
            f"input shape {dims} is not supported "
            "(need [1, 3, H, H] with H in 64..1024 and divisible by 32)"
        )
    inp_name = ins[0].name
    if len(g.output) != 1:
        raise PlanError(f"expected 1 graph output, found {len(g.output)}")
    produced = {o for n in g.node for o in n.output}
    for n in nodes:
        t, name = n.op_type, n.name or n.output[0]
        if _is_dfl_conv(n, init):
            continue
        if t not in NPU_OPS:
            raise PlanError(
                f"operator {t} (node {name}) is not supported on the NPU path; "
                f"only {sorted(NPU_OPS)} (plus SiLU = Sigmoid*x) can be planned "
                "before the detect head"
            )
        if any(
            i and i not in produced and i not in init and i != inp_name
            for i in n.input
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
            if w.shape[0] % groups or w.shape[1] * groups > 8192:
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
                    f"AveragePool {name}: only 2x2, stride 1, no padding is supported"
                )
        elif t == "MaxPool":
            ks = list(_attr(n, "kernel_shape", []))
            st = list(_attr(n, "strides", [1, 1]))
            pd = list(_attr(n, "pads", [0, 0, 0, 0]))
            ok_5 = ks == [5, 5] and st == [1, 1] and pd == [2, 2, 2, 2]
            ok_3 = ks == [3, 3] and st == [2, 2] and pd == [1, 1, 1, 1]
            if not (ok_5 or ok_3) or _attr(n, "ceil_mode", 0):
                raise PlanError(
                    f"MaxPool {name}: only 5x5 stride 1 pad 2 or 3x3 stride 2 pad 1 "
                    "is supported"
                )
        elif t == "Resize":
            if _attr(n, "mode", b"nearest") not in (b"nearest", "nearest"):
                raise PlanError(f"Resize {name}: only nearest-neighbour is supported")
            _resize_scale(n, init, shapes, name)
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
        elif t == "Slice":
            _slice_bounds(n, init)
    return inp_name, dims[2]


def _resize_scale(n, init, shapes, name):
    """Extract integer spatial scale factor (2, 4, or 8) for nearest Resize."""
    scales = init.get(n.input[2]) if len(n.input) > 2 and n.input[2] else None
    if scales is not None:
        sv = [float(v) for v in scales]
        if (
            len(sv) == 4
            and sv[0] == 1.0
            and sv[1] == 1.0
            and sv[2] == sv[3]
            and sv[2] in (1.0, 2.0, 4.0, 8.0, 16.0)
        ):
            return int(sv[2])
    sizes = init.get(n.input[3]) if len(n.input) > 3 and n.input[3] else None
    in_shp = shapes.get(n.input[0])
    if sizes is not None and in_shp and len(sizes) == 4 and len(in_shp) == 4:
        sz = [int(v) for v in sizes]
        if (
            sz[0] == in_shp[0]
            and sz[1] == in_shp[1]
            and sz[2] == sz[3]
            and sz[2] % in_shp[2] == 0
            and sz[2] // in_shp[2] in (1, 2, 4, 8, 16)
        ):
            return sz[2] // in_shp[2]
    raise PlanError(
        f"Resize {name}: only nearest-neighbour x2/x4/x8/x16 with constant scales "
        "or sizes is supported"
    )


def _has_dup_channels(slot):
    seen = set()
    for ch in slot.li:
        if ch >= 0:
            if ch in seen:
                return True
            seen.add(ch)
    return False


def build(model, m=DEFAULT_TILE_M):
    g, init, shapes, silu, skip = _graph(model)
    head_nodes, head_boundary, reachable = _split_head(g, init)
    nodes = [
        n
        for idx, n in enumerate(g.node)
        if idx in reachable and idx not in skip and idx not in head_nodes
    ]
    inp_name, inp_size = validate(model, nodes, init, shapes)
    P = ModelPlan()
    P.input_name = inp_name
    P.input_size = inp_size
    P.output_name = g.output[0].name

    # Count consumers of each tensor within the planned subgraph to decide if an
    # AveragePool can stay fused into a single stride-2 Conv's planes_avg pass.
    consumers = {}
    for n in nodes:
        for inp in n.input:
            if inp:
                consumers.setdefault(inp, []).append(n)

    # ---- 1. stored channel maps (li) in graph order ----------------------------------
    slots = {}  # tensor -> Slot
    slice_meta = {}  # slice_out -> (src_tensor, s_, e_)
    eff_inputs = {}  # Concat/Add/Sum output -> list of effective input tensor names
    fused_avg = set()  # AveragePool outputs fused into planes_avg

    def level_of(t):
        s = shapes.get(t)
        return s[2] if s else 0

    def mk(name, C, level):
        slots[name] = Slot(name, level, C, list(range(C)) + [-1] * (up32(C) - C))

    def mk_slice(name, src_name, s_, e_):
        src = slots[src_name]
        idx = [i for i, ch in enumerate(src.li) if s_ <= ch < e_]
        if not idx or idx[-1] - idx[0] + 1 != len(idx):
            raise PlanError(
                f"slice {name} of {src.name} [{s_}:{e_}] is not contiguous "
                "in stored channel order"
            )
        a = (idx[0] // 32) * 32
        b = up32(idx[-1] + 1)
        li = [(src.li[i] - s_) if (s_ <= src.li[i] < e_) else -1 for i in range(a, b)]
        sl = Slot(name, src.level, e_ - s_, li)
        sl.region = "view:" + src_name
        sl.c0 = a
        slots[name] = sl
        slice_meta[name] = (src_name, s_, e_)
        return sl

    npu_convs, host_nodes = [], []
    head_tensors_ordered = []
    mk(inp_name, 3, inp_size)
    for n in nodes:
        t = n.op_type
        if t == "Conv":
            if _is_dfl_conv(n, init):
                continue
            w = init[n.input[1]]
            out = silu.get(n.output[0], n.output[0])
            mk(out, w.shape[0], level_of(n.output[0]))
            npu_convs.append(n)
            if n.output[0] in head_boundary or out in head_boundary:
                head_tensors_ordered.append(out)
        elif t in ("Add", "Sum"):
            ins_t = list(n.input)
            base_sl = slots[ins_t[0]]
            li = []
            for inp in ins_t:
                li += slots[inp].li
            slots[n.output[0]] = Slot(n.output[0], base_sl.level, base_sl.C, li)
            eff_inputs[n.output[0]] = ins_t
        elif t == "Concat":
            # Coalesce consecutive inputs that are adjacent slices of the same source.
            runs = []
            for inp in n.input:
                if inp in slice_meta:
                    src_n, s0, e0 = slice_meta[inp]
                    if (
                        runs
                        and runs[-1][0] == "run"
                        and runs[-1][1] == src_n
                        and runs[-1][3] == s0
                    ):
                        runs[-1][3] = e0
                        runs[-1][4].append(inp)
                    else:
                        runs.append(["run", src_n, s0, e0, [inp]])
                else:
                    runs.append(["node", inp])
            c_ins = []
            for idx_r, r in enumerate(runs):
                if r[0] == "node":
                    c_ins.append(r[1])
                elif len(r[4]) == 1:
                    c_ins.append(r[4][0])
                else:
                    _, src_n, s0, e0, _ = r
                    if s0 == 0 and e0 == slots[src_n].C:
                        c_ins.append(src_n)
                    else:
                        coal_name = f"__coal_{n.output[0]}_{idx_r}"
                        mk_slice(coal_name, src_n, s0, e0)
                        c_ins.append(coal_name)
            li, off = [], 0
            for inp in c_ins:
                c = slots[inp]
                li += [(x + off if x >= 0 else -1) for x in c.li]
                off += c.C
            slots[n.output[0]] = Slot(n.output[0], slots[c_ins[0]].level, off, li)
            eff_inputs[n.output[0]] = c_ins
        elif t in ("Slice", "Split"):
            if t == "Slice":
                s0, e0 = _slice_bounds(n, init)
                dim = slots[n.input[0]].C
                # ONNX semantics: negative bounds count from the end, oversize
                # bounds (INT64_MAX = "to the end") clamp to the channel count.
                s0 = min(max(s0 + dim if s0 < 0 else s0, 0), dim)
                e0 = min(max(e0 + dim if e0 < 0 else e0, 0), dim)
                if not 0 <= s0 < e0 <= dim:
                    raise PlanError(
                        f"Slice {n.name}: empty or inverted channel range "
                        f"[{s0}:{e0}] of {dim} channels"
                    )
                parts = [(n.output[0], s0, e0)]
            else:
                if len(n.input) > 1 and n.input[1] in init:
                    sizes = [int(v) for v in init[n.input[1]]]
                elif _attr(n, "split") is not None:
                    sizes = [int(v) for v in _attr(n, "split")]  # opset <= 12
                else:
                    raise PlanError(f"Split {n.name}: needs constant split sizes")
                acc = 0
                parts = []
                for o, sz in zip(n.output, sizes):
                    parts.append((o, acc, acc + sz))
                    acc += sz
            for o, s_, e_ in parts:
                mk_slice(o, n.input[0], s_, e_)
        elif t in ("AveragePool", "MaxPool", "Resize"):
            src = slots[n.input[0]]
            if t == "MaxPool" and _has_dup_channels(src):
                raise PlanError(
                    f"MaxPool {n.name}: cannot follow Add/Sum directly on NPU"
                )
            if t == "AveragePool":
                cons = consumers.get(n.output[0], [])
                if (
                    len(cons) == 1
                    and cons[0].op_type == "Conv"
                    and list(_attr(cons[0], "strides", [1, 1])) == [2, 2]
                ):
                    fused_avg.add(n.output[0])
                    mk(n.output[0], src.C, src.level)
                else:
                    mk(n.output[0], src.C, level_of(n.output[0]))
            else:
                mk(n.output[0], src.C, level_of(n.output[0]))
            host_nodes.append(n)
    P.slots = slots
    P.head_tensors = head_tensors_ordered

    # ---- 2. slot assignment: concat / Add / Sum children live in parent's region -----
    parents = [n for n in nodes if n.op_type in ("Concat", "Add", "Sum")]
    assign = {}  # tensor -> (root region tensor, c0)
    root_claims = {}  # root -> list of (lo, hi, owner_tensor)
    copies = []
    copy_ops = {}  # parent_out -> list of (src_tensor, copy_slot_name)

    def _overlaps_other(root, lo, hi, owner):
        for a, b, who in root_claims.get(root, ()):
            if who != owner and lo < b and a < hi:
                return True
        return False

    for n in reversed(parents):
        out = n.output[0]
        root, base = assign.get(out, (out, 0))
        assign.setdefault(out, (root, base))
        c = 0
        new_inputs = []
        for idx_i, inp in enumerate(eff_inputs[out]):
            s = slots[inp]
            w_s = len(s.li)
            target, c_t = inp, c
            if s.region.startswith("view:"):
                src_name = s.region[5:]
                target, c_t = src_name, c - s.c0
            pos = base + c_t
            t_width = len(slots[target].li)
            can_alias = pos >= 0 and (
                assign[target] == (root, pos)
                if target in assign
                else (
                    target in eff_inputs
                    or not _overlaps_other(root, pos, pos + t_width, target)
                )
            )
            if can_alias:
                if target not in assign:
                    assign[target] = (root, pos)
                    if target not in eff_inputs:
                        root_claims.setdefault(root, []).append(
                            (pos, pos + t_width, target)
                        )
                new_inputs.append(inp)
            else:
                copy_name = f"__copy_{out}_{idx_i}"
                copy_li = list(range(s.C)) + [-1] * (up32(s.C) - s.C)
                slots[copy_name] = Slot(copy_name, s.level, s.C, copy_li)
                cw = len(copy_li)
                assign[copy_name] = (root, base + c)
                root_claims.setdefault(root, []).append(
                    (base + c, base + c + cw, copy_name)
                )
                copies.append((inp, copy_name))
                copy_ops.setdefault(out, []).append((inp, copy_name))
                new_inputs.append(copy_name)
            c += w_s
        eff_inputs[out] = new_inputs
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
        if t == inp_name:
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
        if rid in fused_avg:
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
        if t in ("Concat", "Add", "Sum"):
            for src_i, dst_c in copy_ops.get(n.output[0], ()):
                steps.append(("host", HostPass("copy", src_i, dst_c, {})))
            continue
        if t == "Conv" and n in npu_convs:
            attrs = {a.name: a for a in n.attribute}
            groups = attrs["group"].i if "group" in attrs else 1
            stride = list(attrs["strides"].ints) if "strides" in attrs else [1, 1]
            w, b = init[n.input[1]], init[n.input[2]]
            kh = w.shape[2]
            out = silu.get(n.output[0], n.output[0])
            mode = 1 if n.output[0] in silu else 0
            from_image = n.input[0] == inp_name
            if from_image and first_conv:
                P.layer0 = dict(node=n.name, w=w, b=b, out=out)
            first_conv = False
            kind = "p" if kh == 1 else ("s" if stride == [2, 2] else "t")
            if from_image and kind != "s":
                raise PlanError(
                    f"Conv {n.name}: only stride-2 convolutions may read the image"
                )
            osl = slots[out]
            orr = regions[osl.region]
            wd = _dense(w, groups)
            if kind == "s" and from_image:
                li = [0, 1, 2] + [-1] * 29
                Hin = inp_size
                pl = plan.plane_pix(Hin, m)
                planes[n.name] = dict(
                    E=base, O=base + pl * 32, pitch=32, pix=pl,
                    src=inp_name, avg=False, level=Hin, src_level=Hin,
                )
                base += 2 * pl * 32
                steps.append(
                    ("host", HostPass("planes_img", inp_name, n.name, planes[n.name]))
                )
                in_base = planes[n.name]["E"]
                in_P = 32
                in_c0 = 0
                ib2 = planes[n.name]["O"]
                lvl = Hin
            elif kind == "s":
                t_in = n.input[0]
                avg = t_in in fused_avg
                src_t = prod[t_in].input[0] if avg else t_in
                isl = slots[src_t]
                li = isl.li
                Hin = isl.level
                H_even = Hin + 1 if Hin % 2 else Hin
                pl = plan.plane_pix(H_even, m)
                planes[n.name] = dict(
                    E=base, O=base + pl * len(li), pitch=len(li), pix=pl,
                    src=src_t, avg=avg, level=H_even, src_level=Hin,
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
                lvl = H_even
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
                N = up32(o1 - o0)
                spec = plan.LayerSpec(
                    kind, lvl, len(li), N, mode, 1,
                    in_base, in_P, in_c0,
                    orr["base"], orr["pitch"], osl.c0 + o0,
                    w_off, o1 - o0, LAY, ib2,
                )
                w_off += (spec.K + 32) * spec.N
                layers.append(Layer(n.name, spec, sw[o0:o1], b[o0:o1], out, e, o0))
                steps.append(("layer", len(layers) - 1))
        elif t == "AveragePool" and n.output[0] not in fused_avg:
            steps.append(("host", HostPass("avgpool", n.input[0], n.output[0], {})))
        elif t == "MaxPool":
            ks = int(_attr(n, "kernel_shape", [5, 5])[0])
            st = int(_attr(n, "strides", [1, 1])[0])
            pd = int(_attr(n, "pads", [2, 2, 2, 2])[0])
            steps.append(
                (
                    "host",
                    HostPass(
                        "maxpool",
                        n.input[0],
                        n.output[0],
                        {"k": ks, "stride": st, "pad": pd},
                    ),
                )
            )
        elif t == "Resize":
            scale = _resize_scale(n, init, shapes, n.name or n.output[0])
            steps.append(
                ("host", HostPass("resize", n.input[0], n.output[0], {"scale": scale}))
            )
    P.layers, P.steps, P.planes = layers, steps, planes
    P.sink = base
    P.sink_size = 0
    P.act_elems = base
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
        for e in plan.check_layer(layer.spec, m, P.a_elems, P.w_elems, P.act_elems):
            errs.append(f"layer {i} ({layer.node}): {e}")
        if layer.spec.out_c0 + up32(layer.spec.Nreal) > layer.spec.out_P:
            errs.append(f"layer {i}: drained span exceeds pitch")
    by_region = {}
    for t, s in P.slots.items():
        if t == getattr(P, "input_name", "images"):
            continue
        by_region.setdefault(s.region, []).append((s.c0, s.c0 + len(s.li), t))
    for rid, lst in by_region.items():
        if rid not in P.regions or P.regions[rid].get("skip"):
            continue
        pitch = P.regions[rid]["pitch"]
        lst = sorted(lst)
        for (a0, a1, ta), (b0, b1, tb) in zip(lst, lst[1:]):
            if (
                b0 < a1
                and not _is_view(P, ta, tb)
                and not _disjoint_readonly_views(P, ta, tb)
            ):
                errs.append(
                    f"region {rid}: slots {ta} [{a0},{a1}) and {tb} [{b0},{b1}) overlap"
                )
        if lst[-1][1] > pitch:
            errs.append(f"region {rid}: slot exceeds pitch {pitch}")
    return errs


def _written_tensors(P):
    w = {layer.out_tensor for layer in P.layers}
    for st in P.steps:
        if st[0] == "host":
            w.add(st[1].dst)
    return w


def _disjoint_readonly_views(P, ta, tb):
    """Two never-written slots whose live channels are disjoint may share padding.

    Unaligned Slice/Split outputs are 32-aligned windows with -1 (zero-weight)
    padding; neighbouring windows overlap in that padding only.
    """
    written = _written_tensors(P)
    if ta in written or tb in written:
        return False

    def live(t):
        s = P.slots[t]
        return {s.c0 + k for k, ch in enumerate(s.li) if ch >= 0}

    return not (live(ta) & live(tb))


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

    P = build(normalize(onnx.load(sys.argv[1])), DEFAULT_TILE_M)
    errs = check(P)
    assert not errs, errs[:5]
    a = generator_args(P)
    print(a["layers"], a["a_elems"], a["w_elems"], a["act_elems"], a["sink"])
