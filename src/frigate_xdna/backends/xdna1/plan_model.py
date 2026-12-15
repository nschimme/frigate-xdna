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
_VIEW = "view:"  # Slot.region prefix of a channel view, until placement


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
    kind: str  # im2col_img, planes_img, planes[_avg], avgpool, maxpool, resize, copy
    src: str
    dst: str
    info: dict = field(default_factory=dict)


class ModelPlan:
    pass


def _type_shapes(values):
    return {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in values}


def _initializers(g):
    from onnx import numpy_helper

    return {i.name: numpy_helper.to_array(i) for i in g.initializer}


def _silu_pairs(g):
    """Sigmoid input -> output of the `Mul` that completes a SiLU."""
    sig = {n.input[0]: n for n in g.node if n.op_type == "Sigmoid"}
    silu = {}
    for n in g.node:
        if n.op_type != "Mul":
            continue
        for a in n.input:
            if a in sig and sig[a].output[0] in n.input:
                silu[a] = n.output[0]
    return silu


def _is_silu_part(n, silu):
    if n.op_type == "Sigmoid":
        return n.input[0] in silu
    return n.op_type == "Mul" and any(a in silu for a in n.input)


def _graph(model):
    g = model.graph
    init = _initializers(g)
    shapes = _type_shapes(list(g.value_info) + list(g.input) + list(g.output))
    skip = _fold_constants(g, init, shapes)
    silu = _silu_pairs(g)
    skip.update(idx for idx, n in enumerate(g.node) if _is_silu_part(n, silu))
    return g, init, shapes, silu, skip


def _attr(n, name, default=None):
    for a in n.attribute:
        if a.name == name:
            from onnx import helper

            return helper.get_attribute_value(a)
    return default


def _ints_of(n, k, name, init):
    """Integer list from constant input `k`, else from attribute `name`."""
    if len(n.input) > k and n.input[k]:
        return [int(v) for v in init[n.input[k]].reshape(-1)]
    v = _attr(n, name)
    return None if v is None else [int(x) for x in v]


def _fold_constant_node(n, _init, _shapes):
    from onnx import numpy_helper

    val = [a for a in n.attribute if a.name == "value"]
    return numpy_helper.to_array(val[0].t) if len(val) == 1 else None


def _fold_shape_node(n, _init, shapes):
    d = shapes.get(n.input[0])
    return np.array(d, np.int64) if d and all(d) else None


def _fold_div(_n, x, _init):
    return x[0] // x[1] if x[0].dtype.kind in "iu" else x[0] / x[1]


def _fold_squeeze(n, x, init):
    ax = _ints_of(n, 1, "axes", init)
    return np.squeeze(x[0], axis=None if ax is None else tuple(ax))


def _fold_cast(n, x, _init):
    from onnx import helper

    return x[0].astype(helper.tensor_dtype_to_np_dtype(_attr(n, "to")))


# ops that need no constant input
_SOURCE_FOLDS = {"Constant": _fold_constant_node, "Shape": _fold_shape_node}

# ops evaluated from constant inputs: (node, inputs, initializers) -> value
_VALUE_FOLDS = {
    "Gather": lambda n, x, _: np.take(x[0], x[1], axis=_attr(n, "axis", 0)),
    "Add": lambda n, x, _: np.add(x[0], x[1]),
    "Sub": lambda n, x, _: np.subtract(x[0], x[1]),
    "Mul": lambda n, x, _: np.multiply(x[0], x[1]),
    "Div": _fold_div,
    "Concat": lambda n, x, _: np.concatenate(x, axis=_attr(n, "axis", 0)),
    "Squeeze": _fold_squeeze,
    "Unsqueeze": lambda n, x, init: np.expand_dims(
        x[0], tuple(_ints_of(n, 1, "axes", init))
    ),
    "Reshape": lambda n, x, _: x[0].reshape([int(v) for v in x[1]]),
    "Cast": _fold_cast,
}


def _fold_node(n, init, shapes):
    """The constant value of `n`, or None if it is not (or not known to be) one."""
    source = _SOURCE_FOLDS.get(n.op_type)
    if source is not None:
        return source(n, init, shapes)
    x = [init.get(i) for i in n.input]
    fold = _VALUE_FOLDS.get(n.op_type)
    if fold is None or any(v is None for v in x):
        return None
    return fold(n, x, init)


def _fold_constants(g, init, shapes):
    """Fold Constant nodes and all-constant shape arithmetic into `init`.

    Exports that were not run through onnx-simplifier (opset <= 12 `Constant`
    nodes, `Shape -> Gather -> Add` chains) carry values that are constants for
    a static input. Only nodes whose inputs are all constant are folded, so a
    data-path node is never touched; anything not understood is left in place
    and the planner refuses it as before. Returns the folded node indexes.
    """
    skip = set()
    for idx, n in enumerate(g.node):
        if len(n.output) != 1 or n.output[0] in init:
            continue
        try:
            v = _fold_node(n, init, shapes)
        except (ValueError, TypeError, IndexError, KeyError):
            v = None
        if v is not None:
            init[n.output[0]] = np.asarray(v)
            skip.add(idx)
    return skip


def _fold_once(m):
    """Move the constant nodes of `m` into initializers; False if there are none."""
    from onnx import numpy_helper

    g = m.graph
    init = _initializers(g)
    have = set(init)
    shapes = _type_shapes(list(g.value_info) + list(g.input) + list(g.output))
    skip = _fold_constants(g, init, shapes)
    if not skip:
        return False
    keep = [n for i, n in enumerate(g.node) if i not in skip]
    for n in [g.node[i] for i in sorted(skip)]:
        if n.output[0] not in have:
            g.initializer.append(
                numpy_helper.from_array(init[n.output[0]], n.output[0])
            )
    del g.node[:]
    g.node.extend(keep)
    return True


def normalize(model):
    """Return `model` with shape inference done and constant arithmetic folded.

    Folding runs to a fixpoint: a folded `Shape -> Gather -> Add` chain can be
    the `ends` of a Slice whose output shape inference could not otherwise
    resolve. A `Unsqueeze* -> Concat(0) -> ReduceSum(0)` group is rewritten to
    the equivalent `Sum` node. Input is not modified.
    """
    import onnx
    from onnx import shape_inference

    m = onnx.ModelProto()
    m.CopyFrom(model)
    m = shape_inference.infer_shapes(m)
    for _ in range(8):
        if not _fold_once(m):
            break
        m = shape_inference.infer_shapes(m)
    _drop_identity_resizes(m.graph)
    _rewrite_sums(m.graph)
    return shape_inference.infer_shapes(m)


def _optional_const(n, k, init):
    return init.get(n.input[k]) if len(n.input) > k and n.input[k] else None


def _resize_has_nchw_axes(n):
    """True when Resize targets the four NCHW axes in order."""
    axes = _attr(n, "axes")
    if axes is None:
        return True
    return [int(a) + 4 if -4 <= int(a) < 0 else int(a) for a in axes] == [0, 1, 2, 3]


def _is_identity_resize(n, init, shp):
    """True for a nearest Resize whose output size equals its input size."""
    if any(a.name == "mode" and a.s != b"nearest" for a in n.attribute):
        return False
    if not _resize_has_nchw_axes(n):
        return False
    sizes = _optional_const(n, 3, init)
    src = shp.get(n.input[0])
    if (
        sizes is not None
        and np.asarray(sizes).shape == (4,)
        and src
        and [int(v) for v in sizes] == src
        and all(src)
    ):
        return True
    scales = _optional_const(n, 2, init)
    # exact comparison on purpose: a near-1 scale is not an identity, and
    # array_equal also rejects any shape but a flat four
    return scales is not None and np.array_equal(scales, np.ones(4))


def _identity_resize_aliases(g):
    """Output -> input of every Resize that can be dropped."""
    init = _initializers(g)
    shp = _type_shapes(list(g.value_info) + list(g.input))
    outs = {o.name for o in g.output}
    prod = {o: n for n in g.node for o in n.output}
    alias = {}
    for n in g.node:
        if n.op_type != "Resize" or n.output[0] in outs:
            continue
        src_node = prod.get(n.input[0])
        if src_node is not None and src_node.op_type in ("Slice", "Split"):
            continue  # a Split window is not a stored tensor: keep the Resize
        if _is_identity_resize(n, init, shp):
            alias[n.output[0]] = n.input[0]
    return alias


def _drop_identity_resizes(g):
    """Rewire consumers of a nearest `Resize` whose output size equals its input."""
    alias = _identity_resize_aliases(g)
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


def _axes(n, k, init):
    if len(n.input) > k and n.input[k] in init:
        return [int(v) for v in init[n.input[k]].reshape(-1)]
    for a in n.attribute:
        if a.name == "axes":
            return [int(v) for v in a.ints]
    return None


def _int_attr(n, name):
    return [a.i for a in n.attribute if a.name == name]


class _SumRewrite:
    def __init__(self, g):
        self.init = _initializers(g)
        self.prod = {o: n for n in g.node for o in n.output}
        self.uses = {}
        for n in g.node:
            for i in n.input:
                self.uses[i] = self.uses.get(i, 0) + 1

    def _only_used_once(self, n):
        return self.uses[n.output[0]] == 1

    def _concat_of(self, n):
        """The single-use axis-0 Concat feeding ReduceSum `n`, or None."""
        if n.op_type != "ReduceSum" or _axes(n, 1, self.init) != [0]:
            return None
        c = self.prod.get(n.input[0])
        if _int_attr(n, "keepdims") != [0] or c is None or c.op_type != "Concat":
            return None
        if not self._only_used_once(c) or _int_attr(c, "axis") != [0]:
            return None
        return c

    def _is_stacked(self, u):
        return (
            u is not None
            and u.op_type == "Unsqueeze"
            and _axes(u, 1, self.init) == [0]
            and self._only_used_once(u)
        )

    def group(self, n):
        """(replacement Sum node, nodes it replaces) for ReduceSum `n`, or None."""
        from onnx import helper

        c = self._concat_of(n)
        if c is None:
            return None
        us = [self.prod.get(i) for i in c.input]
        if not all(self._is_stacked(u) for u in us):
            return None
        node = helper.make_node(
            "Sum", [u.input[0] for u in us], [n.output[0]], name=n.name + "_sum"
        )
        return node, us + [c, n]


def _rewrite_sums(g):
    """`Unsqueeze* -> Concat(0) -> ReduceSum(0, keepdims 0)` becomes `Sum`."""
    rewrite = _SumRewrite(g)
    drop, repl = set(), {}
    for n in g.node:
        found = rewrite.group(n)
        if found is not None:
            repl[n.output[0]] = found[0]
            drop.update(id(x) for x in found[1])
    if not repl:
        return
    out = []
    for x in g.node:
        if id(x) not in drop:
            out.append(x)
        elif x.op_type == "ReduceSum" and x.output[0] in repl:
            out.append(repl[x.output[0]])
    del g.node[:]
    g.node.extend(out)


def _is_dfl_conv(n, init):
    return (
        n.op_type == "Conv"
        and len(n.input) >= 2
        and n.input[1] in init
        and init[n.input[1]].shape[:2] == (1, 16)
    )


def _walk_back(g, prod, expand):
    """Visit the producers of the graph output; `expand(tensor, idx)` returns
    False to stop at that node."""
    seen = set()
    stack = [g.output[0].name]
    while stack:
        t = stack.pop()
        if t in seen:
            continue
        seen.add(t)
        idx = prod.get(t)
        if idx is not None and expand(t, idx):
            stack.extend(i for i in g.node[idx].input if i)


def _split_head(g, init):
    """Find the detect-head subgraph backward from the graph output.

    Non-Conv decode ops and the DFL expectation Conv belong to the head; every
    Conv immediately upstream of them is a head boundary tensor computed on the NPU.
    Returns (head_node_idxs, head_boundary_tensors_set, reachable_node_idxs).
    """
    if not g.output:
        return set(), set(), set()
    prod = {o: idx for idx, n in enumerate(g.node) for o in n.output}
    head_nodes, boundary, reachable = set(), set(), set()

    def head(t, idx):
        n = g.node[idx]
        if n.op_type == "Conv" and not _is_dfl_conv(n, init):
            boundary.add(t)
            return False
        head_nodes.add(idx)
        return True

    def every(_t, idx):
        reachable.add(idx)
        return True

    _walk_back(g, prod, head)
    # All nodes reachable from the graph output (filters dead/auxiliary branches).
    _walk_back(g, prod, every)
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


def _equal_split_sizes(n, dim: int, opset: int) -> list[int]:
    """Sizes of the Split-13/18 equal form: no `split` input and no
    opset-12 `split` attribute, so the axis dimension is chunked by
    output count.

    ONNX semantics differ by opset (both verified against
    onnxruntime 1.32):

    - Split-13: the input must be EVENLY divisible by the number of
      outputs; anything else is refused by the runtime ("not evenly
      splittable"), so the planner refuses it too.
    - Split-18 (where the `num_outputs` attribute exists): every
      output except the last gets ceil(dim / N); the last gets the
      remainder — 10/3 -> [4, 4, 2]; 6/4 -> [2, 2, 2, 0]. A
      non-positive last output is refused (the planner cannot model
      an empty channel slot).
    """
    name = n.name or "Split"
    axis = _attr(n, "axis", 0)
    if axis != 1:
        raise PlanError(
            f"Split {name}: only channel-axis (axis=1) equal splits are "
            f"planned, got axis={axis}")
    declared = len(n.output)
    num_outputs = _attr(n, "num_outputs")
    if opset < 18:
        if num_outputs is not None:
            raise PlanError(
                f"Split {name}: num_outputs is not defined before "
                f"opset 18 (model declares {opset})")
        if declared < 1:
            raise PlanError(f"Split {name}: no outputs")
        if dim < 1 or dim % declared != 0:
            raise PlanError(
                f"Split {name}: opset-{opset} equal split requires "
                f"{dim} channels to divide evenly into {declared} outputs")
        return [dim // declared] * declared
    if num_outputs is not None and num_outputs != declared:
        raise PlanError(
            f"Split {name}: num_outputs={num_outputs} does not match "
            f"{declared} declared outputs")
    if declared < 1:
        raise PlanError(f"Split {name}: no outputs")
    if dim < 1:
        raise PlanError(f"Split {name}: cannot split {dim} channels")
    base = -(-dim // declared)  # ceil(dim / N)
    last = dim - base * (declared - 1)
    if last < 1:
        raise PlanError(
            f"Split {name}: splitting {dim} channels into {declared} "
            f"outputs would empty the last one")
    sizes = [base] * declared
    sizes[-1] = last
    return sizes


def _check_input(g, init):
    """(name, size) of the single supported image input."""
    ins = [i for i in g.input if i.name not in init]
    if len(ins) != 1 or ins[0].type.tensor_type.elem_type != 1:
        raise PlanError("input must be a single float32 NCHW tensor")
    dims = [d.dim_value for d in ins[0].type.tensor_type.shape.dim]
    ok = (
        len(dims) == 4
        and dims[:2] == [1, 3]
        and dims[2] == dims[3]
        and 64 <= dims[2] <= 1024
        and dims[2] % 32 == 0
    )
    if not ok:
        raise PlanError(
            f"input shape {dims} is not supported "
            "(need [1, 3, H, H] with H in 64..1024 and divisible by 32)"
        )
    return ins[0].name, dims[2]


def _check_conv_window(n, name, w):
    kh, kw = w.shape[2], w.shape[3]
    strides = list(_attr(n, "strides", [1, 1]))
    pads = list(_attr(n, "pads", [0, 0, 0, 0]))
    if _attr(n, "auto_pad", b"NOTSET") not in (b"NOTSET", "NOTSET"):
        raise PlanError(f"Conv {name}: auto_pad is not supported")
    if list(_attr(n, "dilations", [1, 1])) != [1, 1]:
        raise PlanError(f"Conv {name}: dilation is not supported")
    if kh != kw or kh not in (1, 3):
        raise PlanError(f"Conv {name}: kernel {kh}x{kw} is not supported (1x1 or 3x3)")
    if pads != ([0] * 4 if kh == 1 else [1] * 4):
        raise PlanError(
            f"Conv {name}: padding {pads} is not supported (0 for 1x1, 1 for 3x3)"
        )
    if strides not in ([1, 1], [2, 2]) or (strides == [2, 2] and kh != 3):
        raise PlanError(
            f"Conv {name}: strides {strides} are not supported "
            "(1, or 2 with a 3x3 kernel)"
        )


def _check_conv(n, name, init, _shapes):
    if len(n.input) != 3 or n.input[1] not in init or n.input[2] not in init:
        raise PlanError(f"Conv {name}: needs constant weights and a constant bias")
    w = init[n.input[1]]
    _check_conv_window(n, name, w)
    groups = _attr(n, "group", 1)
    if w.shape[0] % groups or w.shape[1] * groups > 8192:
        raise PlanError(f"Conv {name}: group {groups} does not fit the weights")


def _check_avgpool(n, name, _init, _shapes):
    if (
        list(_attr(n, "kernel_shape", [])) != [2, 2]
        or list(_attr(n, "strides", [1, 1])) != [1, 1]
        or any(_attr(n, "pads", [0, 0, 0, 0]))
        or _attr(n, "ceil_mode", 0)
    ):
        raise PlanError(
            f"AveragePool {name}: only 2x2, stride 1, no padding is supported"
        )


def _check_maxpool(n, name, _init, _shapes):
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


def _check_resize(n, name, init, shapes):
    if _attr(n, "mode", b"nearest") not in (b"nearest", "nearest"):
        raise PlanError(f"Resize {name}: only nearest-neighbour is supported")
    _resize_scale(n, init, shapes, name)


def _channel_axis_error(n, name):
    return PlanError(f"{n.op_type} {name}: only the channel axis is supported")


def _check_channel_axis(n, name, _init, _shapes):
    if _attr(n, "axis", 1) != 1:
        raise _channel_axis_error(n, name)


def _check_slice(n, name, init, _shapes):
    on_channels = (
        len(n.input) >= 4
        and n.input[3] in init
        and [int(v) for v in init[n.input[3]]] == [1]
    )
    if not on_channels:
        raise _channel_axis_error(n, name)
    _slice_bounds(n, init)


_NODE_CHECKS = {
    "Conv": _check_conv,
    "AveragePool": _check_avgpool,
    "MaxPool": _check_maxpool,
    "Resize": _check_resize,
    "Concat": _check_channel_axis,
    "Split": _check_channel_axis,
    "Slice": _check_slice,
}


def _check_node(n, name, init, shapes, known):
    if n.op_type not in NPU_OPS:
        raise PlanError(
            f"operator {n.op_type} (node {name}) is not supported on the NPU path; "
            f"only {sorted(NPU_OPS)} (plus SiLU = Sigmoid*x) can be planned "
            "before the detect head"
        )
    if any(i and i not in known and i not in init for i in n.input):
        raise PlanError(
            f"node {name} has an input that is neither an initializer "
            "nor produced by the graph"
        )
    check_op = _NODE_CHECKS.get(n.op_type)
    if check_op is not None:
        check_op(n, name, init, shapes)


def _opset_version(model) -> int:
    """Version of the default-domain opset the model declares.

    Split semantics differ at 13 vs 18 (even-divisibility vs
    ceil-with-remainder); the default domain is the one that governs
    the standard operators this planner supports.
    """
    for o in getattr(model, "opset_import", ()):
        if o.domain in ("", "ai.onnx"):
            return o.version
    return 18  # the documented model contract; nothing older is expected


def validate(model, nodes, init, shapes):
    """Strict check of everything the planner assumes.

    `nodes` are the nodes it will plan (SiLU pairs folded, detect head excluded);
    raises PlanError naming the first problem. Returns (input_name, input_size).
    """
    g = model.graph
    inp_name, inp_size = _check_input(g, init)
    if len(g.output) != 1:
        raise PlanError(f"expected 1 graph output, found {len(g.output)}")
    known = {o for n in g.node for o in n.output}
    known.add(inp_name)
    for n in nodes:
        if not _is_dfl_conv(n, init):
            _check_node(n, n.name or n.output[0], init, shapes, known)
    return inp_name, inp_size


_RESIZE_FACTORS = (1, 2, 4, 8, 16)


def _factor_from_scales(scales):
    if scales is None or np.asarray(scales).shape != (4,):
        return None
    sv = [float(v) for v in scales]
    # exact list comparison on purpose: a near-integer scale is refused
    for factor in _RESIZE_FACTORS:
        if sv == [1.0, 1.0, float(factor), float(factor)]:
            return factor
    return None


def _factor_from_sizes(sizes, in_shp):
    if (
        sizes is None
        or not in_shp
        or np.asarray(sizes).shape != (4,)
        or len(in_shp) != 4
    ):
        return None
    sz = [int(v) for v in sizes]
    if sz[:2] != list(in_shp[:2]) or sz[2] != sz[3] or sz[2] % in_shp[2]:
        return None
    factor = sz[2] // in_shp[2]
    return factor if factor in _RESIZE_FACTORS else None


def _resize_scale(n, init, shapes, name):
    """Extract integer spatial scale factor (up to 16) for nearest Resize."""
    if not _resize_has_nchw_axes(n):
        raise PlanError(f"Resize {name}: only default NCHW axes are supported")
    factor = _factor_from_scales(_optional_const(n, 2, init))
    if factor is None:
        factor = _factor_from_sizes(_optional_const(n, 3, init), shapes.get(n.input[0]))
    if factor is None:
        raise PlanError(
            f"Resize {name}: only nearest-neighbour x2/x4/x8/x16 with constant "
            "scales or sizes is supported"
        )
    return factor


def _has_dup_channels(slot):
    seen = set()
    for ch in slot.li:
        if ch >= 0:
            if ch in seen:
                return True
            seen.add(ch)
    return False


def _level_of(shapes, t):
    s = shapes.get(t)
    return s[2] if s else 0


class _ChannelMaps:
    """Step 1: stored channel map (`li`) of every tensor, in graph order."""

    def __init__(self, nodes, init, shapes, silu, head_boundary, opset):
        self.init, self.shapes, self.silu = init, shapes, silu
        self.opset = opset
        self.head_boundary = head_boundary
        self.slots = {}  # tensor -> Slot
        self.slice_meta = {}  # slice_out -> (src_tensor, start, end)
        self.eff_inputs = {}  # Concat/Add/Sum output -> effective input names
        self.fused_avg = set()  # AveragePool outputs fused into planes_avg
        self.npu_convs = []
        self.head_tensors = []
        # consumers within the planned subgraph decide whether an AveragePool
        # can stay fused into a single stride-2 Conv's planes_avg pass
        self.consumers = {}
        for n in nodes:
            for inp in n.input:
                if inp:
                    self.consumers.setdefault(inp, []).append(n)

    def make(self, name, channels, level):
        li = list(range(channels)) + [-1] * (up32(channels) - channels)
        self.slots[name] = Slot(name, level, channels, li)

    def _make_slice(self, name, src_name, start, end):
        src = self.slots[src_name]
        idx = [i for i, ch in enumerate(src.li) if start <= ch < end]
        if not idx or idx[-1] - idx[0] + 1 != len(idx):
            raise PlanError(
                f"slice {name} of {src.name} [{start}:{end}] is not contiguous "
                "in stored channel order"
            )
        a = (idx[0] // 32) * 32
        b = up32(idx[-1] + 1)
        li = [
            (src.li[i] - start) if (start <= src.li[i] < end) else -1
            for i in range(a, b)
        ]
        sl = Slot(name, src.level, end - start, li)
        sl.region = _VIEW + src_name
        sl.c0 = a
        self.slots[name] = sl
        self.slice_meta[name] = (src_name, start, end)

    def conv(self, n):
        if _is_dfl_conv(n, self.init):
            return
        w = self.init[n.input[1]]
        out = self.silu.get(n.output[0], n.output[0])
        self.make(out, w.shape[0], _level_of(self.shapes, n.output[0]))
        self.npu_convs.append(n)
        if n.output[0] in self.head_boundary or out in self.head_boundary:
            self.head_tensors.append(out)

    def add(self, n):
        ins = list(n.input)
        base = self.slots[ins[0]]
        li = []
        for inp in ins:
            li += self.slots[inp].li
        self.slots[n.output[0]] = Slot(n.output[0], base.level, base.C, li)
        self.eff_inputs[n.output[0]] = ins

    def _adjacent_runs(self, inputs):
        """Group consecutive inputs that are adjacent slices of one source."""
        runs = []  # [src, start, end, members]; src None = a plain tensor
        for inp in inputs:
            if inp not in self.slice_meta:
                runs.append([None, 0, 0, [inp]])
                continue
            src, start, end = self.slice_meta[inp]
            if runs and runs[-1][0] == src and runs[-1][2] == start:
                runs[-1][2] = end
                runs[-1][3].append(inp)
            else:
                runs.append([src, start, end, [inp]])
        return runs

    def _coalesced_inputs(self, n):
        c_ins = []
        for idx, (src, start, end, members) in enumerate(self._adjacent_runs(n.input)):
            if len(members) == 1:
                c_ins.append(members[0])
            elif start == 0 and end == self.slots[src].C:
                c_ins.append(src)
            else:
                name = f"__coal_{n.output[0]}_{idx}"
                self._make_slice(name, src, start, end)
                c_ins.append(name)
        return c_ins

    def concat(self, n):
        c_ins = self._coalesced_inputs(n)
        li, off = [], 0
        for inp in c_ins:
            c = self.slots[inp]
            li += [(x + off if x >= 0 else -1) for x in c.li]
            off += c.C
        level = self.slots[c_ins[0]].level
        self.slots[n.output[0]] = Slot(n.output[0], level, off, li)
        self.eff_inputs[n.output[0]] = c_ins

    def _slice_part(self, n):
        start, end = _slice_bounds(n, self.init)
        dim = self.slots[n.input[0]].C
        # ONNX semantics: negative bounds count from the end, oversize
        # bounds (INT64_MAX = "to the end") clamp to the channel count.
        start = min(max(start + dim if start < 0 else start, 0), dim)
        end = min(max(end + dim if end < 0 else end, 0), dim)
        if not 0 <= start < end <= dim:
            raise PlanError(
                f"Slice {n.name}: empty or inverted channel range "
                f"[{start}:{end}] of {dim} channels"
            )
        return [(n.output[0], start, end)]

    def _split_parts(self, n):
        sizes_name = n.input[1] if len(n.input) > 1 else ""
        if sizes_name and sizes_name in self.init:
            sizes = [int(v) for v in self.init[sizes_name]]
        elif _attr(n, "split") is not None:
            sizes = [int(v) for v in _attr(n, "split")]  # opset <= 12
        elif sizes_name:
            # A sizes tensor was supplied but is not a constant: its
            # values define the split, so the equal form must NOT be
            # inferred (that would silently mis-plan dynamic splits).
            # An empty name is ONNX's "omitted optional input".
            raise PlanError(
                f"Split {n.name}: sizes input must be a constant "
                "initializer to be planned")
        else:
            sizes = _equal_split_sizes(n, self.slots[n.input[0]].C,
                                       self.opset)
        acc = 0
        parts = []
        for o, size in zip(n.output, sizes):
            parts.append((o, acc, acc + size))
            acc += size
        return parts

    def views(self, n):
        parts = self._slice_part(n) if n.op_type == "Slice" else self._split_parts(n)
        for out, start, end in parts:
            self._make_slice(out, n.input[0], start, end)

    def _fuses_into_stride2(self, out):
        cons = self.consumers.get(out, [])
        return (
            len(cons) == 1
            and cons[0].op_type == "Conv"
            and list(_attr(cons[0], "strides", [1, 1])) == [2, 2]
        )

    def pool(self, n):
        src = self.slots[n.input[0]]
        out = n.output[0]
        if n.op_type == "MaxPool" and _has_dup_channels(src):
            raise PlanError(f"MaxPool {n.name}: cannot follow Add/Sum directly on NPU")
        if n.op_type == "AveragePool" and self._fuses_into_stride2(out):
            self.fused_avg.add(out)
            self.make(out, src.C, src.level)
        else:
            self.make(out, src.C, _level_of(self.shapes, out))

    def run(self, nodes):
        handlers = {
            "Conv": self.conv,
            "Add": self.add,
            "Sum": self.add,
            "Concat": self.concat,
            "Slice": self.views,
            "Split": self.views,
            "AveragePool": self.pool,
            "MaxPool": self.pool,
            "Resize": self.pool,
        }
        for n in nodes:
            handler = handlers.get(n.op_type)
            if handler is not None:
                handler(n)


class _Placement:
    """Step 2: concat / Add / Sum children live in the parent's region."""

    def __init__(self, maps):
        self.slots, self.eff_inputs = maps.slots, maps.eff_inputs
        self.assign = {}  # tensor -> (root region tensor, c0)
        self.root_claims = {}  # root -> list of (lo, hi, owner_tensor)
        self.copies = []
        self.copy_ops = {}  # parent_out -> list of (src_tensor, copy_slot_name)

    def _overlaps_other(self, root, lo, hi, owner):
        return any(
            who != owner and lo < b and a < hi
            for a, b, who in self.root_claims.get(root, ())
        )

    def _claim(self, root, lo, width, owner):
        self.root_claims.setdefault(root, []).append((lo, lo + width, owner))

    def _try_alias(self, root, target, pos):
        """Place `target` at (root, pos) if nothing else needs that range."""
        width = len(self.slots[target].li)
        if pos < 0:
            return False
        if target in self.assign:
            return self.assign[target] == (root, pos)
        is_parent = target in self.eff_inputs
        if not is_parent and self._overlaps_other(root, pos, pos + width, target):
            return False
        self.assign[target] = (root, pos)
        if not is_parent:
            self._claim(root, pos, width, target)
        return True

    def _copy(self, out, idx, inp, root, pos):
        s = self.slots[inp]
        name = f"__copy_{out}_{idx}"
        li = list(range(s.C)) + [-1] * (up32(s.C) - s.C)
        self.slots[name] = Slot(name, s.level, s.C, li)
        self.assign[name] = (root, pos)
        self._claim(root, pos, len(li), name)
        self.copies.append((inp, name))
        self.copy_ops.setdefault(out, []).append((inp, name))
        return name

    def _place_parent(self, out):
        root, base = self.assign.get(out, (out, 0))
        self.assign.setdefault(out, (root, base))
        c = 0
        new_inputs = []
        for idx, inp in enumerate(self.eff_inputs[out]):
            s = self.slots[inp]
            target, c_t = inp, c
            if s.region.startswith(_VIEW):
                target, c_t = s.region[len(_VIEW):], c - s.c0
            if self._try_alias(root, target, base + c_t):
                new_inputs.append(inp)
            else:
                new_inputs.append(self._copy(out, idx, inp, root, base + c))
            c += len(s.li)
        self.eff_inputs[out] = new_inputs

    def run(self, nodes):
        parents = [n for n in nodes if n.op_type in ("Concat", "Add", "Sum")]
        for n in reversed(parents):
            self._place_parent(n.output[0])


def _resolve_slot_regions(slots, assign):
    """Give every slot its (region, c0); views follow their source."""
    for t, s in slots.items():
        if not s.region.startswith(_VIEW):
            s.region, s.c0 = assign.get(t, (t, 0))
    for s in slots.values():
        if s.region.startswith(_VIEW):
            src = slots[s.region[len(_VIEW):]]
            s.region, s.c0 = src.region, src.c0 + s.c0


def _build_regions(slots, assign, inp_name):
    """Step 3: one region per root tensor, with its pitch and level."""
    _resolve_slot_regions(slots, assign)
    regions = {}
    for t, s in slots.items():
        if t == inp_name:
            continue
        r = regions.setdefault(s.region, {"level": s.level, "pitch": 0, "members": []})
        root_width = up32(len(slots[s.region].li)) if s.region in slots else 0
        r["pitch"] = max(r["pitch"], s.c0 + len(s.li), root_width)
        r["members"].append(t)
    for rid, r in regions.items():
        r["level"] = slots[rid].level if rid in slots else r["level"]
    return regions


def _place_regions(regions, fused_avg, m):
    """Step 4: region bases in the arena. Returns the first free element."""
    base = 0
    for rid, r in regions.items():
        if rid in fused_avg:
            r["skip"] = True  # AveragePool folded into host parity-plane split
            continue
        r["pix"] = plan.pix_count(r["level"], LAY, m)
        r["base"] = base
        base += r["pix"] * r["pitch"]
    return base


@dataclass
class _ConvInput:
    """Where a layer reads its activations."""

    level: int
    li: list
    base: int
    pitch: int
    c0: int = 0
    second_base: int = 0


class _Emitter:
    """Step 5: layers, parity planes, host passes and their order."""

    def __init__(self, nodes, init, shapes, maps, placement, regions, base, m):
        self.init, self.shapes, self.maps = init, shapes, maps
        self.placement, self.regions = placement, regions
        self.base, self.m = base, m
        self.layers, self.steps, self.planes = [], [], {}
        self.w_off = 0
        self.prod = {o: n for n in nodes for o in n.output}
        self.first_conv = True
        self.layer0 = None
        self.inp_name = None
        self.inp_size = 0
        self._im2col_info = None
        self._prepared_conv = {}

    def _host(self, kind, src, dst, info):
        self.steps.append(("host", HostPass(kind, src, dst, info)))

    def _planes_from_image(self, n):
        li = [0, 1, 2] + [-1] * 29
        size = self.inp_size
        pix = plan.plane_pix(size, self.m)
        info = {
            "E": self.base, "O": self.base + pix * 32, "pitch": 32, "pix": pix,
            "src": self.inp_name, "avg": False, "level": size, "src_level": size,
        }
        self.planes[n.name] = info
        self.base += 2 * pix * 32
        self._host("planes_img", self.inp_name, n.name, info)
        return _ConvInput(size, li, info["E"], 32, 0, info["O"])

    def _planes_from_tensor(self, n):
        t_in = n.input[0]
        avg = t_in in self.maps.fused_avg
        src_t = self.prod[t_in].input[0] if avg else t_in
        isl = self.maps.slots[src_t]
        li = isl.li
        size = isl.level
        even = size + 1 if size % 2 else size
        pix = plan.plane_pix(even, self.m)
        info = {
            "E": self.base, "O": self.base + pix * len(li), "pitch": len(li),
            "pix": pix, "src": src_t, "avg": avg, "level": even, "src_level": size,
        }
        self.planes[n.name] = info
        self.base += 2 * pix * len(li)
        self._host("planes_avg" if avg else "planes", src_t, n.name, info)
        return _ConvInput(even, li, info["E"], len(li), 0, info["O"])

    def _direct_input(self, n):
        isl = self.maps.slots[n.input[0]]
        region = self.regions[isl.region]
        return _ConvInput(isl.level, isl.li, region["base"], region["pitch"], isl.c0)

    def _conv_input(self, n, kind):
        from_image = n.input[0] == self.inp_name
        if from_image and kind != "s":
            raise PlanError(
                f"Conv {n.name}: only stride-2 convolutions may read the image"
            )
        if kind != "s":
            return self._direct_input(n)
        if from_image:
            return self._planes_from_image(n)
        return self._planes_from_tensor(n)

    def _im2col_from_image(self, n, wd):
        out_size = self.inp_size // 2
        info = self._im2col_info
        if info is None:
            pix = plan.pix_count(out_size, LAY, self.m)
            g_shr = plan.geo(out_size, LAY)
            info = {
                "base": self.base,
                "o": g_shr["O"],
                "wp": g_shr["Wp"],
                "pitch": 32,
                "pix": pix,
                "src": self.inp_name,
                "level": out_size,
                "src_level": self.inp_size,
            }
            self._im2col_info = info
            self.base += pix * 32
            self._host("im2col_img", self.inp_name, n.name, info)
        self.planes[n.name] = info
        li = list(range(27)) + [-1] * 5
        sw = np.zeros((wd.shape[0], 32, 1, 1), np.float32)
        sw[:, :27] = wd.transpose(0, 2, 3, 1).reshape(wd.shape[0], 27, 1, 1)
        return _ConvInput(out_size, li, info["base"], 32), sw

    def _conv_kind(self, n, kernel):
        if kernel == 1:
            return "p"
        stride = list(_attr(n, "strides", [1, 1]))
        return "s" if stride == [2, 2] else "t"

    def _prepare_conv(self, n):
        w, b = self.init[n.input[1]], self.init[n.input[2]]
        out = self.maps.silu.get(n.output[0], n.output[0])
        mode = 1 if n.output[0] in self.maps.silu else 0
        if n.input[0] == self.inp_name and self.first_conv:
            self.layer0 = {"node": n.name, "w": w, "b": b, "out": out}
        self.first_conv = False
        kind = self._conv_kind(n, w.shape[2])
        wd = _dense(w, _attr(n, "group", 1))
        if kind == "s" and n.input[0] == self.inp_name and wd.shape[1] == 3:
            src, sw = self._im2col_from_image(n, wd)
            kind = "p"
        else:
            src = self._conv_input(n, kind)
            sw = stored_weights(wd, src.li)
        return kind, src, sw, out, mode, w.shape[0], b

    def conv(self, n, prepared=None):
        kind, src, sw, out, mode, c_out, b = (
            prepared if prepared is not None else self._prepare_conv(n)
        )
        osl = self.maps.slots[out]
        region = self.regions[osl.region]
        spec = plan.LayerSpec(
            kind, src.level, len(src.li), up32(c_out), mode, 1,
            src.base, src.pitch, src.c0,
            region["base"], region["pitch"], osl.c0,
            self.w_off, c_out, LAY, src.second_base,
        )
        self.w_off += (spec.K + 32) * spec.N
        self.layers.append(Layer(n.name, spec, sw, b, out, 0, 0))
        self.steps.append(("layer", len(self.layers) - 1))

    def copies(self, n):
        for src, dst in self.placement.copy_ops.get(n.output[0], ()):
            self._host("copy", src, dst, {})

    def avgpool(self, n):
        if n.output[0] not in self.maps.fused_avg:
            self._host("avgpool", n.input[0], n.output[0], {})

    def maxpool(self, n):
        info = {
            "k": int(_attr(n, "kernel_shape", [5, 5])[0]),
            "stride": int(_attr(n, "strides", [1, 1])[0]),
            "pad": int(_attr(n, "pads", [2, 2, 2, 2])[0]),
        }
        self._host("maxpool", n.input[0], n.output[0], info)

    def resize(self, n):
        scale = _resize_scale(n, self.init, self.shapes, n.name or n.output[0])
        self._host("resize", n.input[0], n.output[0], {"scale": scale})

    def _node_role(self, n, npu_convs):
        op = n.op_type
        if op == "Conv" and id(n) in npu_convs:
            kind = self._conv_kind(n, self.init[n.input[1]].shape[2])
            return "s_conv" if kind == "s" else "npu_conv"
        if op in ("Resize", "MaxPool"):
            return "host"
        if op == "AveragePool":
            return "zero" if n.output[0] in self.maps.fused_avg else "host"
        if op in ("Concat", "Add", "Sum"):
            has_copy = bool(self.placement.copy_ops.get(n.output[0]))
            return "host" if has_copy else "zero"
        return "zero"

    def _node_deps(self, nodes):
        prod_idx = {}
        for idx, n in enumerate(nodes):
            for o in n.output:
                if o:
                    prod_idx[o] = idx
            if n.op_type == "Conv" and n.output[0] in self.maps.silu:
                prod_idx[self.maps.silu[n.output[0]]] = idx
        deps = []
        for n in nodes:
            d = {prod_idx[t] for t in n.input if t in prod_idx}
            if n.op_type in ("Concat", "Add", "Sum"):
                for src, _dst in self.placement.copy_ops.get(n.output[0], ()):
                    if src in prod_idx:
                        d.add(prod_idx[src])
            deps.append(d)
        return deps

    def _emit_host_node(self, n):
        op = n.op_type
        if op in ("Concat", "Add", "Sum"):
            self.copies(n)
        elif op == "AveragePool":
            self.avgpool(n)
        elif op == "MaxPool":
            self.maxpool(n)
        elif op == "Resize":
            self.resize(n)

    def _npu_wave(self, nodes, roles, deps, done):
        while True:
            ready = [
                i for i in range(len(nodes))
                if i not in done and deps[i].issubset(done)
                and (
                    roles[i] in ("zero", "npu_conv")
                    or (roles[i] == "s_conv" and i in self._prepared_conv)
                )
            ]
            if not ready:
                return
            for i in ready:
                if roles[i] != "zero":
                    self.conv(nodes[i], self._prepared_conv.pop(i, None))
                done.add(i)

    def _host_wave(self, nodes, roles, deps, done):
        while True:
            ready = [
                i for i in range(len(nodes))
                if i not in done and deps[i].issubset(done)
                and (
                    roles[i] in ("zero", "host")
                    or (roles[i] == "s_conv" and i not in self._prepared_conv)
                )
            ]
            if not ready:
                return
            for i in ready:
                if roles[i] == "host":
                    self._emit_host_node(nodes[i])
                    done.add(i)
                elif roles[i] == "s_conv":
                    self._prepared_conv[i] = self._prepare_conv(nodes[i])
                else:
                    done.add(i)

    def run(self, nodes):
        npu_convs = {id(c) for c in self.maps.npu_convs}
        roles = [self._node_role(n, npu_convs) for n in nodes]
        deps = self._node_deps(nodes)
        done = set()
        while len(done) < len(nodes):
            before = len(done)
            self._npu_wave(nodes, roles, deps, done)
            self._host_wave(nodes, roles, deps, done)
            if len(done) == before and not self._prepared_conv:
                raise PlanError("cyclic dependency while scheduling nodes")


def _segments(steps):
    """Runs of consecutive layers, separated by host passes."""
    segs, cur = [], []
    for kind, value in steps:
        if kind == "layer":
            cur.append(value)
        elif cur and kind in ("host", "special"):
            segs.append((cur[0], cur[-1] + 1))
            cur = []
    if cur:
        segs.append((cur[0], cur[-1] + 1))
    return segs


def build(model, m=DEFAULT_TILE_M):
    g, init, shapes, silu, skip = _graph(model)
    head_nodes, head_boundary, reachable = _split_head(g, init)
    nodes = [
        n
        for idx, n in enumerate(g.node)
        if idx in reachable and idx not in skip and idx not in head_nodes
    ]
    inp_name, inp_size = validate(model, nodes, init, shapes)

    maps = _ChannelMaps(nodes, init, shapes, silu, head_boundary,
                        _opset_version(model))
    maps.make(inp_name, 3, inp_size)
    maps.run(nodes)
    placement = _Placement(maps)
    placement.run(nodes)
    regions = _build_regions(maps.slots, placement.assign, inp_name)
    base = _place_regions(regions, maps.fused_avg, m)

    emit = _Emitter(nodes, init, shapes, maps, placement, regions, base, m)
    emit.inp_name, emit.inp_size = inp_name, inp_size
    emit.run(nodes)

    result = ModelPlan()
    result.input_name = inp_name
    result.input_size = inp_size
    result.output_name = g.output[0].name
    result.slots = maps.slots
    result.head_tensors = maps.head_tensors
    result.copies = placement.copies
    result.assign = placement.assign
    result.regions = regions
    if emit.layer0 is not None:
        result.layer0 = emit.layer0
    result.layers, result.steps, result.planes = emit.layers, emit.steps, emit.planes
    result.sink = emit.base
    result.sink_size = 0
    result.act_elems = emit.base
    result.w_weights_elems = emit.w_off
    result.a_elems = 4096
    result.m = m
    result.segments = _segments(emit.steps)
    result.w_elems = emit.w_off + plan.seg_header_elems(result.segments)
    return result


def table(mp):
    return plan.table_str([layer.spec for layer in mp.layers])


def _check_region(mp, rid, slots):
    """Slots sharing a region may overlap only as views or read-only padding."""
    errs = []
    pitch = mp.regions[rid]["pitch"]
    slots = sorted(slots)
    for (_a0, a1, ta), (b0, b1, tb) in zip(slots, slots[1:]):
        if (
            b0 < a1
            and not _is_view(mp, ta, tb)
            and not _disjoint_readonly_views(mp, ta, tb)
        ):
            errs.append(
                f"region {rid}: slots {ta} [{_a0},{a1}) and {tb} [{b0},{b1}) overlap"
            )
    if slots[-1][1] > pitch:
        errs.append(f"region {rid}: slot exceeds pitch {pitch}")
    return errs


def check(mp):
    """Static, hardware-free checks of the whole plan. Returns error strings."""
    errs = []
    for i, layer in enumerate(mp.layers):
        for e in plan.check_layer(
            layer.spec, mp.m, mp.a_elems, mp.w_elems, mp.act_elems
        ):
            errs.append(f"layer {i} ({layer.node}): {e}")
        if layer.spec.out_c0 + up32(layer.spec.Nreal) > layer.spec.out_P:
            errs.append(f"layer {i}: drained span exceeds pitch")
    by_region = {}
    for t, s in mp.slots.items():
        if t == getattr(mp, "input_name", "images"):
            continue
        by_region.setdefault(s.region, []).append((s.c0, s.c0 + len(s.li), t))
    for rid, slots in by_region.items():
        if rid in mp.regions and not mp.regions[rid].get("skip"):
            errs.extend(_check_region(mp, rid, slots))
    return errs


def _written_tensors(mp):
    w = {layer.out_tensor for layer in mp.layers}
    for st in mp.steps:
        if st[0] == "host":
            w.add(st[1].dst)
    return w


def _disjoint_readonly_views(mp, ta, tb):
    """Two never-written slots whose live channels are disjoint may share padding.

    Unaligned Slice/Split outputs are 32-aligned windows with -1 (zero-weight)
    padding; neighbouring windows overlap in that padding only.
    """
    written = _written_tensors(mp)
    if ta in written or tb in written:
        return False

    def live(t):
        s = mp.slots[t]
        return {s.c0 + k for k, ch in enumerate(s.li) if ch >= 0}

    return not (live(ta) & live(tb))


def _is_view(mp, ta, tb):
    """True if one slot is an identical or nested range inside the other."""
    sa, sb = mp.slots[ta], mp.slots[tb]
    return sa.region == sb.region and (
        (sa.c0 <= sb.c0 and sb.c0 + len(sb.li) <= sa.c0 + len(sa.li))
        or (sb.c0 <= sa.c0 and sa.c0 + len(sa.li) <= sb.c0 + len(sb.li))
    )


def generator_args(mp):
    return {
        "layers": table(mp),
        "segments": ",".join(f"{a}:{b}" for a, b in mp.segments),
        "a_elems": mp.a_elems,
        "w_elems": mp.w_elems,
        "act_elems": mp.act_elems,
        "sink": mp.sink,
    }


def weights_blob(mp):
    parts = [
        plan.pack_weights_grouped(layer.spec, layer.w, layer.b, mp.m)
        for layer in mp.layers
    ]
    base_w = sum((layer.spec.K + 32) * layer.spec.N for layer in mp.layers)
    hdr_u16, _ = plan.pack_seg_headers(
        [layer.spec for layer in mp.layers], mp.segments, mp.m, base_w_elems=base_w
    )
    parts.append(hdr_u16)
    return np.concatenate(parts)


if __name__ == "__main__":
    import onnx

    model_plan = build(normalize(onnx.load(sys.argv[1])), DEFAULT_TILE_M)
    errs = check(model_plan)
    assert not errs, errs[:5]
    a = generator_args(model_plan)
    print(a["layers"], a["a_elems"], a["w_elems"], a["act_elems"], a["sink"])
