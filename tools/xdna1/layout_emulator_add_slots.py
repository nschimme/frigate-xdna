"""Whole-model emulator of the planned NPU1 data layout (numpy, CPU only).

Every op uses only the mechanism planned for the NPU:
  * feature maps are flat (pixels x C) arrays: zero-bordered, Wp = W + 2, guard pixels around;
  * conv (stride 1) = GEMM over output rows r = 0..M_pad-1 with flat tap offsets (dy-1)*Wp + (dx-1);
    fp32 accumulation, + bias, SiLU, bf16 rounding, then border/garbage/spill re-zeroing (NEW mechanism);
  * stride-2 conv = parity planes (even rows E, odd rows O, shifted by one row) built by a per-row pass (NEW),
    flat taps at 2r / 2r + Wp_in, output with shared border Wo+1, then a per-row re-layout pass (NEW);
  * AveragePool 2x2 s1 = 4 flat taps (core mode, NEW); MaxPool 5x5 = window max over valid pixels (NEW: needs
    -inf borders or masks); nearest Resize = per-row duplication pass (NEW); Concat/Slice/Split = channel slots.
The CPU head (reshape, DFL softmax, decode) runs from the six head-conv outputs in float via ORT.
Prints, per mechanism, how many layers used it and the max relative error vs ORT fp32 per layer.
"""
import collections
import glob
import os
import sys

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper, shape_inference

sys.path.insert(0, os.environ.get("DETECTOR_DIR", "."))   # the apple-silicon-detector `detector/` directory (model_util), research script only
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from model_util import post_process_yolo  # noqa: E402

MODEL = os.environ.get("MODEL", "/model/yolov9-s-v22-best_320.onnx")
IMGS = sorted(glob.glob(os.path.join(os.environ.get("IMAGES", "/images"), "*.jpg")))
NIMG = int(os.environ.get("NIMG", "3"))
BLK = 256  # m=64 * 4 rows


FP32 = bool(os.environ.get("FP32"))   # identity "bf16": isolates index math from rounding drift


def bf16(a):
    a = np.ascontiguousarray(a, dtype=np.float32)
    if FP32:
        return a
    u = a.view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).view(np.float32)


class FM:
    """Feature map in the standard zero-bordered layout (Wp = W + 2)."""

    def __init__(self, H, W, C, buf=None):
        self.H, self.W, self.C = H, W, C
        self.Wp = W + 2
        self.G = self.Wp + 2                      # front guard pixels
        self.O = self.G + self.Wp + 1             # flat index of data pixel (0, 0)
        self.N = self.G + (H + 2) * self.Wp + 3 * self.Wp + BLK + 8
        self.buf = np.zeros((self.N, C), np.float32) if buf is None else buf
        self.li = np.arange(C)          # logical channel of each stored channel (a sum x+y is stored as [x | y])
        self.Clog = C

    def data_idx(self):
        y, x = np.meshgrid(np.arange(self.H), np.arange(self.W), indexing="ij")
        return (self.O + y * self.Wp + x).reshape(-1)

    def mask(self):
        m = np.zeros(self.N, bool)
        m[self.data_idx()] = True
        return m

    @staticmethod
    def from_nchw(x):
        _, C, H, W = x.shape
        fm = FM(H, W, C)
        fm.buf[fm.data_idx()] = x[0].transpose(1, 2, 0).reshape(-1, C)
        return fm

    def to_nchw(self):
        return self.buf[self.data_idx()].reshape(self.H, self.W, self.C).transpose(2, 0, 1)[None].copy()

    def like(self, C):
        return FM(self.H, self.W, C)


USED = collections.Counter()
ERR = {}
SILU_MODE = os.environ.get("SILU", "exact")   # "npu": x * sigma_table[bf16(x/2)] measured on NPU1 (getTanhBf16 path)
_T = np.load(os.path.join(_HERE, "silu_sigtable.npy")) if SILU_MODE == "npu" else None
_H = np.load(os.path.join(_HERE, "silu_sigtable_have.npy")) if SILU_MODE == "npu" else None


def silu_fn(a):
    if SILU_MODE != "npu":
        return a * (0.5 * (1.0 + np.tanh(0.5 * a)))
    a = np.ascontiguousarray(a, np.float32)
    cell = (bf16_round(0.5 * a).view(np.uint32) >> 16).astype(np.int64)
    out = np.where(_H[cell], a * _T[cell], a * (0.5 * (1.0 + np.tanh(0.5 * a))))   # outside the measured range: exact
    return out.astype(np.float32)


def bf16_round(a):
    a = np.ascontiguousarray(a, dtype=np.float32)
    u = a.view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).view(np.float32)
PLAN = {}      # tensor -> (region_id, c0, Ctot); region_id = name of the tensor that owns the region
REGIONS = {}   # region_id -> dict(off, N, Ctot, H, W)
ARENA = None
NEXT = [None]  # name of the tensor the next op output is allocated for
TABLE = []
COPIES = collections.Counter()


STORED = {}


def compute_stored(g, shapes):
    for n in g.node:
        if n.op_type in ('Concat', 'Add') and '/model.29/' not in n.name:
            STORED[n.output[0]] = sum(STORED.get(t, shapes[t][1]) for t in n.input)


def plan_slots(g, shapes):
    """Assign channel slots: concat inputs live inside the concat output's region; slice sources inherit."""
    prod = {o: n for n in g.node for o in n.output}
    plan = {}
    concats = [n for n in g.node if n.op_type in ("Concat", "Add") and "/model.29/" not in n.name]
    for n in reversed(concats):                       # outputs first, so nested concats resolve
        out = n.output[0]
        R, base = plan.get(out, (out, 0))[:2]
        plan.setdefault(out, (R, base))
        c = 0
        for t in n.input:
            C = STORED.get(t, shapes[t][1])
            p = prod.get(t)
            target, c_t = t, c
            if p is not None and p.op_type in ("Slice", "Split"):  # the slice source owns the slot (slices are views)
                src = p.input[0]
                start = 0
                if p.op_type == "Slice":
                    start = int(INIT[p.input[1]][0])
                else:
                    sizes = [int(v) for v in INIT[p.input[1]]]
                    start = sum(sizes[:list(p.output).index(t)])
                target, c_t = src, c - start
            if target in plan and plan[target][:2] != (R, base + c_t):
                COPIES[f"concat input {t} already slotted elsewhere"] += 1   # needs an explicit copy
            else:
                plan[target] = (R, base + c_t)
            c += C
    return plan


PADN = os.environ.get("PADN", "0") not in ("", "0")                 # drain N padded to 128 columns (4 shim columns x n=32)
TILE = os.environ.get("TILEDRAIN", "0") not in ("", "0")           # drain only the real 32-wide tiles (pad-only tiles skipped)
OVERFLOW = collections.Counter()


def width_for(C):
    if TILE:
        return -(-C // 32) * 32
    return -(-C // 128) * 128 if PADN else C


def pad_cols(acc, width):
    if acc.shape[1] == width:
        return acc
    out = np.zeros((acc.shape[0], width), np.float32)
    out[:, :acc.shape[1]] = acc[:, :width]
    return out


DRAIN = os.environ.get("DRAIN", "tile")      # "tile": every conv drains round_up(C, 32) columns at the region pitch; "none": exactly C
PITCH = {}                                    # region -> pixel pitch (elements), computed from the slot plan
WRITTEN = {}                                  # region -> bool per column: real channels already produced this frame
VIOL = collections.Counter()


def up32(c):
    return -(-c // 32) * 32


def drain_w(C):
    return up32(C) if DRAIN == "tile" else C


def strided(base, N, width, P):
    return np.lib.stride_tricks.as_strided(ARENA[base:], shape=(N, width), strides=(P * 4, 4))


def new_fm(H, W, C, width=None):
    """Allocate (or view) the output FM for the tensor named in NEXT[0]."""
    name = NEXT[0]
    fm = FM(H, W, C, buf=np.zeros((1, 1), np.float32))   # shape only; buf replaced below
    slot = PLAN.get(name)
    R_ = slot[0] if slot is not None else name
    c0 = slot[1] if slot is not None else 0
    if R_ not in REGIONS:
        Ctot = STORED.get(R_, SHAPES[R_][1]) if R_ in SHAPES else C
        P = PITCH.get(R_, up32(Ctot))
        n_pix = FM(H, W, 1).N
        off = REGIONS.setdefault("_next", {"v": 0})["v"]
        REGIONS["_next"]["v"] = off + n_pix * P
        REGIONS[R_] = dict(off=off, N=n_pix, Ctot=Ctot, P=P, H=H, W=W)
        WRITTEN[R_] = np.zeros(P, bool)
    reg = REGIONS[R_]
    P = reg["P"]
    fm.pitch, fm.region, fm.c0 = P, R_, c0
    fm.buf = strided(reg["off"] + c0, reg["N"], C, P)                    # what readers see: C real channels
    wd = drain_w(C) if width is None else width
    fm.wbuf = strided(reg["off"] + c0, reg["N"], wd, P)                  # what the drain writes: tile-granular, flat
    fm.wd = wd
    if c0 + wd > P:
        OVERFLOW[name] += 1                                              # past the pixel pitch: lands in the next pixel
    TABLE.append(dict(tensor=name, H=H, W=W, C=C, Wp=fm.Wp, region=R_, region_off=reg["off"], c0=c0, pixel_pitch=P,
                      drain_width=wd, pixels=fm.N, guard_front=fm.G, origin=fm.O))
    return fm


def drained(out, q0, M, vals):
    """Write the drain (all wd columns, pad channels zero) through the flat view and check the clobber invariant."""
    wd, C = out.wd, out.C
    if out.wbuf.shape[1] != vals.shape[1]:
        vals = pad_cols(vals, out.wbuf.shape[1])
    ws = WRITTEN[out.region]
    lo, hi = out.c0 + C, out.c0 + wd
    if hi > lo and ws[lo:min(hi, out.pitch)].any():
        VIOL["padded drain clobbers an already-written slot: " + out.region] += 1
    out.wbuf[q0:q0 + M] = vals
    ws[out.c0:out.c0 + C] = True


def conv_s1(fm, w, b, silu, groups):
    """3x3 / 1x1 stride-1 conv via flat taps over M_pad output rows (r = 0 is data pixel (0, -1))."""
    Cout, Cg, kh, kw = w.shape
    if groups > 1:  # dense block-diagonal weights
        dense = np.zeros((Cout, Cg * groups, kh, kw), np.float32)
        og = Cout // groups
        for g in range(groups):
            dense[g * og:(g + 1) * og, g * Cg:(g + 1) * Cg] = w[g * og:(g + 1) * og]
        w = dense
    w = w[:, fm.li]                   # duplicated weight rows for stored sum terms
    Wp = fm.Wp
    M = -(-fm.H * Wp // BLK) * BLK
    q0 = fm.O - 1
    acc = np.zeros((M, Cout), np.float32)
    for dy in range(kh):
        for dx in range(kw):
            off = (dy - kh // 2) * Wp + (dx - kw // 2)
            acc += fm.buf[q0 + off:q0 + off + M] @ bf16(w[:, :, dy, dx]).T
    acc += b[None, :]
    if silu:
        acc = silu_fn(acc)
    out = new_fm(fm.H, fm.W, Cout)
    drained(out, q0, M, bf16(acc))
    out.buf *= out.mask()[:, None]            # NEW: border / garbage / spill re-zeroing (real channels)
    USED[f"conv{kh}x{kw}s1" + ("g" if groups > 1 else "")] += 1
    return out


def planes(fm):
    """Per-row pass (NEW): split a std map into parity planes E (rows 2k) and O' (rows 2k-1, O'[0] = top border)."""
    Wp, H = fm.Wp, fm.H
    E = np.zeros(((H // 2 + 2) * Wp + 4, fm.C), np.float32)
    Op = np.zeros(((H // 2 + 2) * Wp + 4, fm.C), np.float32)
    for y in range(-1, H + 1):  # padded rows incl. top/bottom borders
        start = fm.O + y * Wp - 1                  # left border pixel of data row y
        row = fm.buf[start:start + Wp] if 0 <= y < H else np.zeros((Wp, fm.C), np.float32)
        if y >= 0 and y % 2 == 0:
            E[(y // 2) * Wp:(y // 2) * Wp + Wp] = row
        elif y % 2 == 1:
            Op[((y + 1) // 2) * Wp:((y + 1) // 2) * Wp + Wp] = row   # O'[k'] = row 2k'-1
        elif y == -1:
            pass                                    # O'[0] = top border row = zeros
    return E, Op


def conv_s2(fm, w, b, silu):
    """3x3 stride-2, pad 1, even W: three flat-tap fills from the parity planes; output has shared border Wo + 1."""
    w = w[:, fm.li]
    Cout = w.shape[0]
    Wp, Ho, Wo = fm.Wp, fm.H // 2, fm.W // 2
    Wo1 = Wo + 1
    assert Wp == 2 * Wo1
    E, Op = planes(fm)
    M = Ho * Wo1
    acc = np.zeros((M, Cout), np.float32)
    r = np.arange(M)
    for dy in range(3):
        src, base = (Op, 0) if dy == 0 else ((E, 0) if dy == 1 else (Op, Wp))
        for dx in range(3):
            acc += src[2 * r + base + dx] @ bf16(w[:, :, dy, dx]).T
    acc += b[None, :]
    if silu:
        acc = silu_fn(acc)
    acc = bf16(acc)
    # per-row re-layout pass (NEW): shared-border rows (Wo data + 1 border) -> std layout (Wo + 2)
    out = new_fm(Ho, Wo, Cout)
    for i in range(Ho):  # per-row re-layout pass writes real channels only
        out.buf[out.O + i * out.Wp: out.O + i * out.Wp + Wo] = acc[i * Wo1:i * Wo1 + Wo]
    WRITTEN[out.region][out.c0:out.c0 + Cout] = True
    USED["conv3x3s2 (parity planes + 2 per-row passes)"] += 1
    return out


def avgpool2(fm):
    """2x2 stride 1: 4 flat taps; valid positions (y, x) < (H-1, W-1); the last row/col becomes the pad (zero)."""
    Wp = fm.Wp
    M = -(-fm.H * Wp // BLK) * BLK
    q0 = fm.O - 1
    a = sum(fm.buf[q0 + o:q0 + o + M] for o in (0, 1, Wp, Wp + 1)) * np.float32(0.25)
    out = new_fm(fm.H, fm.W, fm.C)
    out.li = fm.li.copy(); out.Clog = fm.Clog
    out.buf[q0:q0 + M] = bf16(a)
    m = out.mask().copy()
    d = out.data_idx().reshape(fm.H, fm.W)
    m[d[-1, :]] = False
    m[d[:, -1]] = False
    out.buf *= m[:, None]
    USED["avgpool2x2 (4 flat taps, core mode)"] += 1
    return out


def maxpool5(fm):
    """5x5 stride 1 pad 2, window max over valid pixels only (pad = -inf): needs -inf borders or position masks."""
    x = fm.to_nchw()[0].transpose(1, 2, 0)
    p = np.full((fm.H + 4, fm.W + 4, fm.C), -np.inf, np.float32)
    p[2:-2, 2:-2] = x
    out = np.full_like(x, -np.inf)
    for u in range(5):
        for v in range(5):
            out = np.maximum(out, p[u:u + fm.H, v:v + fm.W])
    r = new_fm(fm.H, fm.W, fm.C)
    r.li = fm.li.copy(); r.Clog = fm.Clog
    r.buf[r.data_idx()] = out.reshape(-1, fm.C)
    USED["maxpool5x5 (valid-window max; needs -inf pad)"] += 1
    return r


def resize2(fm):
    """Nearest x2 (asymmetric, floor): per-row pass duplicating pixels (NEW)."""
    out = new_fm(fm.H * 2, fm.W * 2, fm.C)
    out.li = fm.li.copy(); out.Clog = fm.Clog
    for y in range(fm.H):
        src = fm.buf[fm.O + y * fm.Wp: fm.O + y * fm.Wp + fm.W]
        row = np.repeat(src, 2, axis=0)
        for a in (0, 1):
            s = out.O + (2 * y + a) * out.Wp
            out.buf[s:s + 2 * fm.W] = row
    USED["resize2x (per-row duplicate pass)"] += 1
    return out


def lslice(fm, s_, e_):
    """Slice by *logical* channel range; stored channels of a sum are not contiguous, so that case needs a copy."""
    idx = np.nonzero((fm.li >= s_) & (fm.li < e_))[0]
    if idx[-1] - idx[0] + 1 == len(idx):
        o = FM(fm.H, fm.W, len(idx), buf=fm.buf[:, idx[0]:idx[-1] + 1])
    else:
        COPIES["slice of a stored sum needs a copy"] += 1
        o = FM(fm.H, fm.W, len(idx), buf=fm.buf[:, idx].copy())
    o.li = fm.li[idx] - s_; o.Clog = e_ - s_
    return o


def silu_map(g):
    sig = {n.input[0]: n for n in g.node if n.op_type == "Sigmoid"}
    res = {}
    for n in g.node:
        if n.op_type == "Mul" and n.input[0] in sig and sig[n.input[0]].output[0] == n.input[1]:
            res[n.input[0]] = n.output[0]
        elif n.op_type == "Mul" and n.input[1] in sig and sig[n.input[1]].output[0] == n.input[0]:
            res[n.input[1]] = n.output[0]
    return res


def main():
    m = shape_inference.infer_shapes(onnx.load(MODEL))
    g = m.graph
    init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    global INIT, PLAN, REGIONS, ARENA, SHAPES
    INIT = init
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(g.value_info) + list(g.input)}
    SHAPES = shapes
    ARENA = np.zeros(int(os.environ.get('ARENA_ELEMS', 400_000_000)), np.float32)
    silu = silu_map(g)
    compute_stored(g, shapes)
    PLAN.update(plan_slots(g, shapes))
    for t, (R, c0) in PLAN.items():   # pitch per region: round_up(Ctot, 32), grown so every tile-wide drain stays inside it
        C_t = shapes[t][1] if t in shapes else 0
        C_t = STORED.get(t, C_t)
        PITCH[R] = max(PITCH.get(R, up32(STORED.get(R, shapes[R][1]))), c0 + (up32(C_t) if DRAIN == 'tile' else C_t))
    print(f'slot plan: {len(PLAN)} tensors slotted, copy fallbacks: {dict(COPIES)}')
    skip = set()
    for n in g.node:
        if n.op_type == "Sigmoid" and n.input[0] in silu:
            skip.add(n.name)
        if n.op_type == "Mul" and (n.input[0] in silu or n.input[1] in silu):
            skip.add(n.name)
    # head: stop at the non-SiLU convs of /m/model.29 (box / cls logits per level)
    head_convs = [n for n in g.node if n.op_type == "Conv" and n.output[0] not in silu
                  and not (init[n.input[1]].shape[0] == 1 and init[n.input[1]].shape[1] == 16)]
    head_tensors = [n.output[0] for n in head_convs]
    # float head subgraph for the CPU: head conv outputs -> final output
    onnx.utils.extract_model(MODEL, "/tmp/head.onnx", head_tensors, ["output"])
    so = ort.SessionOptions(); so.log_severity_level = 3
    head = ort.InferenceSession("/tmp/head.onnx", so, providers=["CPUExecutionProvider"])
    # reference session exposing every conv / SiLU output for per-layer comparison
    mref = onnx.ModelProto(); mref.CopyFrom(m)
    watch = [n.output[0] for n in g.node if n.op_type == "Conv"] + list(silu.values())
    for t in watch:
        mref.graph.output.append(helper.make_tensor_value_info(t, onnx.TensorProto.FLOAT, None))
    ref = ort.InferenceSession(mref.SerializeToString(), so, providers=["CPUExecutionProvider"])
    rnames = [o.name for o in ref.get_outputs()]
    {n.output[0]: i for i, n in enumerate(g.node)}
    tot = {"found": 0, "match": 0}
    IOUS, DS = [], []
    for p in IMGS[-NIMG:]:
        im = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        x = (cv2.resize(im, (320, 320)).astype(np.float32) / 255.0).transpose(2, 0, 1)[None].copy()
        vals = dict(zip(rnames, ref.run(None, {"images": x})))
        for _k in WRITTEN: WRITTEN[_k][:] = False
        env = {"images": FM.from_nchw(bf16(x))}
        for n in g.node:
            if n.name in skip:
                continue
            t = n.op_type
            if "/model.29/" in n.name and t in ("Add", "Concat", "Split", "Reshape", "Transpose", "Softmax", "Sub", "Div", "Mul") and "/cv" not in n.name:
                continue  # detect-head decode: CPU, fed from the head convs
            ins = [env.get(i) for i in n.input]
            if t in ("Concat", "Add") and any(v is None for v in ins):
                print("MISSING INPUT", n.op_type, n.name, [(i, env.get(i) is not None) for i in n.input]); raise SystemExit(1)
            if t == "Conv":
                a = {k.name: k for k in n.attribute}
                w = init[n.input[1]]; b = bf16(init[n.input[2]]) if len(n.input) > 2 else np.zeros(w.shape[0], np.float32)
                if w.shape[0] == 1 and w.shape[1] == 16:
                    continue
                groups = a["group"].i if "group" in a else 1
                strides = list(a["strides"].ints) if "strides" in a else [1, 1]
                has = n.output[0] in silu
                NEXT[0] = silu[n.output[0]] if has else n.output[0]
                out = conv_s2(ins[0], w, b, has) if strides == [2, 2] else conv_s1(ins[0], w, b, has, groups)
                oname = silu[n.output[0]] if has else n.output[0]
                env[oname] = out
                # per-layer check vs ORT fp32 (cumulative: our inputs are our own earlier outputs)
                rv = vals[oname]
                e = np.abs(out.to_nchw() - rv).max() / (np.abs(rv).max() + 1e-9)
                ERR[oname] = max(ERR.get(oname, 0.0), float(e))
            elif t == "Add":
                NEXT[0] = n.output[0]; o = new_fm(ins[0].H, ins[0].W, ins[0].C + ins[1].C)
                c = 0
                for i in ins:
                    want = o.buf.__array_interface__["data"][0] + c * 4
                    if i.buf.__array_interface__["data"][0] != want or i.buf.strides != o.buf.strides:
                        o.buf[:, c:c + i.C] = i.buf; COPIES["add summand copied (not slotted)"] += 1
                    c += i.C
                o.li = np.concatenate([i.li for i in ins]); o.Clog = ins[0].Clog
                env[n.output[0]] = o; USED["add as channel slots + duplicated weight rows"] += 1
            elif t == "Concat":
                NEXT[0] = n.output[0]; o = new_fm(ins[0].H, ins[0].W, sum(i.C for i in ins))
                c = 0
                for i in ins:  # no copy when the producer already wrote into its slot (same address, same stride)
                    want = o.buf.__array_interface__["data"][0] + c * 4
                    if i.buf.__array_interface__["data"][0] != want or i.buf.strides != o.buf.strides:
                        o.buf[:, c:c + i.C] = i.buf; COPIES["concat input copied (not slotted)"] += 1
                    c += i.C
                off = 0; lis = []
                for i in ins:
                    lis.append(i.li + off); off += i.Clog
                o.li = np.concatenate(lis); o.Clog = off
                env[n.output[0]] = o; USED["concat (channel slots, zero-copy when slotted)"] += 1
            elif t == "Split":
                sizes = [int(v) for v in init[n.input[1]]] if len(n.input) > 1 else None
                c = 0
                for o_name, s in zip(n.output, sizes):
                    env[o_name] = lslice(ins[0], c, c + s); c += s
                USED["split (channel ranges)"] += 1
            elif t == "Slice":
                starts, ends = int(init[n.input[1]][0]), int(init[n.input[2]][0])
                env[n.output[0]] = lslice(ins[0], starts, ends)
                USED["slice (channel range)"] += 1
            elif t == "AveragePool":
                NEXT[0] = n.output[0]; env[n.output[0]] = avgpool2(ins[0])
            elif t == "MaxPool":
                NEXT[0] = n.output[0]; env[n.output[0]] = maxpool5(ins[0])
            elif t == "Resize":
                NEXT[0] = n.output[0]; env[n.output[0]] = resize2(ins[0])
            elif n.output[0] in head_tensors or n.input[0] in head_tensors:
                pass
        # CPU head from the six head-conv outputs (converted to float NCHW)
        feed = {h.name: env[h.name].to_nchw() for h in head.get_inputs()}
        out = head.run(None, feed)[0]
        rout = vals["output"]
        def dets(o, thr):
            d = post_process_yolo([o], 320, 320)
            return [(int(r[0]), float(r[1]), r[2:6].copy()) for r in d if r[1] >= thr]
        d_ref, d_emu = dets(rout, 0.6), dets(out, 0.3)
        def iou(a, b):
            y1, x1, y2, x2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
            i = max(0, y2 - y1) * max(0, x2 - x1); u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i
            return i / u if u > 0 else 0
        found = 0
        for c, s, bx in d_ref:
            cand = [(iou(bx, b2), s2) for c2, s2, b2 in d_emu if c2 == c]
            best, bs = max(cand) if cand else (0.0, None)
            IOUS.append(best); DS.append(abs(s - bs) if bs is not None else 1.0)
            found += best > 0.5
        tot["found"] += len(d_ref); tot["match"] += found
        print(f"{os.path.basename(p)}: ref dets {len(d_ref)}, matched (IoU>0.5) {found}; head output max rel err "
              f"{np.abs(out - rout).max() / (np.abs(rout).max() + 1e-9):.2e}")
    iou_a, ds_a = np.array(IOUS), np.array(DS)
    print(f"TOTAL reference detections {tot['found']}, matched {tot['match']}; IoU mean {iou_a.mean():.3f} min {iou_a.min():.3f} p10 {np.percentile(iou_a,10):.3f}; |score delta| mean {ds_a.mean():.3f} max {ds_a.max():.3f}")
    import json
    tab = {"arena_elements": int(REGIONS["_next"]["v"]), "arena_bytes_bf16": int(REGIONS["_next"]["v"]) * 2, "tensors": TABLE[:len(TABLE) // NIMG]}
    json.dump(tab, open(os.path.join(_HERE, "alloc_table.json"), "w"))
    print(f"allocation table: {len(tab['tensors'])} tensors, arena {tab['arena_elements']/1e6:.1f} M elements ({tab['arena_bytes_bf16']/1e6:.1f} MB as bf16); copy fallbacks: {dict(COPIES)}")
    print(f"drains past the pixel pitch: {len(OVERFLOW)} tensors; clobbered already-written slots: {sum(VIOL.values())} {list(VIOL)[:3]}; regions with pitch slack: {sum(1 for r,v in REGIONS.items() if r != '_next' and v['P'] > up32(v['Ctot']))}")
    for k_, v_ in list(OVERFLOW.items())[:6]: print("   overflow:", k_)
    cons = collections.defaultdict(list)
    for nd in g.node:
        for i_ in nd.input: cons[i_].append(nd)
    def kind(nd):
        if nd.op_type == "Conv":
            w_ = init[nd.input[1]]; return f"conv{w_.shape[2]}x{w_.shape[3]}"
        return nd.op_type
    for r_, v_ in REGIONS.items():
        if r_ == "_next" or v_["P"] <= up32(v_["Ctot"]): continue
        mem = [(t["tensor"].split("/")[-3] + "/" + t["tensor"].split("/")[-2], t["C"], t["c0"]) for t in TABLE if t["region"] == r_][:4]
        readers = collections.Counter(kind(c_) for t_ in {t["tensor"] for t in TABLE if t["region"] == r_} for c_ in cons[t_])
        print(f"slack region {r_.split('/')[-3]}.. Ctot {v_['Ctot']} pitch {v_['P']}: members {mem}; readers {dict(readers)}")
    tot_log = tot_sto = 0
    slot_rd = collections.Counter()
    for nd in g.node:
        if nd.op_type != "Conv" or nd.input[0] not in env: continue
        w_ = init[nd.input[1]]
        if w_.shape[0] == 1 and w_.shape[1] == 16: continue
        fm_in = env[nd.input[0]]
        oo = shapes.get(nd.output[0], [0, 0, 0, 0]); px = oo[2] * oo[3]
        tot_log += px * w_.shape[0] * w_.shape[1] * w_.shape[2] * w_.shape[3] * (1 if w_.shape[1] * 0 == 0 else 1)
        tot_sto += px * w_.shape[0] * len(fm_in.li) * w_.shape[2] * w_.shape[3] // max(1, 1)
        P_in = getattr(fm_in, "pitch", None)
        if P_in is not None and P_in != fm_in.C and w_.shape[2] == 3: slot_rd["3x3 conv reads a slot (pixel pitch != C)"] += 1
        elif P_in is not None and P_in != fm_in.C: slot_rd["1x1 conv reads a slot"] += 1
    print(f"stored-vs-logical conv MACs (grouped convs counted dense): {tot_sto / 1e9:.2f} vs {tot_log / 1e9:.2f} GMAC ({100 * (tot_sto / max(tot_log, 1) - 1):.1f}% extra)")
    print("slot readers:", dict(slot_rd))
    print("\nmechanisms used per frame:")
    for k, v in sorted(USED.items()): print(f"  {k}: {v // NIMG}")
    errs = sorted(ERR.items(), key=lambda kv: -kv[1])
    print("\nworst per-layer max rel err vs ORT fp32 (cumulative):")
    for k, v in errs[:6]: print(f"  {v:.2e}  {k}")
    print(f"layers checked: {len(ERR)}; median {np.median(list(ERR.values())):.2e}")


if __name__ == "__main__":
    main()
