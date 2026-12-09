"""Geometry and layer-table plan for the XDNA1 conv backend: the single source of truth
that the kernel generator, the layout emulator and the hardware benches must agree on.

A feature map is a flat (pixels x pitch) array of an H x H level with zero borders and
guard pixels. Two layouts:
  'std': row pitch Wp = W + 2 (left and right border columns), data (0, 0) at pixel O;
         a conv's output rows start at data (0, -1) (q0off = -1) and a flat row r is
         valid iff 1 <= r % Wp <= W and r < H * Wp.
  'shr': shared border column, Wp = W + 1; output rows start at data (0, 0) (q0off = 0);
         valid iff r % Wp <= W - 1 and r < H * Wp (what a stride-2 layer writes: the
         border column of a row doubles as the left border of the next).
Output rows are produced in blocks of 4 * m rows (4 core rows x m); spill rows past
H * Wp must be zeroed by the epilogue mask.
"""

import os
from dataclasses import dataclass

import numpy as np


def geo(level, lay):
    """Geometry of a `level` x `level` map in layout `lay` ('std' or 'shr')."""
    if lay == "std":
        wp = level + 2
        g = wp + 2
        return dict(Wp=wp, G=g, O=g + wp + 1, q0off=-1, clo=1, chi=level)
    if lay == "shr":
        wp = level + 1
        g = wp + 2
        return dict(Wp=wp, G=g, O=g + wp, q0off=0, clo=0, chi=level - 1)
    raise ValueError(f"unknown layout {lay!r}")


def m_pad(level, lay, m):
    """Output rows computed for a level: H * Wp rounded up to whole 4 * m row blocks."""
    blk = 4 * m
    return -(-(level * geo(level, lay)["Wp"]) // blk) * blk


def pix_count(level, lay, m):
    """Pixels to allocate for one map: front guard + padded map + spill + over-read."""
    g = geo(level, lay)
    return g["O"] + m_pad(level, lay, m) + 2 * g["Wp"] + 8


def max_tap_pixel(level, lay, m, kind="t"):
    """(lowest, highest) pixel index (relative to the map) a layer's A walk reads."""
    g = geo(level, lay)
    q0 = g["O"] + g["q0off"]
    M = m_pad(level, lay, m)
    if kind == "p":
        return q0, q0 + M - 1
    return q0 - g["Wp"] - 1, q0 + M - 1 + g["Wp"] + 1


def plane_pix(h_in, m):
    """Pixels of each parity plane (E and O') feeding a stride-2 layer.

    Plane row pitch Wp_in = h_in + 2, and the A walk reads pixel 2r + dx (dy = 0, 1) or
    2r + Wp_in + dx (dy = 2) for r up to M_pad - 1, dx up to 2.
    """
    return 2 * m_pad(h_in // 2, "shr", m) + (h_in + 2) + 16


def max_plane_pixel(h_in, m):
    """Highest plane pixel a stride-2 layer's A walk can read."""
    return 2 * (m_pad(h_in // 2, "shr", m) - 1) + (h_in + 2) + 2


@dataclass
class LayerSpec:
    """One row of the generator's layer table.

    Format: 'kind:H:Cin:N:mode:in_buf:in_base:in_P:in_c0:out_base:out_P:out_c0:w_off'
            '[:Nreal[:lay[:ib2]]]'
    kind 't' 3x3 taps (K = 9 Cin), 's' 3x3 stride 2 from parity planes (H = input size,
    output level H // 2, layout 'shr'), 'p' 1x1 (K = Cin); mode 1 = bias + SiLU,
    0 = bias only; in_buf 0 = buffer A, 1 = ACT; ib2 = base of the odd-row plane ('s').
    """

    kind: str
    H: int
    Cin: int
    N: int
    mode: int = 1
    in_buf: int = 1
    in_base: int = 0
    in_P: int = 0
    in_c0: int = 0
    out_base: int = 0
    out_P: int = 0
    out_c0: int = 0
    w_off: int = 0
    Nreal: int = 0
    lay: str = "std"
    ib2: int = 0

    def __post_init__(self):
        if self.kind not in ("t", "s", "p"):
            raise ValueError(self.kind)
        if self.kind == "s" and self.lay != "shr":
            raise ValueError("stride-2 layers write the shared-border layout")
        if self.kind == "s" and self.H % 2:
            raise ValueError("stride-2 input size must be even")
        self.Nreal = self.Nreal or self.N

    @property
    def level(self):
        return self.H // 2 if self.kind == "s" else self.H

    @property
    def K(self):
        return self.Cin if self.kind == "p" else 9 * self.Cin

    def to_str(self):
        f = [
            self.kind,
            self.H,
            self.Cin,
            self.N,
            self.mode,
            self.in_buf,
            self.in_base,
            self.in_P,
            self.in_c0,
            self.out_base,
            self.out_P,
            self.out_c0,
            self.w_off,
            self.Nreal,
            self.lay,
            self.ib2,
        ]
        return ":".join(str(v) for v in f)

    @classmethod
    def from_str(cls, s):
        f = s.split(":")
        kind = f[0]
        H, Cin, N, mode, in_buf, ib, iP, ic, ob, oP, oc, wo = (
            int(v) for v in f[1:13]
        )
        return cls(
            kind,
            H,
            Cin,
            N,
            mode,
            in_buf,
            ib,
            iP,
            ic,
            ob,
            oP,
            oc,
            wo,
            int(f[13]) if len(f) > 13 else 0,
            f[14] if len(f) > 14 else "std",
            int(f[15]) if len(f) > 15 else 0,
        )


def table_str(specs):
    return ",".join(s.to_str() for s in specs)


# --------------------------------------------------------------------------------------
# Host-side numerics shared by the harnesses: bf16 rounding, NPU table SiLU, weight pack
# --------------------------------------------------------------------------------------


def bf16(a):
    """Round float32 to the bf16 grid (nearest even), returned as float32."""
    a = np.asarray(a, np.float32)
    flat = np.ascontiguousarray(a).reshape(-1)
    u = flat.view(np.uint32)
    rounded = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return rounded.view(np.float32).reshape(a.shape)


def bf16_bits(a):
    return (bf16(a).view(np.uint32) >> 16).astype(np.uint16)


def from_bf16_bits(u):
    return (np.asarray(u).astype(np.uint32) << 16).view(np.float32)


_SIG = None
_SIG_HAVE = None


def silu_npu(z):
    """The NPU1 table SiLU measured on hardware: x * sigma[bf16(x/2)] rounded to bf16,
    where the table was measured (|x| <= ~24); outside it (saturated tails) exact SiLU,
    which is what the kernel's saturating tanh table gives (verified on real layers
    whose pre-activations reach -80 and +30).
    """
    global _SIG, _SIG_HAVE
    if _SIG is None:
        d = os.path.dirname(os.path.abspath(__file__))
        _SIG = np.load(os.path.join(d, "silu_sigtable.npy"))
        _SIG_HAVE = np.load(os.path.join(d, "silu_sigtable_have.npy"))
    z = np.asarray(z, np.float32)
    cell = (bf16(0.5 * z).view(np.uint32) >> 16).astype(np.int64)
    exact = z * (0.5 * (1.0 + np.tanh(0.5 * z.astype(np.float64)))).astype(np.float32)
    return bf16(np.where(_SIG_HAVE[cell], z * _SIG[cell], exact))


def pack_weights(kind, w, b, cin_store, n_pad, as_float=False):
    """Pack one conv layer for the epilogue core.

    ONNX weights (Cout, Cin, kh, kw) -> ((K + 32) x n_pad) bf16 matrix,
    K = 9 * cin_store ('t', 's') or cin_store ('p'); rows are [dy][dx][c]
    (c < cin_store, zero rows for padded channels), columns >= Cout are zero,
    row K is the bias, rows K+1..K+31 are zero. Returns uint16 bits, flat.
    """
    cout, cin = w.shape[0], w.shape[1]
    taps = (3 * 3) if kind in ("t", "s") else 1
    K = taps * cin_store
    mat = np.zeros((K + 32, n_pad), np.float32)
    for t in range(taps):
        dy, dx = divmod(t, 3)
        wt = w[:, :, dy, dx] if taps == 9 else w[:, :, 0, 0]  # (Cout, Cin)
        mat[t * cin_store : t * cin_store + cin, :cout] = wt.T
    mat[K, :cout] = b
    if as_float:
        return mat
    return bf16_bits(mat).reshape(-1)


def golden_layer(kind, x, w, b, mode=1):
    """Reference for one layer on a (H, H, Cin_store) float32 map of bf16 values.

    bf16 weights/bias, float64 accumulate, + bias, table SiLU (mode 1) or identity
    (mode 0), bf16 out. kind 't' = 3x3 stride 1 pad 1, 's' = 3x3 stride 2 pad 1,
    'p' = 1x1. x may carry zero pad channels beyond the weight's Cin.
    """
    h = x.shape[0]
    cout, cin = w.shape[0], w.shape[1]
    wb = bf16(w).astype(np.float64)
    xb = x[:, :, :cin].astype(np.float64)
    if kind == "p":
        out = xb.reshape(-1, cin) @ wb[:, :, 0, 0].T
        out = out.reshape(h, h, cout)
    else:
        stride = 2 if kind == "s" else 1
        pad = np.zeros((h + 2, h + 2, cin))
        pad[1:-1, 1:-1] = xb
        ho = h // stride
        out = np.zeros((ho, ho, cout))
        for dy in range(3):
            for dx in range(3):
                patch = pad[
                    dy : dy + stride * ho : stride, dx : dx + stride * ho : stride
                ]
                out += (patch.reshape(-1, cin) @ wb[:, :, dy, dx].T).reshape(
                    ho, ho, cout
                )
    out = out + bf16(b).astype(np.float64)
    out = out.astype(np.float32)
    return silu_npu(out) if mode else bf16(out)


# --------------------------------------------------------------------------------------
# Walk construction: generator and static checks both call these
# --------------------------------------------------------------------------------------
N_ROWS = 4  # core rows per column


def layer_geo(sp, m):
    """Per-layer addressing facts derived from a LayerSpec."""
    g = geo(sp.level, sp.lay)
    hwp = sp.level * g["Wp"]
    M = -(-hwp // (N_ROWS * m)) * (N_ROWS * m)
    return dict(g, hwp=hwp, M=M, q0=g["O"] + g["q0off"], Wp_in=sp.H + 2)


def col_schedule(sp, m, n=32, n_cols=4):
    """Assign N-tiles and M-row blocks across columns for 4x1 independent execution.

    Returns ``(g, n_groups, cols)`` where ``g`` is the column group width (number of
    columns working together across channels on one M-block), ``n_groups`` is the
    number of parallel M-block groups across columns, and ``cols`` is a list of
    ``(gr, lc, rn_col, my_m_blks)`` per physical column ``0..n_cols-1``.
    """
    L = layer_geo(sp, m)
    total_m_blks = L["M"] // (N_ROWS * m)
    if sp.N <= 0 or sp.N % n != 0:
        raise ValueError(f"sp.N={sp.N} must be a positive multiple of {n}")
    n_tiles = sp.N // n
    if n_tiles == 1:
        g, n_groups = 1, n_cols
    elif n_tiles == 2 and n_cols % 2 == 0:
        g, n_groups = 2, n_cols // 2
    else:
        g, n_groups = min(n_tiles, n_cols), 1
    cols = []
    for col in range(n_cols):
        if n_groups > 1:
            gr, lc = col // g, col % g
            rn_col = 1
        elif col < g:
            gr, lc = 0, col
            rn_col = (n_tiles - lc + g - 1) // g
        else:
            cols.append((0, 0, 0, 0))
            continue
        my_m_blks = (
            (total_m_blks - gr + n_groups - 1) // n_groups
            if total_m_blks > gr
            else 0
        )
        if my_m_blks == 0:
            rn_col = 0
        cols.append((gr, lc, rn_col, my_m_blks))
    return g, n_groups, cols


def a_walks(sp, m, blk, rows_per, rn_col=1):
    """Shim fills of one A row group (`blk` counts groups of `rows_per` output rows).

    Returns list of (offset, sizes, strides) in elements of the source buffer.
    't': one fill per dy, dx outer; 's': one fill per dy from the parity planes;
    'p': one fill (repeated for ``rn_col`` n-passes).
    """
    L = layer_geo(sp, m)
    P, base, c0, cin = sp.in_P, sp.in_base, sp.in_c0, sp.Cin
    if sp.kind == "t":
        return [
            (
                base + P * (L["q0"] + (dy - 1) * L["Wp"] - 1 + blk * rows_per) + c0,
                (3, cin // 32, rows_per, 32),
                (P, 32, P, 1),
            )
            for dy in range(3)
        ]
    if sp.kind == "s":
        out = []
        for dy in range(3):
            plane = sp.in_base if dy == 1 else sp.ib2
            row_off = 2 * blk * rows_per + (L["Wp_in"] if dy == 2 else 0)
            out.append(
                (
                    plane + P * row_off + c0,
                    (3, cin // 32, rows_per, 32),
                    (P, 32, 2 * P, 1),
                )
            )
        return out
    off = base + P * (L["q0"] + blk * rows_per) + c0
    if rn_col > 1:
        return [(off, (rn_col, cin // 32, rows_per, 32), (0, 32, P, 1))]
    return [(off, (cin // 32, rows_per, 32), (32, P, 1))]


def b_walk(sp, lc, g, rn_col, k=32, n=32):
    """Shim fill of one column's weight + bias tiles for one M-block."""
    k_tiles = (sp.K + k) // k
    off = sp.w_off + lc * n
    if rn_col > 1:
        return (off, (rn_col, k_tiles, k, n), (g * n, k * sp.N, sp.N, 1))
    return (off, (k_tiles, k, n), (k * sp.N, sp.N, 1))


def c_walk_col(sp, m, mb, lc, g, rn_col, n=32):
    """Shim drain of one column's ``rn_col`` N-tiles for M-block ``mb``."""
    L = layer_geo(sp, m)
    off = sp.out_base + sp.out_P * (L["q0"] + mb * N_ROWS * m) + sp.out_c0 + lc * n
    if rn_col > 1:
        return (off, (rn_col, N_ROWS * m, n), (g * n, sp.out_P, 1))
    return (off, (N_ROWS * m, n), (sp.out_P, 1))


def walk_bounds(offset, sizes, strides):
    """(lowest, highest) element touched by a walk."""
    lo = offset + sum(min(0, (sz - 1) * st) for sz, st in zip(sizes, strides))
    hi = offset + sum(max(0, (sz - 1) * st) for sz, st in zip(sizes, strides))
    return lo, hi


def _check_bd_dims(sizes):
    if len(sizes) > 4:
        return f"walk has {len(sizes)} dimensions (> 4)"
    s4 = (1,) * (4 - len(sizes)) + tuple(sizes)
    if s4[0] > 64:
        return f"outer repeat dim {s4[0]} exceeds shim BD limit 64"
    if any(v > 1023 for v in s4[1:]):
        return f"inner dims {s4[1:]} exceed shim BD limit 1023"
    return None


def check_layer(sp, m, a_elems, w_elems, act_elems, n_cols=4):
    """Static legality of one layer's address walks (hardware-free)."""
    errs = []
    src_n = a_elems if sp.in_buf == 0 else act_elems
    rows_per = N_ROWS * m
    if sp.in_c0 + sp.Cin > sp.in_P and sp.kind != "s":
        errs.append(
            f"input channels [{sp.in_c0}, {sp.in_c0 + sp.Cin}) exceed pitch {sp.in_P}"
        )
    if sp.kind == "s" and sp.in_c0 + sp.Cin > sp.in_P:
        errs.append("plane channels exceed the plane pitch")
    if sp.N <= 0 or sp.N % 32 != 0:
        errs.append(f"N={sp.N} must be a positive multiple of 32")
        return errs
    used_cols = -(-sp.Nreal // 32) * 32
    if sp.N < used_cols:
        errs.append(f"N={sp.N} smaller than padded Nreal={used_cols}")
    if sp.out_c0 + used_cols > sp.out_P:
        errs.append(
            f"drained span [{sp.out_c0}, {sp.out_c0 + used_cols}) "
            f"exceeds output pitch {sp.out_P}"
        )
    g, n_groups, sched = col_schedule(sp, m, 32, n_cols)
    if sp.kind in ("t", "s") and any(c[2] > 1 for c in sched):
        errs.append("3x3 layers require at most one n-pass per column")
    for col, (gr, lc, rn_col, my_m_blks) in enumerate(sched):
        if my_m_blks == 0:
            continue
        off, sizes, strides = b_walk(sp, lc, g, rn_col, 32, 32)
        bd_err = _check_bd_dims(sizes)
        if bd_err:
            errs.append(f"B walk col {col}: {bd_err}")
        lo, hi = walk_bounds(off, sizes, strides)
        if lo < 0 or hi >= w_elems:
            errs.append(f"B walk out of bounds: col {col} [{lo}, {hi}] vs {w_elems}")
        for mb_idx in range(my_m_blks):
            mb = gr + mb_idx * n_groups
            for off, sizes, strides in a_walks(sp, m, mb, rows_per, rn_col):
                bd_err = _check_bd_dims(sizes)
                if bd_err:
                    errs.append(f"A walk mb {mb} col {col}: {bd_err}")
                lo, hi = walk_bounds(off, sizes, strides)
                if lo < 0 or hi >= src_n:
                    errs.append(
                        f"A walk out of bounds: mb {mb} col {col}"
                        f" [{lo}, {hi}] vs {src_n}"
                    )
                    break
            off, sizes, strides = c_walk_col(sp, m, mb, lc, g, rn_col, 32)
            bd_err = _check_bd_dims(sizes)
            if bd_err:
                errs.append(f"C drain mb {mb} col {col}: {bd_err}")
            lo, hi = walk_bounds(off, sizes, strides)
            if lo < 0 or hi >= act_elems:
                errs.append(
                    f"C drain out of bounds: mb {mb} col {col}"
                    f" [{lo}, {hi}] vs {act_elems}"
                )
    return errs
