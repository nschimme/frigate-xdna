"""Geometry and layer-table plan for the XDNA1 conv backend: the single source of truth that the kernel generator,
the layout emulator and the hardware benches must agree on (they used to re-derive these formulas separately).

A feature map is a flat (pixels x pitch) array of an H x H level with zero borders and guard pixels. Two layouts:
  'std': row pitch Wp = W + 2 (left and right border columns), data (0, 0) at pixel O; a conv's output rows start at data
         (0, -1) (q0off = -1) and a flat row r is valid iff 1 <= r % Wp <= W and r < H * Wp.
  'shr': shared border column, Wp = W + 1; output rows start at data (0, 0) (q0off = 0); valid iff r % Wp <= W - 1 and r < H * Wp
         (what a stride-2 layer writes: the border column of a row doubles as the left border of the next).
Output rows are produced in blocks of 4 * m rows (4 core rows x m); spill rows past H * Wp must be zeroed by the epilogue mask.
"""
from dataclasses import dataclass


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
    """Pixels to allocate for one map: front guard + padded map + the spill past the last data row + the taps' over-read (generous)."""
    g = geo(level, lay)
    return g["O"] + m_pad(level, lay, m) + 2 * g["Wp"] + 8


def max_tap_pixel(level, lay, m, kind="t"):
    """Highest pixel index (relative to the map) a layer's A walk can read, and the lowest, for bounds tests."""
    g = geo(level, lay)
    q0 = g["O"] + g["q0off"]
    M = m_pad(level, lay, m)
    if kind == "p":
        return q0, q0 + M - 1
    return q0 - g["Wp"] - 1, q0 + M - 1 + g["Wp"] + 1


def plane_pix(h_in, m):
    """Pixels of each parity plane (E and O') feeding a stride-2 layer with an h_in x h_in std input: plane row pitch Wp_in = h_in + 2, and the A walk
    reads pixel 2r + dx (dy = 0, 1) or 2r + Wp_in + dx (dy = 2) for r up to M_pad - 1, dx up to 2."""
    return 2 * m_pad(h_in // 2, "shr", m) + (h_in + 2) + 16


def max_plane_pixel(h_in, m):
    """Highest plane pixel a stride-2 layer's A walk can read."""
    return 2 * (m_pad(h_in // 2, "shr", m) - 1) + (h_in + 2) + 2


@dataclass
class LayerSpec:
    """One row of the generator's layer table: 'kind:H:Cin:N:mode:in_buf:in_base:in_P:in_c0:out_base:out_P:out_c0:w_off[:Nreal[:lay[:ib2]]]'.
    kind 't' 3x3 taps (K = 9 Cin), 's' 3x3 stride 2 from parity planes (H = input size, output level H // 2, layout 'shr'), 'p' 1x1 (K = Cin);
    mode 1 = bias + SiLU, 0 = bias only; in_buf 0 = buffer A, 1 = ACT; ib2 = base of the odd-row plane for kind 's'."""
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
        f = [self.kind, self.H, self.Cin, self.N, self.mode, self.in_buf, self.in_base, self.in_P, self.in_c0, self.out_base, self.out_P,
             self.out_c0, self.w_off, self.Nreal, self.lay, self.ib2]
        return ":".join(str(v) for v in f)

    @classmethod
    def from_str(cls, s):
        f = s.split(":")
        ints = [int(v) for v in f[1:14]] + ([int(f[13])] if False else [])
        kind, H, Cin, N, mode, in_buf, ib, iP, ic, ob, oP, oc, wo = f[0], *[int(v) for v in f[1:13]]
        return cls(kind, H, Cin, N, mode, in_buf, ib, iP, ic, ob, oP, oc, wo, int(f[13]) if len(f) > 13 else 0,
                   f[14] if len(f) > 14 else "std", int(f[15]) if len(f) > 15 else 0)


def table_str(specs):
    return ",".join(s.to_str() for s in specs)


# ----------------------------------------------------------------------------------------------------------------------
# Host-side numerics shared by the harnesses: bf16 rounding, the NPU's table SiLU, weight packing, golden layer ops.
# ----------------------------------------------------------------------------------------------------------------------
import os

import numpy as np


def bf16(a):
    """Round float32 to the bf16 grid (round to nearest even), returned as float32 with the input's shape."""
    a = np.asarray(a, np.float32)
    flat = np.ascontiguousarray(a).reshape(-1)
    u = flat.view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).view(np.float32).reshape(a.shape)


def bf16_bits(a):
    return (bf16(a).view(np.uint32) >> 16).astype(np.uint16)


def from_bf16_bits(u):
    return (np.asarray(u).astype(np.uint32) << 16).view(np.float32)


_SIG = None
_SIG_HAVE = None


def silu_npu(z):
    """The NPU1 table SiLU measured on hardware: x * sigma[bf16(x/2)] rounded to bf16, where the table was measured (|x| <= ~24); outside it (saturated tails) exact SiLU,
    which is what the kernel's saturating tanh table gives (verified end to end on real layers whose pre-activations reach -80 and +30)."""
    global _SIG, _SIG_HAVE
    if _SIG is None:
        d = os.path.dirname(os.path.abspath(__file__))
        _SIG = np.load(os.path.join(d, "silu_sigtable.npy"))
        _SIG_HAVE = np.load(os.path.join(d, "silu_sigtable_have.npy"))
    z = np.asarray(z, np.float32)
    cell = (bf16(0.5 * z).view(np.uint32) >> 16).astype(np.int64)
    exact = z * (0.5 * (1.0 + np.tanh(0.5 * z.astype(np.float64)))).astype(np.float32)
    return bf16(np.where(_SIG_HAVE[cell], z * _SIG[cell], exact))


def pack_weights(kind, w, b, cin_store, n_pad):
    """Pack one conv layer for the epilogue core: ONNX weights (Cout, Cin, kh, kw) -> a ((K + 32) x n_pad) bf16 matrix, K = 9 * cin_store ('t', 's') or cin_store ('p');
    rows are [dy][dx][c] (c < cin_store, zero rows for padded channels), columns >= Cout are zero, row K is the bias, rows K+1..K+31 are zero. Returns uint16 bits, flat."""
    cout, cin = w.shape[0], w.shape[1]
    taps = (3 * 3) if kind in ("t", "s") else 1
    K = taps * cin_store
    mat = np.zeros((K + 32, n_pad), np.float32)
    for t in range(taps):
        dy, dx = divmod(t, 3)
        wt = w[:, :, dy, dx] if taps == 9 else w[:, :, 0, 0]           # (Cout, Cin)
        mat[t * cin_store: t * cin_store + cin, :cout] = wt.T
    mat[K, :cout] = b
    return bf16_bits(mat).reshape(-1)


def golden_layer(kind, x, w, b, mode=1):
    """Reference for one layer on a (H, H, Cin_store) float32 map of already-bf16 values: bf16 weights/bias, float64 accumulate, + bias, table SiLU (mode 1) or identity (mode 0), bf16 out.
    kind 't' = 3x3 stride 1 pad 1, 's' = 3x3 stride 2 pad 1, 'p' = 1x1. x may carry zero pad channels beyond the weight's Cin. Returns (Ho, Ho, Cout)."""
    h, cin_store = x.shape[0], x.shape[2]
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
                patch = pad[dy:dy + stride * ho:stride, dx:dx + stride * ho:stride]
                out += (patch.reshape(-1, cin) @ wb[:, :, dy, dx].T).reshape(ho, ho, cout)
    out = out + bf16(b).astype(np.float64)
    out = out.astype(np.float32)
    return silu_npu(out) if mode else bf16(out)
