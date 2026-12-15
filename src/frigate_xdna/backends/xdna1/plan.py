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

A reaches a core through the memtile: the shim sends one strip of m + 4 pixels per
core row and 32-channel chunk (deinterleaved in the memtile as [k/8][pixel][8]),
and the core reads the three 1-pixel shifted dx windows directly from L1. 1x1 and
stride-2 layers reuse the same strip (stride-2 sends 6 fills/step: even pixels
compute dx=0,2 and odd pixels compute dx=1). The accumulation order of a 3x3 't'
layer is (dy, chunk, dx) and of a stride-2 's' layer is (dy, parity, chunk, dx);
`pack_weights_grouped` stores weight and bias tiles in each pass's exact order.
"""

import os
from dataclasses import dataclass

import numpy as np

from ...npu_profiles import MMUL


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
    spill = strip_pixels(m) - m  # the last strip runs this far past the rows
    if kind == "p":
        return q0, q0 + M - 1 + spill
    return q0 - g["Wp"] - 1, q0 + M - 2 + g["Wp"] + spill


def plane_pix(h_in, m):
    """Pixels of each parity plane (E and O') feeding a stride-2 layer.

    Plane row pitch Wp_in = h_in + 2, and the A walk reads pixel 2r + dx (dy = 0, 1) or
    2r + Wp_in + dx (dy = 2) for r up to M_pad - 1, dx up to 2.
    """
    return 2 * m_pad(h_in // 2, "shr", m) + (h_in + 2) + 16


def max_plane_pixel(h_in, m):
    """Highest plane pixel a stride-2 layer's A walk can read."""
    spill = strip_pixels(m) - m
    return 2 * (m_pad(h_in // 2, "shr", m) - 1 + spill) + (h_in + 2) + 2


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

    For kind 't' the rows are reordered to [dy][chunk][dx][c] (`tile_order`);
    for kind 's' to [dy][parity0:(chunk,dx=0,2), parity1:(chunk,dx=1)][c]
    (`s_tile_order`).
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
    if kind == "t":
        mat[:K] = mat[:K][tile_order(cin_store)]
    elif kind == "s":
        mat[:K] = mat[:K][s_tile_order(cin_store)]
    if as_float:
        return mat
    return bf16_bits(mat).reshape(-1)


def tile_order(cin_store):
    """Row permutation of a 't' layer's weights: [dy][dx][c] -> [dy][chunk][dx][c].

    Chunks are 32 channels (the matmul's k); a narrower input is one chunk, which
    leaves the order unchanged.
    """
    chunks = max(1, cin_store // 32)
    rows = np.arange(9 * cin_store).reshape(3, 3, chunks, cin_store // chunks)
    return rows.transpose(0, 2, 1, 3).reshape(-1)


def s_tile_order(cin_store):
    """Row permutation of an 's' layer's weights for merged even/odd dx strips.

    For each dy in 0..2: even-parity strips run [chunk][dx in (0, 2)][c], then
    odd-parity strips run [chunk][dx = 1][c].
    """
    chunks = max(1, cin_store // 32)
    c_blk = cin_store // chunks
    rows = np.arange(9 * cin_store).reshape(3, 3, chunks, c_blk)
    parts = []
    for dy in range(3):
        parts.append(rows[dy, [0, 2]].transpose(1, 0, 2).reshape(-1))
        parts.append(rows[dy, 1:2].transpose(1, 0, 2).reshape(-1))
    return np.concatenate(parts)


def pack_weights_grouped(sp, w, b, m, k=32, n=32, n_cols=4, max_rn=4, as_float=False):
    """Pack one layer's weights per `(lc, a_pass)` for `b_walk_pass`.

    Within each `(dy, chunk)`, multi-tap weights are ordered `[q][dx]` so
    `mm_dx2_bf16` / `mm_dx3_bf16` consume contiguous `dx` tiles per output `q`.
    """
    mat = pack_weights(sp.kind, w, b, sp.Cin, sp.N, as_float=True)
    if not as_float:
        mat = bf16_bits(mat).reshape(mat.shape)
    g, _n_groups, _sched = col_schedule(sp, m, n, n_cols, max_rn)
    k_tiles = sp.K // k
    n_tiles = sp.N // n
    n_chunks = sp.Cin // k
    mat4 = mat.reshape(k_tiles + 1, k, n_tiles, n)
    chunks = []
    for lc in range(g):
        rn_col = (n_tiles - lc + g - 1) // g
        n_passes = -(-rn_col // max_rn)
        for a_pass in range(n_passes):
            rn_p = min(max_rn, rn_col - a_pass * max_rn)
            n_idx = [lc + (a_pass * max_rn + q) * g for q in range(rn_p)]
            sub_p = np.ascontiguousarray(mat4[:, :, n_idx, :].transpose(0, 2, 1, 3))
            w_p = sub_p[:k_tiles]
            b_p = sub_p[k_tiles:]
            if sp.kind == "t":
                w_p = np.ascontiguousarray(
                    w_p.reshape(3, n_chunks, 3, rn_p, k, n).transpose(0, 1, 3, 2, 4, 5)
                )
            elif sp.kind == "s":
                dy_p = w_p.reshape(3, 3 * n_chunks, rn_p, k, n)
                even = (
                    dy_p[:, : 2 * n_chunks]
                    .reshape(3, n_chunks, 2, rn_p, k, n)
                    .transpose(0, 1, 3, 2, 4, 5)
                    .reshape(3, -1)
                )
                odd = dy_p[:, 2 * n_chunks :].reshape(3, -1)
                w_p = np.ascontiguousarray(np.concatenate([even, odd], axis=1))
            chunks.append(w_p.reshape(-1))
            chunks.append(b_p.reshape(-1))
    return np.concatenate(chunks)


def unpack_pass_weights(sp, bv, rn_p, k=32, n=32):
    """Undo `pack_weights_grouped` ordering for one `(lc, a_pass)` slice."""
    k_tiles = sp.K // k
    n_chunks = sp.Cin // k
    flat = np.asarray(bv).reshape(-1)
    w_elems = k_tiles * rn_p * k * n
    w_part = flat[:w_elems]
    b_part = flat[w_elems:].reshape(1, rn_p, k, n)
    if sp.kind == "t":
        w_tiles = (
            w_part.reshape(3, n_chunks, rn_p, 3, k, n)
            .transpose(0, 1, 3, 2, 4, 5)
            .reshape(k_tiles, rn_p, k, n)
        )
    elif sp.kind == "s":
        dy_elems = 3 * n_chunks * rn_p * k * n
        even_elems = 2 * n_chunks * rn_p * k * n
        dy_flat = w_part.reshape(3, dy_elems)
        even = (
            dy_flat[:, :even_elems]
            .reshape(3, n_chunks, rn_p, 2, k, n)
            .transpose(0, 1, 3, 2, 4, 5)
            .reshape(3, 2 * n_chunks, rn_p, k, n)
        )
        odd = dy_flat[:, even_elems:].reshape(3, n_chunks, rn_p, k, n)
        w_tiles = np.concatenate([even, odd], axis=1).reshape(k_tiles, rn_p, k, n)
    else:
        w_tiles = w_part.reshape(k_tiles, rn_p, k, n)
    full = np.concatenate([w_tiles, b_part], axis=0)
    return np.ascontiguousarray(full.transpose(0, 2, 1, 3)).reshape(
        sp.K + k, rn_p * n
    )


HDR_STRIDE = 13  # int32 parameters per layer in a segment header tile
HDR_SLOTS = (512 - 2) // HDR_STRIDE  # 39 layers fit in one 32x32 bf16 B tile
MAX_SHIM_STRIDE = 1 << 21  # 2^20 32-bit words (2,097,152 bf16 elements) on XDNA1


def seg_header_elems(segments, k=32, n=32, n_cols=4):
    """Total uint16 elements reserved at the end of W for segment header tiles."""
    batches = sum(-(-(b - a) // HDR_SLOTS) for a, b in segments)
    return batches * n_cols * k * n


def _validate_segments(segments, n_specs):
    if len(set(segments)) != len(segments):
        raise ValueError(f"duplicate segment in {segments}")
    for seg in segments:
        if len(seg) != 2:
            raise ValueError(f"invalid segment {seg!r}")
        a, b = seg
        if not (0 <= a < b <= n_specs):
            raise ValueError(f"segment {seg!r} out of range [0, {n_specs}]")


def _pack_header_tile(specs, b0, b1, col, seg1, m, mask_on, k, n, n_cols):
    kind_codes = {"p": 0, "t": 1, "s": 2}
    hdr = np.zeros(k * n // 2, dtype=np.int32)
    hdr[0] = b1 - b0
    hdr[1] = 1 if b1 < seg1 else 0
    for j, layer_idx in enumerate(range(b0, b1)):
        sp = specs[layer_idx]
        geo = layer_geo(sp, m)
        _g, n_groups, sched, pair_passes = pair_schedule(sp, m, n, n_cols)
        gr, _lc, rn_col, my_m_blks = sched[col]
        base = 2 + j * HDR_STRIDE
        hdr[base + 0] = sp.Cin // k
        hdr[base + 1] = my_m_blks
        hdr[base + 2] = rn_col
        hdr[base + 3] = sp.mode
        hdr[base + 4] = gr * N_ROWS * m
        hdr[base + 5] = n_groups * N_ROWS * m
        hdr[base + 6] = geo["Wp"]
        hdr[base + 7] = geo["hwp"]
        hdr[base + 8] = mask_on
        hdr[base + 9] = geo["clo"]
        hdr[base + 10] = geo["chi"]
        hdr[base + 11] = kind_codes[sp.kind]
        hdr[base + 12] = pair_passes[col // 2] if n_cols == 4 else pair_passes[col]
    _r, s, t = MMUL
    u16 = (
        hdr.view(np.uint16)
        .reshape(k // s, n // t, s, t)
        .transpose(0, 2, 1, 3)
        .reshape(k * n)
    )
    return np.ascontiguousarray(u16)


def pack_seg_headers(
    specs, segments, m, mask_on=1, k=32, n=32, n_cols=4, base_w_elems=0
):
    """Pack per-(segment, batch, col) layer-parameter tiles for the B stream.

    Returns ``(headers_u16, offsets)`` where ``offsets[(seg, batch_idx, col)]`` is
    the element offset in ``W`` (relative to 0 when ``base_w_elems`` is set).
    Each tile holds 512 int32s (1024 uint16s) permuted to invert ``dims.B`` so
    ``B_L2L1`` delivers linear int32s to every core row in the column.
    """
    _validate_segments(segments, len(specs))
    tiles = []
    offsets = {}
    cur = base_w_elems
    for seg in segments:
        seg0, seg1 = seg
        for b_idx, b0 in enumerate(range(seg0, seg1, HDR_SLOTS)):
            b1 = min(seg1, b0 + HDR_SLOTS)
            for col in range(n_cols):
                tiles.append(
                    _pack_header_tile(
                        specs, b0, b1, col, seg1, m, mask_on, k, n, n_cols
                    )
                )
                offsets[(seg, b_idx, col)] = cur
                cur += k * n
    if not tiles:
        return np.zeros(0, dtype=np.uint16), offsets
    return np.concatenate(tiles), offsets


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


MAX_RN = 4  # max output N-tiles held simultaneously in L1 accumulators


def _col_rn(n_tiles, lc, g):
    return (n_tiles - lc + g - 1) // g if lc < g else 0


def _pair_schedule_4col(n_tiles, total_m_blks, max_rn):
    if total_m_blks >= 2:
        n_groups = 2
        g = min(n_tiles, 2)
        cols = [
            (col // 2, col % 2, _col_rn(n_tiles, col % 2, g),
             (total_m_blks - (col // 2) + 1) // 2)
            for col in range(4)
        ]
    else:
        n_groups = 1
        g = min(n_tiles, 4)
        cols = [None] * 4
        for p in range(2):
            lc0, lc1 = 2 * p, 2 * p + 1
            r0, r1 = _col_rn(n_tiles, lc0, g), _col_rn(n_tiles, lc1, g)
            pair_mbs = 1 if (r0 or r1) else 0
            cols[lc0] = (0, lc0, r0, pair_mbs)
            cols[lc1] = (0, lc1, r1, pair_mbs)
    pair_passes = [
        max(-(-cols[2 * p][2] // max_rn), -(-cols[2 * p + 1][2] // max_rn))
        if cols[2 * p][3]
        else 0
        for p in range(2)
    ]
    return g, n_groups, cols, pair_passes


def _pair_schedule_generic(n_tiles, total_m_blks, n_cols, max_rn):
    g = min(n_tiles, n_cols)
    n_groups = n_cols // g if n_cols % g == 0 else 1
    cols = []
    for col in range(n_cols):
        if n_groups > 1:
            gr, lc = col // g, col % g
        elif col < g:
            gr, lc = 0, col
        else:
            cols.append((0, 0, 0, 0))
            continue
        rn_col = (n_tiles - lc + g - 1) // g
        my_m_blks = (
            (total_m_blks - gr + n_groups - 1) // n_groups
            if total_m_blks > gr
            else 0
        )
        cols.append((gr, lc, rn_col if my_m_blks else 0, my_m_blks))
    pair_passes = [-(-c[2] // max_rn) if c[3] > 0 else 0 for c in cols]
    return g, n_groups, cols, pair_passes


def pair_schedule(sp, m, n=32, n_cols=4, max_rn=MAX_RN):
    """Assign N-tiles and M-row blocks for 2x2 A-broadcast pairs (`n_cols == 4`)
    or independent columns (fallback).

    For `n_cols == 4`, pair 0 = cols `(0, 1)` and pair 1 = cols `(2, 3)` share their
    A FIFO. Both columns in an active pair share the same `my_m_blks` and iterate
    `pair_passes[pair]` A passes so neither deadlocks when `rn_col` differs.
    Returns ``(g, n_groups, cols, pair_passes)`` where each entry in ``cols`` is
    ``(gr, lc, rn_col, my_m_blks)``.
    """
    L = layer_geo(sp, m)
    total_m_blks = L["M"] // (N_ROWS * m)
    if sp.N <= 0 or sp.N % n != 0:
        raise ValueError(f"sp.N={sp.N} must be a positive multiple of {n}")
    n_tiles = sp.N // n
    if n_cols == 4:
        return _pair_schedule_4col(n_tiles, total_m_blks, max_rn)
    return _pair_schedule_generic(n_tiles, total_m_blks, n_cols, max_rn)


def col_schedule(sp, m, n=32, n_cols=4, max_rn=MAX_RN):
    """Assign N-tiles and M-row blocks across columns."""
    g, n_groups, cols, _pp = pair_schedule(sp, m, n, n_cols, max_rn)
    return g, n_groups, cols


DX_WINDOWS = 3  # max dx taps read by the core from one A strip


def strip_pixels(m):
    """Pixels per core row in one A strip: m output rows + 2 halo, rounded to m + 4
    so the L1 buffer stays 32-byte aligned for dx=0,2 and padded for dx=1."""
    return m + 4


def _a_walk_emit(
    buf_base, c0_off, pix0, row_step_pix, pix_step_pix,
    n_chunks, n_rows, strip, c_stride, split_chunks,
):
    if not split_chunks:
        return [
            (
                buf_base + c0_off + pix0 * 32,
                (n_chunks, n_rows, strip, 32),
                (c_stride, row_step_pix * 32, pix_step_pix * 32, 1),
            )
        ]
    return [
        (
            buf_base + c0_off + cb * c_stride + pix0 * 32,
            (1, n_rows, strip, 32),
            (32, row_step_pix * 32, pix_step_pix * 32, 1),
        )
        for cb in range(n_chunks)
    ]


def _a_walks_nc32hw(sp, m, blk, n_rows, row_off_mult):
    """Emit NC32HW (`[c_chunk][pixel][32]`) A fills for `n_rows` core rows."""
    L = layer_geo(sp, m)
    n_chunks = sp.Cin // 32
    strip = strip_pixels(m)
    in_pix = plane_pix(sp.H, m) if sp.kind == "s" else pix_count(sp.H, "shr", m)
    c_stride = in_pix * 32
    c0_off = (sp.in_c0 // 32) * c_stride
    split_chunks = n_chunks > 1 and c_stride > MAX_SHIM_STRIDE
    base_row = blk * N_ROWS * m + row_off_mult * m

    def emit(buf_base, pix0, row_step_pix, pix_step_pix):
        return _a_walk_emit(
            buf_base, c0_off, pix0, row_step_pix, pix_step_pix,
            n_chunks, n_rows, strip, c_stride, split_chunks,
        )

    if sp.kind == "t":
        return [
            w
            for dy in range(3)
            for w in emit(sp.in_base, L["q0"] + (dy - 1) * L["Wp"] - 1 + base_row, m, 1)
        ]
    if sp.kind == "s":
        return [
            w
            for dy in range(3)
            for parity in (0, 1)
            for w in emit(
                sp.in_base if dy == 1 else sp.ib2,
                2 * base_row + (L["Wp_in"] if dy == 2 else 0) + parity,
                2 * m,
                2,
            )
        ]
    return emit(sp.in_base, L["q0"] + base_row, m, 1)


def half_is_spill(sp, m, blk, half_idx):
    """Whether 2-row half `half_idx` of M-block `blk` starts past valid `hwp`."""
    return half_idx == 1 and blk * N_ROWS * m + 2 * m >= layer_geo(sp, m)["hwp"]


def a_walks_half(sp, m, blk, half_idx):
    """Shim fills of one 2-row half (`half_idx` in 0, 1) of an M-block in NC32HW."""
    if half_is_spill(sp, m, blk, half_idx):
        return []
    return _a_walks_nc32hw(sp, m, blk, 2, 2 * half_idx)


def a_walks_half_batch(sp, m, mb0, n_groups, batch_steps, half_idx):
    """Batched shim fills of one 2-row half across `batch_steps` consecutive steps."""
    if half_idx == 1:
        while batch_steps > 0 and half_is_spill(
            sp, m, mb0 + (batch_steps - 1) * n_groups, 1
        ):
            batch_steps -= 1
        if batch_steps <= 0:
            return []
        if batch_steps == 1:
            return a_walks_half(sp, m, mb0, half_idx)
    if sp.kind == "p" and sp.Cin == 32 and 1 < batch_steps <= 64:
        step_stride = n_groups * N_ROWS * m * 32
        if step_stride <= MAX_SHIM_STRIDE:
            L = layer_geo(sp, m)
            strip = strip_pixels(m)
            in_pix = pix_count(sp.H, "shr", m)
            c0_off = (sp.in_c0 // 32) * in_pix * 32
            pix0 = L["q0"] + mb0 * N_ROWS * m + 2 * half_idx * m
            return [
                (
                    sp.in_base + c0_off + pix0 * 32,
                    (batch_steps, 2, strip, 32),
                    (step_stride, m * 32, 32, 1),
                )
            ]
    return [
        w
        for s in range(batch_steps)
        for w in a_walks_half(sp, m, mb0 + s * n_groups, half_idx)
    ]


def a_walks(sp, m, blk, rows_per=None, rn_col=1):
    """Shim fills of all 4 core rows for one M-block in NC32HW."""
    _ = rows_per, rn_col
    return _a_walks_nc32hw(sp, m, blk, N_ROWS, 0)


def b_walk(sp, lc, g, rn_col, k=32, n=32):
    """Shim fill of one column's weight + bias tiles for one M-block (legacy flat B)."""
    k_tiles = (sp.K + k) // k
    off = sp.w_off + lc * n
    if rn_col > 1:
        return (off, (rn_col, k_tiles, k, n), (g * n, k * sp.N, sp.N, 1))
    return (off, (k_tiles, k, n), (k * sp.N, sp.N, 1))


MAX_BD_DIM = 1023


def b_walks_pass(sp, lc, g, rn_col, a_pass, k=32, n=32, max_rn=MAX_RN):
    """Contiguous shim fill(s) of one `(lc, a_pass)` weight + bias slice from W."""
    k_tiles = sp.K // k
    n_tiles = sp.N // n
    rn_p = min(max_rn, rn_col - a_pass * max_rn)
    prior = sum((n_tiles - lc0 + g - 1) // g for lc0 in range(lc)) + a_pass * max_rn
    off = sp.w_off + prior * (k_tiles + 1) * k * n
    rem = (k_tiles + 1) * rn_p
    walks = []
    while rem > 0:
        chunk = min(MAX_BD_DIM, rem)
        walks.append((off, (chunk, k, n), (k * n, n, 1)))
        off += chunk * k * n
        rem -= chunk
    return walks


def b_walk_pass(sp, lc, g, rn_col, a_pass, k=32, n=32, max_rn=MAX_RN):
    """Single-walk slice helper; callers with wide K should use `b_walks_pass`."""
    walks = b_walks_pass(sp, lc, g, rn_col, a_pass, k, n, max_rn)
    if len(walks) != 1:
        raise ValueError(
            f"B pass requires {len(walks)} BDs; call b_walks_pass instead"
        )
    return walks[0]


def b_walk_batch(sp, lc, g, rn_col, a_pass, batch_steps, k=32, n=32, max_rn=MAX_RN):
    """Single-BD repeated B fill across `batch_steps` consecutive steps when valid."""
    walks = b_walks_pass(sp, lc, g, rn_col, a_pass, k, n, max_rn)
    if len(walks) == 1 and 1 < batch_steps <= 64:
        off, sizes, _strides = walks[0]
        return [(off, (batch_steps, sizes[0], k, n), (0, k * n, n, 1))]
    return walks * batch_steps


def c_walks_pass(sp, m, mb, lc, g, rn_col, a_pass, n=32, max_rn=MAX_RN):
    """Shim drain walk(s) in NC32HW for one `(lc, a_pass)` slice at M-block `mb`."""
    L = layer_geo(sp, m)
    out_pix = pix_count(sp.level, sp.lay, m)
    c_stride = out_pix * 32
    rn_p = min(max_rn, rn_col - a_pass * max_rn)
    cb0 = (sp.out_c0 // 32) + lc + a_pass * max_rn * g
    pix0 = L["q0"] + mb * N_ROWS * m
    if rn_p == 1:
        return [(sp.out_base + cb0 * c_stride + pix0 * 32, (N_ROWS * m, n), (n, 1))]
    if g * c_stride <= MAX_SHIM_STRIDE:
        return [
            (
                sp.out_base + cb0 * c_stride + pix0 * 32,
                (rn_p, N_ROWS * m, n),
                (g * c_stride, n, 1),
            )
        ]
    return [
        (sp.out_base + (cb0 + q * g) * c_stride + pix0 * 32, (N_ROWS * m, n), (n, 1))
        for q in range(rn_p)
    ]


def c_walks_batch(
    sp, m, mb0, n_groups, batch_steps, lc, g, rn_col, a_pass, n=32, max_rn=MAX_RN
):
    """Single-BD batched C drain across `batch_steps` consecutive steps when valid."""
    if 1 < batch_steps <= 64:
        step_stride = n_groups * N_ROWS * m * 32
        if step_stride <= MAX_SHIM_STRIDE:
            L = layer_geo(sp, m)
            out_pix = pix_count(sp.level, sp.lay, m)
            c_stride = out_pix * 32
            rn_p = min(max_rn, rn_col - a_pass * max_rn)
            cb0 = (sp.out_c0 // 32) + lc + a_pass * max_rn * g
            pix0 = L["q0"] + mb0 * N_ROWS * m
            if rn_p == 1:
                return [
                    (
                        sp.out_base + cb0 * c_stride + pix0 * 32,
                        (batch_steps, N_ROWS * m, n),
                        (step_stride, n, 1),
                    )
                ]
            if g * c_stride <= MAX_SHIM_STRIDE:
                return [
                    (
                        sp.out_base + cb0 * c_stride + pix0 * 32,
                        (batch_steps, rn_p, N_ROWS * m, n),
                        (step_stride, g * c_stride, n, 1),
                    )
                ]
    return [
        w
        for s in range(batch_steps)
        for w in c_walks_pass(
            sp, m, mb0 + s * n_groups, lc, g, rn_col, a_pass, n, max_rn
        )
    ]


def layer_act_ranges(sp, m):
    """Return ``(in_ranges, out_range)`` in ACT arena elements for hazard checks."""
    out_pix = pix_count(sp.level, sp.lay, m)
    out_range = (
        sp.out_base + (sp.out_c0 // 32) * out_pix * 32,
        sp.out_base + ((sp.out_c0 + sp.N) // 32) * out_pix * 32,
    )
    if sp.in_buf != 1:
        return (), out_range
    in_pix = plane_pix(sp.H, m) if sp.kind == "s" else pix_count(sp.H, "shr", m)
    c0_off = (sp.in_c0 // 32) * in_pix * 32
    c_span = (sp.Cin // 32) * in_pix * 32
    in_ranges = ((sp.in_base + c0_off, sp.in_base + c0_off + c_span),)
    if sp.kind == "s":
        in_ranges = in_ranges + (
            (sp.ib2 + c0_off, sp.ib2 + c0_off + c_span),
        )
    return in_ranges, out_range


def ranges_overlap(ra, rb):
    """Whether two half-open ACT element ranges `[lo, hi)` intersect."""
    return ra[0] < rb[1] and rb[0] < ra[1]


def c_walk_col(sp, m, mb, lc, g, rn_col, n=32):
    """Legacy wrapper: first C drain walk in NC32HW."""
    return c_walks_pass(sp, m, mb, lc, g, rn_col, 0, n, max_rn=rn_col)[0]


def c_walk_pass(sp, m, mb, lc, g, rn_col, a_pass, n=32, max_rn=MAX_RN):
    """First C drain walk in NC32HW; callers should iterate `c_walks_pass`."""
    return c_walks_pass(sp, m, mb, lc, g, rn_col, a_pass, n, max_rn)[0]


def walk_bounds(offset, sizes, strides):
    """(lowest, highest) element touched by a walk."""
    lo = offset + sum(min(0, (sz - 1) * st) for sz, st in zip(sizes, strides))
    hi = offset + sum(max(0, (sz - 1) * st) for sz, st in zip(sizes, strides))
    return lo, hi


def _check_bd_dims(sizes, strides=None):
    if len(sizes) > 4:
        return f"walk has {len(sizes)} dimensions (> 4)"
    s4 = (1,) * (4 - len(sizes)) + tuple(sizes)
    if s4[0] > 64:
        return f"outer repeat dim {s4[0]} exceeds shim BD limit 64"
    if any(v > 1023 for v in s4[1:]):
        return f"inner dims {s4[1:]} exceed shim BD limit 1023"
    if strides is not None:
        for sz, st in zip(sizes, strides):
            if sz > 1 and (st < 0 or st > MAX_SHIM_STRIDE):
                return f"stride {st} exceeds shim BD limit {MAX_SHIM_STRIDE}"
    return None


def _check_layer_shapes(sp):
    errs = []
    if sp.in_c0 % 32 or sp.out_c0 % 32:
        errs.append("channel offsets must be multiples of 32 for NC32HW")
    if sp.in_c0 + sp.Cin > sp.in_P and sp.kind != "s":
        errs.append(
            f"input channels [{sp.in_c0}, {sp.in_c0 + sp.Cin}) exceed pitch {sp.in_P}"
        )
    if sp.kind == "s" and sp.in_c0 + sp.Cin > sp.in_P:
        errs.append("plane channels exceed the plane pitch")
    if sp.N <= 0 or sp.N % 32 != 0:
        errs.append(f"N={sp.N} must be a positive multiple of 32")
        return errs, False
    used_cols = -(-sp.Nreal // 32) * 32
    if sp.N < used_cols:
        errs.append(f"N={sp.N} smaller than padded Nreal={used_cols}")
    if sp.out_c0 + sp.N > sp.out_P:
        errs.append(
            f"drained span [{sp.out_c0}, {sp.out_c0 + sp.N}) "
            f"exceeds output pitch {sp.out_P}"
        )
    return errs, True


def _check_walk(off, sizes, strides, limit, bd_label, bounds_label, errs):
    bd_err = _check_bd_dims(sizes, strides)
    if bd_err:
        errs.append(f"{bd_label}: {bd_err}")
    lo, hi = walk_bounds(off, sizes, strides)
    if lo < 0 or hi >= limit:
        errs.append(f"{bounds_label} [{lo}, {hi}] vs {limit}")
        return False
    return True


def _check_mb_walks(sp, m, src_n, act_elems, col, mb, lc, g, rn_col, n_passes, errs):
    for half_idx in (0, 1):
        for off, sizes, strides in a_walks_half(sp, m, mb, half_idx):
            if not _check_walk(
                off, sizes, strides, src_n,
                f"A walk mb {mb} col {col}",
                f"A walk out of bounds: mb {mb} col {col}",
                errs,
            ):
                break
    for a_pass in range(n_passes):
        for off, sizes, strides in c_walks_pass(
            sp, m, mb, lc, g, rn_col, a_pass, 32, MAX_RN
        ):
            _check_walk(
                off, sizes, strides, act_elems,
                f"C drain mb {mb} col {col} pass {a_pass}",
                f"C drain out of bounds: mb {mb} col {col} pass {a_pass}",
                errs,
            )


def _check_col_walks(
    sp, m, src_n, w_elems, act_elems, col, entry, g, n_groups, max_rn, errs
):
    gr, lc, rn_col, my_m_blks = entry
    if my_m_blks == 0:
        return
    n_passes = -(-rn_col // max_rn)
    for a_pass in range(n_passes):
        for off, sizes, strides in b_walks_pass(
            sp, lc, g, rn_col, a_pass, 32, 32, max_rn
        ):
            _check_walk(
                off, sizes, strides, w_elems,
                f"B walk col {col} pass {a_pass}",
                f"B walk out of bounds: col {col} pass {a_pass}",
                errs,
            )
    for mb_idx in range(my_m_blks):
        _check_mb_walks(
            sp, m, src_n, act_elems, col, gr + mb_idx * n_groups,
            lc, g, rn_col, n_passes, errs,
        )


def check_layer(sp, m, a_elems, w_elems, act_elems, n_cols=4, max_rn=MAX_RN):
    """Static legality of one layer's address walks (hardware-free)."""
    errs, ok = _check_layer_shapes(sp)
    if not ok:
        return errs
    src_n = a_elems if sp.in_buf == 0 else act_elems
    g, n_groups, sched, _pp = pair_schedule(sp, m, 32, n_cols, max_rn)
    for col, entry in enumerate(sched):
        _check_col_walks(
            sp, m, src_n, w_elems, act_elems, col, entry, g, n_groups, max_rn, errs
        )
    return errs
