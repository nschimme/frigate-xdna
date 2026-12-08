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
