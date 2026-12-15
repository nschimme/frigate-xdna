"""Differential tests for the hostpass.c block-copy fast paths (NC32HW layout).

The references here are written independently from the documented per-pixel
semantics of hostpass.c (the store_px loop: for each destination pixel in
row-major order, channel i takes source channel cmap[i] or zero, read before
write; pooling in float32 with bf16 round-trip in C's operation order). They
never call into the C library, and float32 payloads (including NaN/Inf bits)
are preserved exactly, so aliasing and NaN semantics are mirrored, not
approximated. Planted-bug mutations prove the tests detect guard violations.

env: none beyond gcc (skipped without it).
"""

import ctypes
import os
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

import numpy as np

_src = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "src",
        "frigate_xdna",
        "backends",
        "xdna1",
    )
)
_C_PATH = os.path.join(_src, "hostpass.c")
_GCC_FLAGS = ("-O3", "-march=x86-64-v3", "-ffp-contract=off", "-shared", "-fPIC")

HAVE_GCC = shutil.which("gcc") is not None


class Map(ctypes.Structure):
    _fields_ = [
        ("base", ctypes.c_long),
        ("pix", ctypes.c_long),
        ("c0", ctypes.c_long),
        ("o", ctypes.c_long),
        ("lvl", ctypes.c_int),
        ("wp", ctypes.c_int),
        ("w", ctypes.c_int),
    ]


def _pix_ch(m, ch, y, x):
    return (
        m.base
        + ((m.c0 // 32 + ch // 32) * m.pix + m.o + y * m.wp + x) * 32
        + (ch & 31)
    )


def _mk(base, pix, c0, o, lvl, wp, w):
    return Map(base, pix, c0, o, lvl, wp, w)


def _f32(bits_u16):
    """np.float32 carrying the exact payload of a bf16 bit pattern."""
    return (np.array([bits_u16], np.uint32) << np.uint32(16)).view(np.float32)[0]


def _bits_f32(f):
    """bf16 u16 bits of an np.float32, with C's f2bf rounding."""
    u = np.array([f], np.float32).view(np.uint32)[0]
    u = u + (np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1)))
    return int(u >> np.uint32(16))


def _f2bf_arr(f32):
    u = np.asarray(f32, np.float32).view(np.uint32)
    u = u + (np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1)))
    return (u >> np.uint32(16)).astype(np.uint16)


def _patterns(n, seed):
    rng = np.random.default_rng(seed)
    return [
        np.zeros(n, np.uint16),
        np.full(n, 0x7FFF, np.uint16),
        rng.integers(0, 1 << 16, n).astype(np.uint16),
        np.tile(np.array([0x0000, 0x7FFF], np.uint16), (n + 1) // 2)[:n],
        _f2bf_arr(rng.uniform(-4.0, 4.0, n).astype(np.float32)),
    ]


def _hi(m):
    nc = (m.w + 31) // 32
    return m.base + (m.c0 // 32 + nc) * m.pix * 32


def _arena_n(s, d):
    return max(_hi(s), _hi(d)) + 64


def _load(so):
    lib = ctypes.CDLL(so)
    lib.hp_resize.restype = None
    lib.hp_copy.restype = None
    lib.hp_maxpool.restype = ctypes.c_int
    lib.hp_avgpool.restype = ctypes.c_int
    lib.hp_planes.restype = None
    return lib


def _build(src_text=None):
    d = tempfile.mkdtemp(prefix="hp-fastpath-")
    src = os.path.join(d, "hostpass.c")
    if src_text is None:
        with open(_C_PATH) as f:
            src_text = f.read()
    with open(src, "w") as f:
        f.write(src_text)
    so = os.path.join(d, "libhostpass.so")
    subprocess.check_call(["gcc", *_GCC_FLAGS, src, "-o", so, "-lm"])
    return _load(so)


# --------------------------------------------------------------- references


def _store_from_arena(a, s, d, cmap, sy, sx, dy, dx):
    vals = [a[_pix_ch(s, ch, sy, sx)] if ch >= 0 else 0 for ch in cmap]
    for i, v in enumerate(vals):
        a[_pix_ch(d, i, dy, dx)] = v


def _ref_resize(a0, s, d, cmap, scale):
    a = a0.copy()
    for y in range(d.lvl):
        for x in range(d.lvl):
            _store_from_arena(a, s, d, cmap, y // scale, x // scale, y, x)
    return a


def _ref_copy(a0, s, d, cmap):
    return _ref_resize(a0, s, d, cmap, 1)


def _ref_maxpool(a0, s, d, cmap, k, stride, pad):
    Ls, Ld, w = s.lvl, d.lvl, s.w
    a = a0.copy()
    rows = []
    for y in range(Ls):
        row = []
        for ox in range(Ld):
            xc = ox * stride - pad
            x0 = xc if xc > 0 else 0
            x1 = xc + k - 1
            if x1 >= Ls:
                x1 = Ls - 1
            t = [_f32(a0[_pix_ch(s, c, y, x0)]) for c in range(w)]
            for xx in range(x0 + 1, x1 + 1):
                for c in range(w):
                    v = _f32(a0[_pix_ch(s, c, y, xx)])
                    if v > t[c]:
                        t[c] = v
            row.append(t)
        rows.append(row)
    for oy in range(Ld):
        yc = oy * stride - pad
        y0 = yc if yc > 0 else 0
        y1 = yc + k - 1
        if y1 >= Ls:
            y1 = Ls - 1
        for ox in range(Ld):
            m = list(rows[y0][ox])
            for yy in range(y0 + 1, y1 + 1):
                t = rows[yy][ox]
                for c in range(w):
                    if t[c] > m[c]:
                        m[c] = t[c]
            vals = [_bits_f32(np.float32(v)) for v in m]
            for i in range(d.w):
                c = cmap[i]
                a[_pix_ch(d, i, oy, ox)] = vals[c] if 0 <= c < len(vals) else 0
    return a


def _ref_avgpool(a0, s, d, cmap):
    Ld, w = d.lvl, s.w
    a = a0.copy()
    with np.errstate(invalid="ignore", over="ignore"):
        for y in range(Ld):
            for x in range(Ld):
                vals = []
                for c in range(w):
                    p00 = _f32(a[_pix_ch(s, c, y, x)])
                    p10 = _f32(a[_pix_ch(s, c, y + 1, x)])
                    p01 = _f32(a[_pix_ch(s, c, y, x + 1)])
                    p11 = _f32(a[_pix_ch(s, c, y + 1, x + 1)])
                    total = ((p00 + p10) + p01) + p11
                    vals.append(_bits_f32(np.float32(total * np.float32(0.25))))
                for i in range(d.w):
                    ch = cmap[i]
                    a[_pix_ch(d, i, y, x)] = vals[ch] if 0 <= ch < len(vals) else 0
    return a


def _ref_planes_avg(a0, s, e_off, o_off, plane_pix, wpin):
    H_even = wpin - 2
    H = s.lvl
    nc = (s.w + 31) // 32
    a = a0.copy()
    with np.errstate(invalid="ignore", over="ignore"):
        for cb in range(nc):
            cw = min(32, s.w - cb * 32)
            for part in (0, 1):
                base_p = e_off if part == 0 else o_off
                p_cb = base_p + cb * plane_pix * 32
                for k in range(part, H_even // 2 + part):
                    y = 2 * k if part == 0 else 2 * k - 1
                    dst = p_cb + k * wpin * 32
                    for x in range(H_even):
                        d = dst + (x + 1) * 32
                        if y >= H - 1 or x >= H - 1:
                            a[d : d + cw] = 0
                        else:
                            for c in range(cw):
                                ch = cb * 32 + c
                                p00 = _f32(a[_pix_ch(s, ch, y, x)])
                                p10 = _f32(a[_pix_ch(s, ch, y + 1, x)])
                                p01 = _f32(a[_pix_ch(s, ch, y, x + 1)])
                                p11 = _f32(a[_pix_ch(s, ch, y + 1, x + 1)])
                                total = ((p00 + p10) + p01) + p11
                                val = np.float32(total * np.float32(0.25))
                                a[d + c] = _bits_f32(val)
    return a


# ------------------------------------------------------------------ runner


def _run(lib, kind, a0, s, d, cmap, params):
    a = a0.copy()
    ap = a.ctypes.data_as(ctypes.c_void_p)
    cp = np.asarray(cmap, np.int32).ctypes.data_as(ctypes.c_void_p)
    if kind == "resize":
        lib.hp_resize(ap, s, d, cp, params["scale"])
    elif kind == "copy":
        lib.hp_copy(ap, s, d, cp)
    elif kind == "maxpool":
        tmp = np.zeros(s.lvl * d.lvl * s.w + 16, np.float32)
        rc = lib.hp_maxpool(
            ap, s, d, cp, tmp.ctypes.data_as(ctypes.c_void_p),
            params["k"], params["stride"], params["pad"],
        )
        assert rc == 0, f"hp_maxpool rc={rc}"
    elif kind == "avgpool":
        rc = lib.hp_avgpool(ap, s, d, cp)
        assert rc == 0, f"hp_avgpool rc={rc}"
    else:
        raise AssertionError(kind)
    return a


def _expected(kind, a0, s, d, cmap, params):
    if kind == "resize":
        return _ref_resize(a0, s, d, list(cmap), params["scale"])
    if kind == "copy":
        return _ref_copy(a0, s, d, list(cmap))
    if kind == "maxpool":
        kp = params["k"]
        return _ref_maxpool(a0, s, d, list(cmap), kp, params["stride"], params["pad"])
    if kind == "avgpool":
        return _ref_avgpool(a0, s, d, list(cmap))
    raise AssertionError(kind)


def _check(lib, kind, s, d, cmap, params, seed, patterns=5):
    """Run one scenario against every adversarial pattern; whole-arena equality
    against the independent reference (stray writes included)."""
    n = _arena_n(s, d)
    for pi, pat in enumerate(_patterns(n, seed)[:patterns]):
        a0 = pat.copy()
        got = _run(lib, kind, a0, s, d, cmap, params)
        want = _expected(kind, a0, s, d, cmap, params)
        if not np.array_equal(got, want):
            bad = int((got != want).sum())
            return False, f"{kind} pattern {pi}: {bad} of {n} elements differ"
    return True, ""


def _identity(w):
    return np.arange(w, dtype=np.int32)


def _perm(w, seed):
    rng = np.random.default_rng(seed)
    return rng.permutation(w).astype(np.int32)


def _with_holes(w, seed):
    cmap = _perm(w, seed)
    rng = np.random.default_rng(seed + 1)
    for i in rng.choice(w, size=max(1, w // 4), replace=False):
        cmap[i] = -1
    return cmap


def _pix_sz(lvl, wp, o):
    return o + lvl * wp + 4


@unittest.skipUnless(HAVE_GCC, "needs gcc")
class TestHostPassFastPath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = _build()

    def test_resize_identity_disjoint_sweep(self):
        for scale in (1, 2, 3, 4):
            for slvl in (1, 2, 3, 5):
                for w in (1, 16, 32, 64):
                    dlvl = slvl * scale
                    spix = _pix_sz(slvl, slvl + 3, 5)
                    dpix = _pix_sz(dlvl, dlvl + 2, 9)
                    s = _mk(1000, spix, 0, 5, slvl, slvl + 3, w)
                    d = _mk(50000, dpix, 32, 9, dlvl, dlvl + 2, w)
                    ok, why = _check(
                        self.lib, "resize", s, d, _identity(w),
                        {"scale": scale}, seed=scale * 100 + slvl * 10 + w,
                    )
                    self.assertTrue(ok, why)

    def test_resize_same_grid_disjoint_is_fast_and_exact(self):
        for w in (32, 64):
            dpix = _pix_sz(8, 10, 7)
            s = _mk(4096, dpix, 0, 7, 4, 10, w)
            d1 = _mk(4096, dpix, w, 7, 4, 10, w)
            ok, why = _check(
                self.lib, "resize", s, d1, _identity(w), {"scale": 1}, seed=w * 7
            )
            self.assertTrue(ok, why)
            d2 = _mk(4096, dpix, w, 7, 8, 10, w)
            ok, why = _check(
                self.lib, "resize", s, d2, _identity(w), {"scale": 2}, seed=w * 7 + 1
            )
            self.assertTrue(ok, why)

    def test_resize_overlap_falls_back_to_the_loop(self):
        for w in (32, 64):
            dpix = _pix_sz(8, 10, 3)
            s = _mk(4096, dpix, 0, 3, 4, 10, w)
            d = _mk(4096, dpix, 32 if w == 64 else 0, 3, 4, 10, w)
            ok, why = _check(
                self.lib, "resize", s, d, _identity(w), {"scale": 2}, seed=w
            )
            self.assertTrue(ok, why)
        pix = _pix_sz(4, 6, 2)
        s = _mk(1000, pix, 0, 2, 4, 6, 32)
        d = _mk(1000 + 3 * 32, pix, 0, 2, 4, 6, 32)
        ok, why = _check(
            self.lib, "resize", s, d, _identity(32), {"scale": 1}, seed=99
        )
        self.assertTrue(ok, why)

    def test_resize_nonidentity_cmap(self):
        for w in (4, 16, 33):
            spix = _pix_sz(4, 6, 4)
            dpix = _pix_sz(4, 6, 8)
            s = _mk(1000, spix, 0, 4, 4, 6, w)
            d = _mk(90000, dpix, 32, 8, 4, 6, w)
            for cmap in (_perm(w, w), _with_holes(w, w)):
                ok, why = _check(
                    self.lib, "resize", s, d, cmap,
                    {"scale": 2}, seed=w + int(cmap[0]),
                )
                self.assertTrue(ok, why)

    def test_copy_family(self):
        w = 32
        pix = _pix_sz(4, 6, 5)
        s_dis = _mk(1000, pix, 0, 2, 4, 6, w)
        d_dis = _mk(70000, pix, 32, 5, 4, 6, w)
        ok, why = _check(self.lib, "copy", s_dis, d_dis, _identity(w), {}, seed=1)
        self.assertTrue(ok, why)
        s_grid = _mk(4096, pix, 0, 3, 4, 6, w)
        d_grid = _mk(4096, pix, w, 3, 4, 6, w)
        ok, why = _check(self.lib, "copy", s_grid, d_grid, _identity(w), {}, seed=2)
        self.assertTrue(ok, why)
        d_ovl = _mk(4096, pix, 0, 3, 4, 6, 64)
        s_ovl = _mk(4096, pix, 32, 3, 4, 6, 64)
        ok, why = _check(self.lib, "copy", s_ovl, d_ovl, _identity(64), {}, seed=3)
        self.assertTrue(ok, why)
        ok, why = _check(
            self.lib, "copy", s_dis, d_dis, _with_holes(w, 5), {}, seed=4
        )
        self.assertTrue(ok, why)

    def test_maxpool_sweep(self):
        for k in (3, 5):
            for stride in (1, 2):
                for pad in (0, 1, 2):
                    for slvl in (2, 4, 6):
                        dlvl = (slvl + 2 * pad - k) // stride + 1
                        if dlvl < 1:
                            continue
                        for w in (1, 32, 64):
                            params = {"k": k, "stride": stride, "pad": pad}
                            pix = _pix_sz(max(slvl, dlvl), max(slvl, dlvl) + 1, 6)
                            s = _mk(8192, pix, 0, 6, slvl, slvl + 1, w)
                            d = _mk(
                                8192, pix, (w + 31) // 32 * 32, 6, dlvl, dlvl + 1, w
                            )
                            seed = k * 1000 + stride * 100 + pad * 10 + slvl + w
                            ok, why = _check(
                                self.lib, "maxpool", s, d, _identity(w),
                                params, patterns=3, seed=seed,
                            )
                            self.assertTrue(ok, why)
                            s2 = _mk(1000, pix, 32, 3, slvl, slvl + 1, w)
                            d2 = _mk(60000, pix, 0, 4, dlvl, dlvl + 1, w)
                            ok, why = _check(
                                self.lib, "maxpool", s2, d2, _identity(w),
                                params, patterns=3, seed=w + k,
                            )
                            self.assertTrue(ok, why)
                            d3 = _mk(8192, pix, 0, 6, dlvl, dlvl + 1, w)
                            ok, why = _check(
                                self.lib, "maxpool", s, d3, _identity(w),
                                params, patterns=3, seed=w + pad,
                            )
                            self.assertTrue(ok, why)
                            ok, why = _check(
                                self.lib, "maxpool", s2, d2, _perm(w, w + k),
                                params, patterns=3, seed=w * 3,
                            )
                            self.assertTrue(ok, why)

    def test_avgpool_sweep(self):
        for slvl in (2, 4, 5):
            for w in (1, 32, 64):
                dlvl = slvl - 1
                pix = _pix_sz(slvl, slvl + 1, 5)
                s = _mk(8192, pix, 0, 5, slvl, slvl + 1, w)
                d = _mk(8192, pix, (w + 31) // 32 * 32, 5, dlvl, dlvl, w)
                ok, why = _check(
                    self.lib, "avgpool", s, d, _identity(w), {},
                    patterns=3, seed=slvl * 100 + w,
                )
                self.assertTrue(ok, why)
                dpix = _pix_sz(dlvl, dlvl, 7)
                s2 = _mk(2000, pix, 0, 2, slvl, slvl + 1, w)
                d2 = _mk(80000, dpix, 32, 7, dlvl, dlvl, w)
                ok, why = _check(
                    self.lib, "avgpool", s2, d2, _perm(w, slvl + w), {},
                    patterns=3, seed=w,
                )
                self.assertTrue(ok, why)
                d3 = _mk(8192, pix, 0, 5, dlvl, dlvl, w)
                ok, why = _check(
                    self.lib, "avgpool", s, d3, _identity(w), {},
                    patterns=3, seed=w + 1,
                )
                self.assertTrue(ok, why)

    def test_pools_from_a_wider_source_stay_inside_the_destination(self):
        """A pool after an Add can read more channels than it stores."""
        sent = 0x5A5A
        for kind in ("avgpool", "maxpool"):
            lvl = 4
            spix = _pix_sz(lvl + 1, lvl + 2, 9)
            dpix = _pix_sz(lvl, lvl + 2, 9)
            s = _mk(1000, spix, 0, 9, lvl, lvl + 2, 64)
            d = _mk(1000 + 2 * spix * 32 + 500, dpix, 0, 9, lvl, lvl + 2, 32)
            a = np.zeros(d.base + 4 * dpix * 32, np.uint16)
            after = d.base + dpix * 32  # the next channel block of the output
            a[after:] = sent
            cmap = _identity(32)
            ap = a.ctypes.data_as(ctypes.c_void_p)
            cp = cmap.ctypes.data_as(ctypes.c_void_p)
            if kind == "avgpool":
                self.assertEqual(self.lib.hp_avgpool(ap, s, d, cp), 0)
            else:
                tmp = np.zeros(lvl * lvl * 64, np.float32)
                tp = tmp.ctypes.data_as(ctypes.c_void_p)
                self.assertEqual(
                    self.lib.hp_maxpool(ap, s, d, cp, tp, 2, 1, 0), 0)
            self.assertTrue((a[after:] == sent).all(), kind)

    def test_image_pass_tells_a_failed_allocation_from_a_bad_tensor(self):
        from frigate_xdna.backends.xdna1 import hostpass

        hp = mock.Mock(kind="im2col_img", info=dict(
            level=4, src_level=4, base=0, o=0, wp=4, pitch=32))
        img = np.zeros((3, 4, 4), np.float32)
        runner = hostpass.HostPasses.__new__(hostpass.HostPasses)
        runner.ap, runner.L = None, mock.Mock()
        for rc, error in ((-1, ValueError), (-2, MemoryError)):
            runner.L.hp_im2col_img_chw_checked.return_value = rc
            with self.assertRaises(error):
                runner.run_planes_img_chw_checked(hp, img)
        runner.L.hp_im2col_img_chw.return_value = -2
        with self.assertRaises(MemoryError):
            runner.run(hp, img_chw=img)

    def test_pool_w_above_stack_limit_uses_malloc_path(self):
        w = 2049
        pix = _pix_sz(2, 3, 5)
        s = _mk(1000, pix, 0, 2, 2, 3, w)
        d_mp = _mk(900000, pix, 32, 5, 2, 2, w)
        ok, why = _check(
            self.lib, "maxpool", s, d_mp, _identity(w),
            {"k": 3, "stride": 1, "pad": 1}, patterns=2, seed=7,
        )
        self.assertTrue(ok, why)
        d_avg = _mk(900000, pix, 32, 5, 1, 1, w)
        ok, why = _check(
            self.lib, "avgpool", s, d_avg, _identity(w), {}, patterns=2, seed=8
        )
        self.assertTrue(ok, why)

    def test_resize_shifted_and_padded_sweep(self):
        for scale in (1, 2, 4):
            for slvl in (2, 4):
                dlvl = slvl * scale
                spix = _pix_sz(slvl, slvl + 2, 5)
                dpix = _pix_sz(dlvl, dlvl + 2, 7)
                s = _mk(1000, spix, 0, 5, slvl, slvl + 2, 96)
                d = _mk(200000, dpix, 32, 7, dlvl, dlvl + 2, 64)
                cases = ((0, 48), (0, 30), (16, 48), (24, 40), (31, 64), (32, 32))
                for shift, valid in cases:
                    cmap = np.full(64, -1, dtype=np.int32)
                    cmap[:valid] = np.arange(shift, shift + valid, dtype=np.int32)
                    ok, why = _check(
                        self.lib, "resize", s, d, cmap, {"scale": scale},
                        seed=scale * 1000 + slvl * 100 + shift + valid,
                    )
                    self.assertTrue(ok, f"shift={shift} valid={valid}: {why}")

    def test_resize_shifted_overlap_falls_back(self):
        pix = _pix_sz(8, 10, 4)
        s = _mk(4096, pix, 0, 4, 4, 10, 96)
        d = _mk(4096, pix, 32, 4, 8, 10, 64)
        cmap = np.full(64, -1, dtype=np.int32)
        cmap[:48] = np.arange(16, 64, dtype=np.int32)
        ok, why = _check(self.lib, "resize", s, d, cmap, {"scale": 2}, seed=303)
        self.assertTrue(ok, why)

    def test_planes_avg_bit_exact_sweep(self):
        for slvl in (4, 5, 8):
            h_even = slvl + 1 if slvl % 2 else slvl
            wpin = h_even + 2
            spix = _pix_sz(slvl, slvl + 1, 5)
            plane_pix = (h_even // 2 + 2) * wpin + 8
            for w in (32, 64):
                nc = (w + 31) // 32
                s = _mk(1000, spix, 0, 5, slvl, slvl + 1, w)
                e_off = _hi(s) + 64
                o_off = e_off + nc * plane_pix * 32
                n_arena = o_off + nc * plane_pix * 32 + 64
                for pi, pat in enumerate(_patterns(n_arena, slvl * 100 + w)):
                    a_got = pat.copy()
                    self.lib.hp_planes(
                        a_got.ctypes.data_as(ctypes.c_void_p),
                        s,
                        ctypes.c_long(e_off),
                        ctypes.c_long(o_off),
                        ctypes.c_long(plane_pix),
                        wpin,
                        1,
                    )
                    a_want = _ref_planes_avg(pat, s, e_off, o_off, plane_pix, wpin)
                    self.assertTrue(
                        np.array_equal(a_got, a_want),
                        f"slvl={slvl} w={w} pat={pi}: {(a_got != a_want).sum()} differ",
                    )


@unittest.skipUnless(HAVE_GCC, "needs gcc")
class TestPlantedBugsAreCaught(unittest.TestCase):
    """Each mutation breaks a guarantee the suite must notice; if a mutation
    passes, the corresponding test above is not exercising that path."""

    def _mutate(self, old, new):
        with open(_C_PATH) as f:
            text = f.read()
        self.assertEqual(text.count(old), 1, f"mutation anchor not unique: {old!r}")
        return _build(text.replace(old, new))

    def test_guard_removal_is_caught(self):
        lib = self._mutate("return shi <= dlo || dhi <= slo;", "return 1;")
        w = 64
        pix = _pix_sz(4, 6, 3)
        s = _mk(4096, pix, 0, 3, 4, 6, w)
        d = _mk(4096, pix, 32, 3, 4, 6, w)
        ok, _ = _check(lib, "resize", s, d, _identity(w), {"scale": 2}, seed=11)
        self.assertFalse(ok, "overlapping-chunk memcpy went undetected")

    def test_resize_source_off_by_one_is_caught(self):
        lib = self._mutate(
            "a + PIX32(s, cb, y / scale, x / scale)",
            "a + PIX32(s, cb, y / scale, (x + 1) / scale)",
        )
        w = 32
        spix = _pix_sz(4, 6, 2)
        dpix = _pix_sz(8, 10, 5)
        s = _mk(1000, spix, 0, 2, 4, 6, w)
        d = _mk(90000, dpix, 0, 5, 8, 10, w)
        ok, _ = _check(lib, "resize", s, d, _identity(w), {"scale": 2}, seed=12)
        self.assertFalse(ok, "wrong source pixel went undetected")

    def test_identity_first_channel_skip_is_caught(self):
        lib = self._mutate(
            "if (cmap[i] != i) {",
            "if (i > 0 && cmap[i] != i) {",
        )
        w = 32
        pix = _pix_sz(4, 6, 5)
        s = _mk(1000, pix, 0, 2, 4, 6, w)
        d = _mk(90000, pix, 0, 5, 4, 6, w)
        cmap = np.arange(w, dtype=np.int32)
        cmap[0] = 1
        ok, _ = _check(lib, "resize", s, d, cmap, {"scale": 1}, seed=13)
        self.assertFalse(ok, "non-identity cmap treated as identity went undetected")

    def test_shifted_overlap_guard_removal_is_caught(self):
        lib = self._mutate("return dhi <= slo || shi <= dlo;", "return 1;")
        pix = _pix_sz(8, 10, 4)
        s = _mk(4096, pix, 0, 4, 4, 10, 96)
        d = _mk(4096, pix, 32, 4, 8, 10, 64)
        cmap = np.full(64, -1, dtype=np.int32)
        cmap[:48] = np.arange(16, 64, dtype=np.int32)
        ok, _ = _check(lib, "resize", s, d, cmap, {"scale": 2}, seed=303)
        self.assertFalse(ok, "overlapping shifted resize went undetected")

    def test_shifted_tail_zero_skip_is_caught(self):
        old = (
            "if (cw < 32) {\n"
            "        memset(dst + cw, 0, (size_t)(32 - cw) * 2);\n"
            "    }"
        )
        lib = self._mutate(old, "if (cw < 0) { memset(dst, 0, 2); }")
        spix = _pix_sz(4, 6, 5)
        dpix = _pix_sz(8, 10, 7)
        s = _mk(1000, spix, 0, 5, 4, 6, 64)
        d = _mk(200000, dpix, 0, 7, 8, 10, 64)
        cmap = np.full(64, -1, dtype=np.int32)
        cmap[:48] = np.arange(16, 64, dtype=np.int32)
        ok, _ = _check(lib, "resize", s, d, cmap, {"scale": 2}, seed=304)
        self.assertFalse(ok, "unzeroed padding tail went undetected")


if __name__ == "__main__":
    unittest.main()
