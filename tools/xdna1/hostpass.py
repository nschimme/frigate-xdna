"""ctypes front-end of hostpass.c: the plan's host passes run natively, in place on
the bf16 arena (a uint16 numpy view of the mapped buffer).
"""

import ctypes
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
MAX_POOL_CHANNELS = 2048  # stack buffers in hostpass.c (hp_maxpool)


class Map(ctypes.Structure):
    _fields_ = [
        ("base", ctypes.c_long),
        ("pitch", ctypes.c_long),
        ("c0", ctypes.c_long),
        ("o", ctypes.c_long),
        ("lvl", ctypes.c_int),
        ("wp", ctypes.c_int),
        ("w", ctypes.c_int),
    ]


def _lib(path=None):
    src = os.path.join(_here, "hostpass.c")
    so = path or os.path.join(
        os.environ.get("HOSTPASS_BUILD", "/tmp"), "libhostpass.so"
    )
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        subprocess.check_call(
            [
                "gcc",
                "-O3",
                "-march=x86-64-v3",
                "-ffp-contract=off",
                "-shared",
                "-fPIC",
                src,
                "-o",
                so,
            ]
        )
    lib = ctypes.CDLL(so)
    for fn in (
        "hp_planes",
        "hp_planes_img",
        "hp_planes_img_chw",
        "hp_maxpool",
        "hp_resize",
        "hp_unpack",
    ):
        getattr(lib, fn).restype = None
    return lib


class HostPasses:
    def __init__(self, P, arena_u16):
        self.P, self.a, self.L = P, arena_u16, _lib()
        self.ap = arena_u16.ctypes.data_as(ctypes.c_void_p)
        self._tmp = None
        self.cache = {}

    def _map(self, tensor):
        s = self.P.slots[tensor]
        r = self.P.regions[s.region]
        g = plan.geo(s.level, "shr")
        return Map(r["base"], r["pitch"], s.c0, g["O"], s.level, g["Wp"], len(s.li))

    def _cmap(self, dst, src):
        key = (dst, src)
        if key not in self.cache:
            first = {}
            for i, ch in enumerate(self.P.slots[src].li):
                if ch >= 0 and ch not in first:
                    first[ch] = i
            arr = np.array(
                [first.get(ch, -1) if ch >= 0 else -1 for ch in self.P.slots[dst].li],
                np.int32,
            )
            self.cache[key] = arr
        return self.cache[key]

    def run(self, hp, img_hwc=None, img_chw=None):
        """Run one host pass.

        img_chw: contiguous float32 (3, H, H) (Frigate's layout, preferred);
        img_hwc: (H, H, 3).
        """
        if hp.kind == "planes_img" and img_chw is not None:
            info = hp.info
            assert (
                img_chw.dtype == np.float32
                and img_chw.flags["C_CONTIGUOUS"]
                and img_chw.shape == (3, info["level"], info["level"])
            )
            self.L.hp_planes_img_chw(
                self.ap,
                img_chw.ctypes.data_as(ctypes.c_void_p),
                info["level"],
                info["E"],
                info["O"],
                info["level"] + 2,
                info["pitch"],
            )
            return
        if hp.kind == "planes_img":
            info = hp.info
            img = np.ascontiguousarray(img_hwc, dtype=np.float32)
            self.L.hp_planes_img(
                self.ap,
                img.ctypes.data_as(ctypes.c_void_p),
                info["level"],
                info["E"],
                info["O"],
                info["level"] + 2,
                info["pitch"],
            )
            return
        if hp.kind.startswith("planes"):
            info = hp.info
            self.L.hp_planes(
                self.ap,
                self._map(hp.src),
                info["E"],
                info["O"],
                info["level"] + 2,
                int(hp.kind == "planes_avg"),
            )
            return
        s, d = self._map(hp.src), self._map(hp.dst)
        if s.w > MAX_POOL_CHANNELS or d.w > MAX_POOL_CHANNELS:
            raise ValueError(
                f"host pass {hp.kind}: {max(s.w, d.w)} stored channels exceed "
                f"the native buffer limit {MAX_POOL_CHANNELS}"
            )
        cm = self._cmap(hp.dst, hp.src)
        cp = cm.ctypes.data_as(ctypes.c_void_p)
        if hp.kind == "maxpool":
            need = s.lvl * s.lvl * s.w
            if self._tmp is None or self._tmp.size < need:
                self._tmp = np.zeros(need, np.float32)
            self.L.hp_maxpool(
                self.ap, s, d, cp, self._tmp.ctypes.data_as(ctypes.c_void_p)
            )
        else:
            self.L.hp_resize(self.ap, s, d, cp)

    def unpack(self, tensor):
        """Return the head tensor as NCHW float32 (1, C, H, H)."""
        s = self.P.slots[tensor]
        first = {}
        for i, ch in enumerate(s.li):
            if ch >= 0 and ch not in first:
                first[ch] = i
        lm = np.array([first.get(c, -1) for c in range(s.C)], np.int32)
        out = np.empty((1, s.C, s.level, s.level), np.float32)
        self.L.hp_unpack(
            self.ap,
            self._map(tensor),
            lm.ctypes.data_as(ctypes.c_void_p),
            s.C,
            out.ctypes.data_as(ctypes.c_void_p),
        )
        return out
