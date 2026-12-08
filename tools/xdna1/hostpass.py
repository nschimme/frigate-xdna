"""ctypes front-end of hostpass.c: the plan's host passes run natively, in place on the bf16 arena (a uint16 numpy view of the mapped buffer)."""
import ctypes, os, subprocess, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan

_here = os.path.dirname(os.path.abspath(__file__))
MAX_POOL_CHANNELS = 2048     # stack buffers in hostpass.c (hp_maxpool)


class Map(ctypes.Structure):
    _fields_ = [("base", ctypes.c_long), ("pitch", ctypes.c_long), ("c0", ctypes.c_long), ("o", ctypes.c_long), ("lvl", ctypes.c_int), ("wp", ctypes.c_int), ("w", ctypes.c_int)]


def _lib(path=None):
    src = os.path.join(_here, "hostpass.c"); so = path or os.path.join(os.environ.get("HOSTPASS_BUILD", "/tmp"), "libhostpass.so")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        subprocess.check_call(["gcc", "-O3", "-march=x86-64-v3", "-ffp-contract=off", "-shared", "-fPIC", src, "-o", so])
    L = ctypes.CDLL(so)
    for f in ("hp_planes", "hp_planes_img", "hp_planes_img_chw", "hp_maxpool", "hp_resize", "hp_unpack"): getattr(L, f).restype = None
    return L


class HostPasses:
    def __init__(self, P, arena_u16):
        self.P, self.a, self.L = P, arena_u16, _lib()
        self.ap = arena_u16.ctypes.data_as(ctypes.c_void_p)
        self._tmp = None
        self.cache = {}

    def _map(self, tensor):
        s = self.P.slots[tensor]; r = self.P.regions[s.region]; g = plan.geo(s.level, "shr")
        return Map(r["base"], r["pitch"], s.c0, g["O"], s.level, g["Wp"], len(s.li))

    def _cmap(self, dst, src):
        key = (dst, src)
        if key not in self.cache:
            first = {}
            for i, l in enumerate(self.P.slots[src].li):
                if l >= 0 and l not in first: first[l] = i
            self.cache[key] = np.array([first.get(l, -1) if l >= 0 else -1 for l in self.P.slots[dst].li], np.int32)
        return self.cache[key]

    def run(self, hp, img_hwc=None, img_chw=None):
        """img_chw: contiguous float32 (3, H, H) (Frigate's layout, preferred); img_hwc: (H, H, 3)"""
        if hp.kind == "planes_img" and img_chw is not None:
            info = hp.info; assert img_chw.dtype == np.float32 and img_chw.flags["C_CONTIGUOUS"] and img_chw.shape == (3, info["level"], info["level"])
            self.L.hp_planes_img_chw(self.ap, img_chw.ctypes.data_as(ctypes.c_void_p), info["level"], info["E"], info["O"], info["level"] + 2, info["pitch"]); return
        if hp.kind == "planes_img":
            info = hp.info; img = np.ascontiguousarray(img_hwc, dtype=np.float32)
            self.L.hp_planes_img(self.ap, img.ctypes.data_as(ctypes.c_void_p), info["level"], info["E"], info["O"], info["level"] + 2, info["pitch"]); return
        if hp.kind.startswith("planes"):
            info = hp.info; self.L.hp_planes(self.ap, self._map(hp.src), info["E"], info["O"], info["level"] + 2, int(hp.kind == "planes_avg")); return
        s, d = self._map(hp.src), self._map(hp.dst)
        if s.w > MAX_POOL_CHANNELS or d.w > MAX_POOL_CHANNELS:
            raise ValueError(f"host pass {hp.kind}: {max(s.w, d.w)} stored channels exceed the native buffer limit {MAX_POOL_CHANNELS}")
        cm = self._cmap(hp.dst, hp.src); cp = cm.ctypes.data_as(ctypes.c_void_p)
        if hp.kind == "maxpool":
            if self._tmp is None or self._tmp.size < s.lvl * s.lvl * s.w: self._tmp = np.zeros(s.lvl * s.lvl * s.w, np.float32)
            self.L.hp_maxpool(self.ap, s, d, cp, self._tmp.ctypes.data_as(ctypes.c_void_p))
        else:
            self.L.hp_resize(self.ap, s, d, cp)

    def unpack(self, tensor):
        """the head tensor as NCHW float32 (1, C, H, H)"""
        s = self.P.slots[tensor]; first = {}
        for i, l in enumerate(s.li):
            if l >= 0 and l not in first: first[l] = i
        lm = np.array([first.get(c, -1) for c in range(s.C)], np.int32); out = np.empty((1, s.C, s.level, s.level), np.float32)
        self.L.hp_unpack(self.ap, self._map(tensor), lm.ctypes.data_as(ctypes.c_void_p), s.C, out.ctypes.data_as(ctypes.c_void_p)); return out
