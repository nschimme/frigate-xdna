"""ctypes front-end of hostpass.c: the plan's host passes run natively, in place on
the bf16 arena (a uint16 numpy view of the mapped buffer).
"""

import ctypes
import os
import subprocess

import numpy as np

from . import plan

_here = os.path.dirname(os.path.abspath(__file__))
MAX_POOL_CHANNELS = 2048  # stack fast-path limit in hostpass.c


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


class NonFiniteOutput(ValueError):
    """NaN/Inf in what the NPU produced. A device-side fault (the worker reports
    DEVICE_FAULT and exits), unlike a non-finite client input, which is a plain
    ValueError (INVALID_TENSOR)."""


def _check_alloc(rc):
    if rc != 0:
        raise MemoryError("hostpass pool: allocation failed")


GCC_FLAGS = ("-O3", "-march=x86-64-v3", "-ffp-contract=off", "-shared", "-fPIC")


def build(out):
    """Compile hostpass.c to `out` (the release build and the dev fallback)."""
    src = os.path.join(_here, "hostpass.c")
    subprocess.check_call(["gcc", *GCC_FLAGS, src, "-o", out, "-lm"])
    os.chmod(out, 0o755)  # independent of the caller's umask


def _private_dir(path):
    """Create/validate a directory only this user can write: the library
    built there is loaded into the worker, so it must not be plantable."""
    os.makedirs(path, mode=0o700, exist_ok=True)
    st = os.stat(path)
    if st.st_uid != os.getuid() or st.st_mode & 0o022:
        raise RuntimeError(
            f"{path} must be owned by this user and not group/world-writable"
        )
    return path


def _trusted(so):
    """The library is dlopen()ed into the worker: the file and its directory
    must belong to this user or root and not be group/world-writable."""
    for p in (so, os.path.dirname(os.path.abspath(so))):
        st = os.stat(p)
        if st.st_uid not in (0, os.getuid()) or st.st_mode & 0o022:
            raise RuntimeError(
                f"refusing to load {so}: {p} must be owned by this user or "
                "root and not group/world-writable"
            )
    return so


def _resolve_so():
    """Prebuilt libhostpass.so (HOSTPASS_LIB, or next to this module: no
    compiler needed at runtime); otherwise a dev build in a private dir.

    The worker runs with a minimal environment (no HOME, no HOSTPASS_*), so
    in production only the packaged library applies."""
    explicit = os.environ.get("HOSTPASS_LIB")
    if explicit:
        return _trusted(explicit)
    packaged = os.path.join(_here, "libhostpass.so")
    if os.path.exists(packaged):
        return _trusted(packaged)
    cache = os.environ.get("HOSTPASS_BUILD") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"),
        "frigate-xdna",
    )
    if not os.path.isabs(cache):
        raise RuntimeError(
            f"no prebuilt libhostpass.so and no usable build dir ({cache!r} is "
            "not absolute); run `make build-hostpass`"
        )
    so = os.path.join(_private_dir(cache), "libhostpass.so")
    src = os.path.join(_here, "hostpass.c")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        tmp = f"{so}.{os.getpid()}.tmp"
        build(tmp)
        os.replace(tmp, so)
    return _trusted(so)


def _lib(path=None):
    so = path or _resolve_so()
    lib = ctypes.CDLL(so)
    for fn in (
        "hp_planes",
        "hp_planes_img",
        "hp_planes_img_chw",
        "hp_im2col_img",
        "hp_unpack",
    ):
        getattr(lib, fn).restype = None
    lib.hp_planes_img_chw_checked.restype = ctypes.c_int
    lib.hp_im2col_img_chw.restype = ctypes.c_int
    lib.hp_im2col_img_chw_checked.restype = ctypes.c_int
    lib.hp_resize.restype = ctypes.c_int
    lib.hp_copy.restype = ctypes.c_int
    lib.hp_maxpool.restype = ctypes.c_int
    lib.hp_avgpool.restype = ctypes.c_int
    lib.hp_decode_dfl_heads.restype = ctypes.c_int
    return lib


class HostPasses:
    def __init__(self, P, arena_u16):
        self.P, self.a, self.L = P, arena_u16, _lib()
        self.ap = arena_u16.ctypes.data_as(ctypes.c_void_p)
        self._tmp = None
        self._tmp_ptr = None
        self._maps = {}
        self._cmaps = {}
        self._lmaps = {}
        self._dfl = None
        self._precompute()

    def _map(self, tensor):
        m = self._maps.get(tensor)
        if m is None:
            s = self.P.slots[tensor]
            r = self.P.regions[s.region]
            g = plan.geo(s.level, "shr")
            m = Map(
                r["base"], r["pix"], s.c0, g["O"], s.level, g["Wp"], len(s.li)
            )
            self._maps[tensor] = m
        return m

    def _cmap(self, dst, src):
        key = (dst, src)
        entry = self._cmaps.get(key)
        if entry is None:
            first = {}
            for i, ch in enumerate(self.P.slots[src].li):
                if ch >= 0 and ch not in first:
                    first[ch] = i
            arr = np.array(
                [first.get(ch, -1) if ch >= 0 else -1 for ch in self.P.slots[dst].li],
                np.int32,
            )
            entry = (arr, arr.ctypes.data_as(ctypes.c_void_p))
            self._cmaps[key] = entry
        return entry

    def _lmap(self, tensor):
        entry = self._lmaps.get(tensor)
        if entry is None:
            s = self.P.slots[tensor]
            first = {}
            for i, ch in enumerate(s.li):
                if ch >= 0 and ch not in first:
                    first[ch] = i
            arr = np.array([first.get(c, -1) for c in range(s.C)], np.int32)
            entry = (arr, arr.ctypes.data_as(ctypes.c_void_p))
            self._lmaps[tensor] = entry
        return entry

    def _ensure_tmp(self, need):
        if self._tmp is None or self._tmp.size < need:
            # 64B-align the base handed to C: rows are w contiguous floats and a
            # 16B-only base (plain malloc) makes every row load split cache lines.
            buf = np.zeros(need + 16, np.float32)
            addr = buf.ctypes.data
            off = ((-addr) // 4) & 15
            self._tmp = buf
            self._tmp_ptr = ctypes.c_void_p(addr + off * 4)

    def _precompute(self):
        max_tmp = 0
        for st in self.P.steps:
            if st[0] != "host":
                continue
            hp = st[1]
            if hp.kind in ("planes_img", "im2col_img"):
                continue
            sm = self._map(hp.src)
            if hp.kind.startswith("planes"):
                continue
            self._map(hp.dst)
            self._cmap(hp.dst, hp.src)
            if hp.kind == "maxpool":
                max_tmp = max(max_tmp, sm.lvl * sm.lvl * sm.w)
        if max_tmp:
            self._ensure_tmp(max_tmp)
        for t in getattr(self.P, "heads", ()):
            if t in self.P.slots:
                self._map(t)
                self._lmap(t)

    def prepare_dfl_head(self, dfl_head):
        scales = dfl_head["scales"]
        n_scales = len(scales)
        reg_max = int(dfl_head["reg_max"])
        num_classes = int(dfl_head["class_count"])
        box_maps = (Map * n_scales)(*[self._map(sc["box"]) for sc in scales])
        cls_maps = (Map * n_scales)(*[self._map(sc["cls"]) for sc in scales])
        box_lmaps = np.concatenate([self._lmap(sc["box"])[0] for sc in scales])
        cls_lmaps = np.concatenate([self._lmap(sc["cls"])[0] for sc in scales])
        strides = np.array([float(sc["stride"]) for sc in scales], np.float32)
        self._dfl = {
            "box_maps": box_maps,
            "cls_maps": cls_maps,
            "box_lmaps": box_lmaps,
            "cls_lmaps": cls_lmaps,
            "strides": strides,
            "n_scales": n_scales,
            "reg_max": reg_max,
            "num_classes": num_classes,
            "img_w": float(dfl_head["img_w"]),
            "img_h": float(dfl_head["img_h"]),
        }

    def decode_dfl_heads(self, score_thr=0.25, nms_iou=0.45, max_det=20):
        d = self._dfl
        if d is None:
            raise RuntimeError("DFL head not prepared")
        out = np.zeros((max_det, 6), np.float32)
        rc = self.L.hp_decode_dfl_heads(
            self.ap,
            d["box_maps"],
            d["cls_maps"],
            d["box_lmaps"].ctypes.data_as(ctypes.c_void_p),
            d["cls_lmaps"].ctypes.data_as(ctypes.c_void_p),
            d["strides"].ctypes.data_as(ctypes.c_void_p),
            d["n_scales"],
            d["reg_max"],
            d["num_classes"],
            ctypes.c_float(d["img_w"]),
            ctypes.c_float(d["img_h"]),
            ctypes.c_float(score_thr),
            ctypes.c_float(nms_iou),
            int(max_det),
            out.ctypes.data_as(ctypes.c_void_p),
        )
        if rc == -1:
            raise NonFiniteOutput("raw output contains NaN/Inf")
        if rc == -2:
            raise MemoryError("hostpass decode: allocation failed")
        if rc != 0:
            raise ValueError(f"hostpass decode rejected its arguments (rc={rc})")
        return out

    def run_planes_img_chw_checked(self, hp, img_chw):
        info = hp.info
        sz = info.get("src_level", info["level"])
        if (
            img_chw.dtype != np.float32
            or not img_chw.flags["C_CONTIGUOUS"]
            or img_chw.shape != (3, sz, sz)
        ):
            raise ValueError(f"unexpected image tensor shape {img_chw.shape}")
        if hp.kind == "im2col_img":
            rc = self.L.hp_im2col_img_chw_checked(
                self.ap,
                img_chw.ctypes.data_as(ctypes.c_void_p),
                sz,
                info["base"],
                info["o"],
                info["wp"],
                info["pitch"],
            )
        else:
            rc = self.L.hp_planes_img_chw_checked(
                self.ap,
                img_chw.ctypes.data_as(ctypes.c_void_p),
                info["level"],
                info["E"],
                info["O"],
                info["level"] + 2,
                info["pitch"],
            )
        if rc == -1:
            raise ValueError("tensor contains NaN/Inf")
        _check_alloc(rc)

    def run(self, hp, img_hwc=None, img_chw=None):
        """Run one host pass.

        img_chw: contiguous float32 (3, H, H) (Frigate's layout, preferred);
        img_hwc: (H, H, 3).
        """
        if hp.kind == "im2col_img" and img_chw is not None:
            info = hp.info
            sz = info["src_level"]
            assert (
                img_chw.dtype == np.float32
                and img_chw.flags["C_CONTIGUOUS"]
                and img_chw.shape == (3, sz, sz)
            )
            rc = self.L.hp_im2col_img_chw(
                self.ap,
                img_chw.ctypes.data_as(ctypes.c_void_p),
                sz,
                info["base"],
                info["o"],
                info["wp"],
                info["pitch"],
            )
            _check_alloc(rc)
            return
        if hp.kind == "im2col_img":
            info = hp.info
            img = np.ascontiguousarray(img_hwc, dtype=np.float32)
            self.L.hp_im2col_img(
                self.ap,
                img.ctypes.data_as(ctypes.c_void_p),
                info["src_level"],
                info["base"],
                info["o"],
                info["wp"],
                info["pitch"],
            )
            return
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
                info["pix"],
                info["level"] + 2,
                int(hp.kind == "planes_avg"),
            )
            return
        s, d = self._map(hp.src), self._map(hp.dst)
        _, cp = self._cmap(hp.dst, hp.src)
        if hp.kind == "copy":
            _check_alloc(self.L.hp_copy(self.ap, s, d, cp))
        elif hp.kind == "avgpool":
            _check_alloc(self.L.hp_avgpool(self.ap, s, d, cp))
        elif hp.kind == "maxpool":
            k = int(hp.info.get("k", 5))
            st = int(hp.info.get("stride", 1))
            pd = int(hp.info.get("pad", 2))
            self._ensure_tmp(s.lvl * d.lvl * s.w)
            _check_alloc(
                self.L.hp_maxpool(self.ap, s, d, cp, self._tmp_ptr, k, st, pd)
            )
        else:
            sc = int(hp.info.get("scale", 2))
            _check_alloc(self.L.hp_resize(self.ap, s, d, cp, sc))

    def unpack(self, tensor):
        """Return the head tensor as NCHW float32 (1, C, H, H)."""
        s = self.P.slots[tensor]
        _, lm_ptr = self._lmap(tensor)
        out = np.empty((1, s.C, s.level, s.level), np.float32)
        self.L.hp_unpack(
            self.ap,
            self._map(tensor),
            lm_ptr,
            s.C,
            out.ctypes.data_as(ctypes.c_void_p),
        )
        return out
