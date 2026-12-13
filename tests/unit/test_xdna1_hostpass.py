import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

try:
    import onnx
    from onnx import TensorProto, helper, numpy_helper, shape_inference

    HAVE_ONNX = True
except ImportError:  # pragma: no cover
    HAVE_ONNX = False

_tool = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__), "..", "..", "tools", "xdna1", "test_hostpass.py"
    )
)


@unittest.skipUnless(
    shutil.which("gcc")
    and os.environ.get("MODEL")
    and os.path.exists(os.environ.get("MODEL", "")),
    "needs gcc and MODEL=<yolov9 onnx>",
)
class TestNativeHostPasses(unittest.TestCase):
    def test_native_passes_match_numpy_executor_bit_for_bit(self):
        with tempfile.TemporaryDirectory() as build_dir:
            r = subprocess.run(
                [sys.executable, _tool],
                capture_output=True,
                text=True,
                env=dict(os.environ, HOSTPASS_BUILD=build_dir),
                timeout=900,
            )
        self.assertIn("RESULT: PASS", r.stdout, r.stdout[-2000:] + r.stderr[-2000:])


def _dfl_reference_decode(box_maps, cls_maps, strides, img_wh, score_thr=0.25):
    from frigate_xdna.models.contracts import RawYoloProfile, decode_yolo_raw

    cols = []
    for bm, cm, stride in zip(box_maps, cls_maps, strides):
        L = bm.shape[2]
        b = bm.reshape(1, 64, L * L)
        c = cm.reshape(1, cm.shape[1], L * L)
        cols.append((b, c, L, stride))
    cat_b = np.concatenate([x[0] for x in cols], axis=2)
    cat_c = np.concatenate([x[1] for x in cols], axis=2)
    # Softmax over 16 DFL bins + expectation
    b4 = cat_b.reshape(1, 4, 16, -1).astype(np.float64)
    b4 -= b4.max(axis=2, keepdims=True)
    e = np.exp(b4)
    p = e / e.sum(axis=2, keepdims=True)
    dist = (p * np.arange(16, dtype=np.float64)[None, None, :, None]).sum(axis=2)
    anc_x, anc_y, str_all = [], [], []
    for _, _, L, st in cols:
        gy, gx = np.meshgrid(np.arange(L) + 0.5, np.arange(L) + 0.5, indexing="ij")
        anc_x.append(gx.reshape(-1))
        anc_y.append(gy.reshape(-1))
        str_all.append(np.full(L * L, st, dtype=np.float64))
    ax = np.concatenate(anc_x)[None, :]
    ay = np.concatenate(anc_y)[None, :]
    sa = np.concatenate(str_all)[None, None, :]
    lt = dist[:, :2, :]
    rb = dist[:, 2:, :]
    anc = np.stack([ax[0], ay[0]], axis=0)[None, :, :]
    p1 = anc - lt
    p2 = anc + rb
    cxcy = ((p1 + p2) / 2.0) * sa
    wh = (p2 - p1) * sa
    cls_prob = 1.0 / (1.0 + np.exp(-cat_c.astype(np.float64)))
    raw = np.concatenate([cxcy[0], wh[0], cls_prob[0]], axis=0)
    cc = cat_c.shape[1]
    prof = RawYoloProfile(
        layout="cxcywh",
        coordinate_units="pixels",
        class_count=cc,
        score_threshold=score_thr,
    )
    return decode_yolo_raw(raw, prof, img_wh)


@unittest.skipUnless(shutil.which("gcc") and HAVE_ONNX, "needs gcc and onnx")
class TestNativeDflAndOps(unittest.TestCase):

    def setUp(self):
        # in-process gcc fallback builds go to a private tempdir, not ~/.cache
        import tempfile
        from unittest import mock

        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        p = mock.patch.dict(os.environ, {"HOSTPASS_BUILD": d.name})
        p.start()
        self.addCleanup(p.stop)
    def _dummy_plan_for_heads(self, img_size, cc):
        from frigate_xdna.backends.xdna1 import plan_model

        inits, nodes = [], []
        rng = np.random.default_rng(7)
        # Build minimal backbone -> 3 scale (box=64, cls=cc) head convs
        inits.extend(
            [
                numpy_helper.from_array(
                    rng.standard_normal((32, 3, 3, 3)).astype(np.float32) * 0.1, "w0"
                ),
                numpy_helper.from_array(np.zeros(32, np.float32), "b0"),
            ]
        )
        nodes.append(
            helper.make_node(
                "Conv",
                ["images", "w0", "b0"],
                ["f0"],
                name="/m/c0",
                strides=[2, 2],
                pads=[1, 1, 1, 1],
                kernel_shape=[3, 3],
            )
        )
        prev = "f0"
        cur_lvl = img_size // 2
        scales = [img_size // 8, img_size // 16, img_size // 32]
        head_inputs = []
        for idx, sc_lvl in enumerate(scales):
            while cur_lvl > sc_lvl:
                wn, bn, on = f"wd_{cur_lvl}", f"bd_{cur_lvl}", f"fd_{cur_lvl}"
                inits.extend(
                    [
                        numpy_helper.from_array(
                            np.zeros((32, 32, 3, 3), np.float32), wn
                        ),
                        numpy_helper.from_array(np.zeros(32, np.float32), bn),
                    ]
                )
                nodes.append(
                    helper.make_node(
                        "Conv",
                        [prev, wn, bn],
                        [on],
                        name=f"/m/down_{cur_lvl}",
                        strides=[2, 2],
                        pads=[1, 1, 1, 1],
                        kernel_shape=[3, 3],
                    )
                )
                prev = on
                cur_lvl //= 2
            for kind, ch in (("box", 64), ("cls", cc)):
                wn, bn, on = f"wh_{idx}_{kind}", f"bh_{idx}_{kind}", f"h_{idx}_{kind}"
                inits.extend(
                    [
                        numpy_helper.from_array(
                            np.zeros((ch, 32, 1, 1), np.float32), wn
                        ),
                        numpy_helper.from_array(np.zeros(ch, np.float32), bn),
                    ]
                )
                nodes.append(
                    helper.make_node(
                        "Conv",
                        [prev, wn, bn],
                        [on],
                        name=f"/m/h_{idx}_{kind}",
                        strides=[1, 1],
                        pads=[0, 0, 0, 0],
                        kernel_shape=[1, 1],
                    )
                )
                head_inputs.append(on)
        # Connect all 6 head tensors into a head-only Reshape/Concat output so
        # _split_head retains all 6 branches in reachable.
        rs_outs = []
        for idx, h in enumerate(head_inputs):
            sh_name = f"sh_{idx}"
            rs_name = f"rs_{idx}"
            inits.append(
                numpy_helper.from_array(np.array([1, 1, -1], np.int64), sh_name)
            )
            nodes.append(helper.make_node("Reshape", [h, sh_name], [rs_name]))
            rs_outs.append(rs_name)
        nodes.append(helper.make_node("Concat", rs_outs, ["out_all"], axis=2))
        g = helper.make_graph(
            nodes,
            "dfl_test",
            [
                helper.make_tensor_value_info(
                    "images", TensorProto.FLOAT, [1, 3, img_size, img_size]
                )
            ],
            [helper.make_tensor_value_info("out_all", TensorProto.FLOAT, None)],
            inits,
        )
        m = shape_inference.infer_shapes(
            helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
        )
        # Build plan treating all 6 head tensors explicitly
        P = plan_model.build(m, 128)
        P.heads = head_inputs
        return P, scales

    def test_planes_img_chw_checked_valid_and_nonfinite(self):
        from types import SimpleNamespace

        from frigate_xdna.backends.xdna1 import hostpass, plan

        P, _ = self._dummy_plan_for_heads(320, 18)
        hp_img = next(
            st[1]
            for st in P.steps
            if st[0] == "host" and st[1].kind in ("planes_img", "im2col_img")
        )
        self.assertEqual(hp_img.kind, "im2col_img")
        rng = np.random.default_rng(123)
        img_rand = rng.uniform(0.0, 1.0, (3, 320, 320)).astype(np.float32)
        yy, xx = np.meshgrid(np.arange(320), np.arange(320), indexing="ij")
        chk = ((yy + xx) & 1).astype(np.float32)
        img_chk = np.broadcast_to(chk, (3, 320, 320)).copy()
        for img in (
            img_rand,
            np.zeros((3, 320, 320), np.float32),
            np.ones((3, 320, 320), np.float32),
            img_chk,
        ):
            a1 = np.zeros(P.act_elems, np.uint16)
            a2 = np.zeros(P.act_elems, np.uint16)
            a3 = np.zeros(P.act_elems, np.uint16)
            hp1 = hostpass.HostPasses(P, a1)
            hp2 = hostpass.HostPasses(P, a2)
            hp3 = hostpass.HostPasses(P, a3)
            hp1.run(hp_img, img_chw=img)
            hp2.run_planes_img_chw_checked(hp_img, img)
            hp3.run(hp_img, img_hwc=np.ascontiguousarray(img.transpose(1, 2, 0)))
            np.testing.assert_array_equal(a1, a2)
            np.testing.assert_array_equal(a1, a3)

        bad_nan = img_rand.copy()
        bad_nan[2, 319, 319] = np.nan
        with self.assertRaises(ValueError):
            hp2.run_planes_img_chw_checked(hp_img, bad_nan)

        bad_ninf = img_rand.copy()
        bad_ninf[1, 0, 5] = -np.inf
        with self.assertRaises(ValueError):
            hp2.run_planes_img_chw_checked(hp_img, bad_ninf)

        bad_pinf = img_rand.copy()
        bad_pinf[0, 160, 160] = np.inf
        with self.assertRaises(ValueError):
            hp2.run_planes_img_chw_checked(hp_img, bad_pinf)

        # Also exercise planes_img checked path directly.
        pl = plan.plane_pix(32, P.m)
        hp_pl = SimpleNamespace(
            kind="planes_img",
            src="images",
            dst="c0",
            info={"E": 0, "O": pl * 32, "pitch": 32, "pix": pl, "level": 32},
        )
        b1 = np.zeros(2 * pl * 32, np.uint16)
        b2 = np.zeros(2 * pl * 32, np.uint16)
        hb1 = hostpass.HostPasses(P, b1)
        hb2 = hostpass.HostPasses(P, b2)
        sm = rng.uniform(0.0, 1.0, (3, 32, 32)).astype(np.float32)
        hb1.run(hp_pl, img_chw=sm)
        hb2.run_planes_img_chw_checked(hp_pl, sm)
        np.testing.assert_array_equal(b1, b2)
        sm_bad = sm.copy()
        sm_bad[1, 15, 7] = np.nan
        with self.assertRaises(ValueError):
            hb2.run_planes_img_chw_checked(hp_pl, sm_bad)

    def test_native_dfl_decode_matches_reference_at_320_and_640(self):
        from frigate_xdna.backends.xdna1 import hostpass, plan, plan_exec

        for img_size, cc in ((320, 18), (640, 80)):
            P, scales = self._dummy_plan_for_heads(img_size, cc)
            dfl_desc = {
                "img_w": float(img_size),
                "img_h": float(img_size),
                "reg_max": 16,
                "class_count": cc,
                "scales": [
                    {
                        "box": f"h_{i}_box",
                        "cls": f"h_{i}_cls",
                        "level": int(lvl),
                        "stride": float(img_size) / lvl,
                    }
                    for i, lvl in enumerate(scales)
                ],
            }
            a16 = np.zeros(P.act_elems + 1024, np.uint16)
            hpx = hostpass.HostPasses(P, a16)
            hpx.prepare_dfl_head(dfl_desc)

            # Populate synthetic head outputs: mostly low scores (-5), plus peaks
            # including overlapping boxes to exercise NMS and multi-class sort.
            rng = np.random.default_rng(img_size + cc)
            ex = plan_exec.Exec(P, onnx.ModelProto(), fp32=False) if False else None
            del ex
            box_maps, cls_maps = [], []
            for i, lvl in enumerate(scales):
                bm = plan.bf16(rng.normal(0.0, 1.0, (lvl, lvl, 64)).astype(np.float32))
                cm = plan.bf16(np.full((lvl, lvl, cc), -4.5, np.float32))
                if i == 0:
                    cm[3, 4, 0] = plan.bf16(np.float32(2.4))
                    cm[3, 5, 0] = plan.bf16(np.float32(1.8))  # overlaps (3,4) same cls
                    cm[3, 5, 1] = plan.bf16(np.float32(1.6))  # different class
                    bm[3, 4, :] = plan.bf16(
                        np.concatenate([np.linspace(-1, 2, 16)] * 4).astype(np.float32)
                    )
                    bm[3, 5, :] = bm[3, 4, :]
                if i == 2:
                    cm[2, 2, cc - 1] = plan.bf16(np.float32(3.1))
                for name, arr in ((f"h_{i}_box", bm), (f"h_{i}_cls", cm)):
                    s = P.slots[name]
                    r = P.regions[s.region]
                    g = plan.geo(s.level, "shr")
                    yy, xx = np.meshgrid(
                        np.arange(s.level), np.arange(s.level), indexing="ij"
                    )
                    pix = (g["O"] + yy * g["Wp"] + xx).reshape(-1)
                    nc = len(s.li) // 32
                    pad_c = np.zeros((s.level * s.level, len(s.li)), np.float32)
                    pad_c[:, : s.C] = arr.reshape(-1, s.C)
                    c_start = r["base"] + (s.c0 // 32) * r["pix"] * 32
                    view = a16[c_start : c_start + nc * r["pix"] * 32].reshape(
                        nc, r["pix"], 32
                    )
                    bits = plan.bf16_bits(
                        pad_c.reshape(s.level * s.level, nc, 32).transpose(1, 0, 2)
                    )
                    view[:, pix, :] = bits
                box_maps.append(bm.transpose(2, 0, 1)[None])
                cls_maps.append(cm.transpose(2, 0, 1)[None])

            got = hpx.decode_dfl_heads(score_thr=0.25, nms_iou=0.45, max_det=20)
            want = _dfl_reference_decode(
                box_maps,
                cls_maps,
                [float(img_size) / lvl for lvl in scales],
                (float(img_size), float(img_size)),
            )
            np.testing.assert_allclose(got, want, atol=1e-5, rtol=1e-5)

            # Zero-detection check: overwrite all cls with -6.0
            for i, lvl in enumerate(scales):
                s = P.slots[f"h_{i}_cls"]
                r = P.regions[s.region]
                c_start = r["base"] + (s.c0 // 32) * r["pix"] * 32
                a16[c_start : c_start + len(s.li) * r["pix"]] = plan.bf16_bits(
                    np.float32(-6.0)
                )
            zero_det = hpx.decode_dfl_heads(score_thr=0.25, nms_iou=0.45, max_det=20)
            self.assertFalse(zero_det.any())

            # NaN rejection in cls and in box
            s0_c = P.slots["h_0_cls"]
            r0_c = P.regions[s0_c.region]
            g0 = plan.geo(s0_c.level, "shr")
            cls_off = r0_c["base"] + (s0_c.c0 // 32) * r0_c["pix"] * 32 + g0["O"] * 32
            saved = a16[cls_off]
            a16[cls_off] = 0x7FC0
            with self.assertRaises(hostpass.NonFiniteOutput):
                hpx.decode_dfl_heads()
            a16[cls_off] = saved

            s0_b = P.slots["h_0_box"]
            r0_b = P.regions[s0_b.region]
            box_off = (
                r0_b["base"] + (s0_b.c0 // 32) * r0_b["pix"] * 32 + g0["O"] * 32 + 5
            )
            a16[box_off] = 0x7F80
            with self.assertRaises(hostpass.NonFiniteOutput):
                hpx.decode_dfl_heads()
            a16[box_off] = 0

            # reg_max outside 1..64 would overflow the C stack buffer: refused
            for bad in (0, 65):
                hpx._dfl["reg_max"] = bad
                with self.assertRaises(ValueError) as cm:
                    hpx.decode_dfl_heads()
                self.assertNotIsInstance(cm.exception, hostpass.NonFiniteOutput)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(HAVE_ONNX, "hostpass imports plan, which needs numpy only")
class TestHostpassLibraryResolution(unittest.TestCase):
    def setUp(self):
        from frigate_xdna.backends.xdna1 import hostpass

        self.hp = hostpass

    def _env(self, **kw):
        from unittest import mock

        base = {k: v for k, v in os.environ.items()
                if k not in ("HOSTPASS_LIB", "HOSTPASS_BUILD")}
        base.update(kw)
        return mock.patch.dict(os.environ, base, clear=True)

    def test_explicit_prebuilt_library_wins_without_a_compiler(self):
        with tempfile.TemporaryDirectory() as d:
            so = os.path.join(d, "libhostpass.so")
            open(so, "wb").close()
            os.chmod(d, 0o755)
            os.chmod(so, 0o755)
            with self._env(HOSTPASS_LIB=so):
                self.assertEqual(self.hp._resolve_so(), so)

    def test_build_dir_must_be_private(self):
        with tempfile.TemporaryDirectory() as d:
            os.chmod(d, 0o777)
            with self.assertRaises(RuntimeError):
                self.hp._private_dir(d)
            os.chmod(d, 0o700)
            self.assertEqual(self.hp._private_dir(d), d)

    def test_prebuilt_library_must_be_trusted(self):
        with tempfile.TemporaryDirectory() as d:
            so = os.path.join(d, "libhostpass.so")
            open(so, "wb").close()
            os.chmod(d, 0o755)
            os.chmod(so, 0o755)
            self.assertEqual(self.hp._trusted(so), so)
            os.chmod(so, 0o775)  # group-writable file
            with self.assertRaises(RuntimeError):
                self.hp._trusted(so)
            os.chmod(so, 0o755)
            os.chmod(d, 0o777)  # world-writable directory
            with self.assertRaises(RuntimeError):
                self.hp._trusted(so)
            os.chmod(d, 0o755)

    def test_relative_cache_dir_is_refused(self):
        with self._env(HOSTPASS_BUILD="rel/dir"):
            if os.path.exists(os.path.join(self.hp._here, "libhostpass.so")):
                self.skipTest("prebuilt library present; no fallback build")
            with self.assertRaises(RuntimeError):
                self.hp._resolve_so()

    def test_world_writable_tmp_is_refused_as_a_build_dir(self):
        with self._env(HOSTPASS_BUILD="/tmp"):
            if os.path.exists(os.path.join(self.hp._here, "libhostpass.so")):
                self.skipTest("prebuilt library present; no fallback build")
            with self.assertRaises(RuntimeError):
                self.hp._resolve_so()
