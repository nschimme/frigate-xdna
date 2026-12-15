import os
import shutil
import unittest

import numpy as np

try:
    import onnx
    from onnx import TensorProto, helper, numpy_helper, shape_inference

    HAVE_ONNX = True
except ImportError:  # pragma: no cover
    HAVE_ONNX = False


def _conv_node(inits, nodes, name, x, cin, cout, k, stride=1, silu=True, rng=None):
    w = rng.standard_normal((cout, cin, k, k)).astype(np.float32) * 0.1
    b = rng.standard_normal(cout).astype(np.float32) * 0.05
    inits.extend(
        [
            numpy_helper.from_array(w, name + "_w"),
            numpy_helper.from_array(b, name + "_b"),
        ]
    )
    pads = [k // 2] * 4
    nodes.append(
        helper.make_node(
            "Conv",
            [x, name + "_w", name + "_b"],
            [name + "_c"],
            name=f"/m/{name}/Conv",
            strides=[stride, stride],
            pads=pads,
            kernel_shape=[k, k],
        )
    )
    if not silu:
        return name + "_c"
    nodes.append(
        helper.make_node(
            "Sigmoid",
            [name + "_c"],
            [name + "_s"],
            name=f"/m/{name}/Sigmoid",
        )
    )
    nodes.append(
        helper.make_node(
            "Mul",
            [name + "_c", name + "_s"],
            [name + "_a"],
            name=f"/m/{name}/Mul",
        )
    )
    return name + "_a"


def _const(inits, name, vals, dtype=np.int64):
    inits.append(numpy_helper.from_array(np.array(vals, dtype), name))
    return name


def _tiny_model():
    """A tiny model with the block types of YOLOv9-S.

    images -> conv0 (3x3 s2) -> cv1 1x1 -> slice -> 3x3 on slice1 ->
    Add(slice1, conv) -> Concat(slice0, add) -> 1x1 head conv (identity).
    All convs but the head are followed by SiLU.
    """
    rng = np.random.default_rng(0)
    inits, nodes = [], []
    x0 = _conv_node(inits, nodes, "c0", "images", 3, 64, 3, 2, rng=rng)
    y = _conv_node(inits, nodes, "cv1", x0, 64, 64, 1, rng=rng)
    nodes.append(
        helper.make_node(
            "Slice",
            [
                y,
                _const(inits, "st0", [0]),
                _const(inits, "en0", [32]),
                _const(inits, "ax", [1]),
            ],
            ["s0"],
            name="/m/model.0/Slice0",
        )
    )
    nodes.append(
        helper.make_node(
            "Slice",
            [
                y,
                _const(inits, "st1", [32]),
                _const(inits, "en1", [64]),
                _const(inits, "ax1", [1]),
            ],
            ["s1"],
            name="/m/model.0/Slice1",
        )
    )
    a = _conv_node(inits, nodes, "cv2", "s1", 32, 32, 3, rng=rng)
    nodes.append(helper.make_node("Add", ["s1", a], ["sum"], name="/m/model.0/Add"))
    nodes.append(
        helper.make_node(
            "Concat", ["s0", "sum"], ["cat"], name="/m/model.0/Concat", axis=1
        )
    )
    out = _conv_node(inits, nodes, "cv4", "cat", 64, 18, 1, silu=False, rng=rng)
    g = helper.make_graph(
        nodes,
        "tiny",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 320, 320])],
        [helper.make_tensor_value_info(out, TensorProto.FLOAT, None)],
        inits,
    )
    return shape_inference.infer_shapes(
        helper.make_model(g, opset_imports=[helper.make_opsetid("", 14)])
    )


def _attach_dfl_head(inits, nodes, feats, img_size, cc, rng):
    """Build a standard 3-scale YOLOv9 DFL detect head -> output0 [1, 4+cc, A]."""
    scales = [img_size // 8, img_size // 16, img_size // 32]
    cin_list = [32, 32, 32]
    res_names = []
    anc_cols, str_cols = [], []
    for idx, (feat, lvl, cin) in enumerate(zip(feats, scales, cin_list)):
        box_t = _conv_node(
            inits, nodes, f"hd_box_{idx}", feat, cin, 64, 1, silu=False, rng=rng
        )
        cls_t = _conv_node(
            inits, nodes, f"hd_cls_{idx}", feat, cin, cc, 1, silu=False, rng=rng
        )
        cat_t = f"hd_cat_{idx}"
        nodes.append(
            helper.make_node(
                "Concat", [box_t, cls_t], [cat_t], axis=1, name=f"/hd/c_{idx}"
            )
        )
        rs_t = f"hd_rs_{idx}"
        nodes.append(
            helper.make_node(
                "Reshape",
                [cat_t, _const(inits, f"hd_shp_{idx}", [1, 64 + cc, lvl * lvl])],
                [rs_t],
                name=f"/hd/r_{idx}",
            )
        )
        res_names.append(rs_t)
        gy, gx = np.meshgrid(
            np.arange(lvl, dtype=np.float32) + 0.5,
            np.arange(lvl, dtype=np.float32) + 0.5,
            indexing="ij",
        )
        anc_cols.append(np.stack([gx.reshape(-1), gy.reshape(-1)], axis=0))
        str_cols.append(np.full(lvl * lvl, float(img_size) / lvl, dtype=np.float32))

    nodes.append(
        helper.make_node("Concat", res_names, ["hd_cat3"], axis=2, name="/hd/Concat_3")
    )
    nodes.append(
        helper.make_node(
            "Split",
            ["hd_cat3", _const(inits, "hd_sp0", [64, cc])],
            ["hd_box", "hd_cls"],
            axis=1,
            name="/hd/Split",
        )
    )
    nodes.append(
        helper.make_node("Sigmoid", ["hd_cls"], ["hd_sig"], name="/hd/Sigmoid")
    )
    total_a = sum(lvl * lvl for lvl in scales)
    nodes.append(
        helper.make_node(
            "Reshape",
            ["hd_box", _const(inits, "hd_r0_s", [1, 4, 16, total_a])],
            ["hd_r0"],
            name="/hd/dfl/Reshape",
        )
    )
    nodes.append(
        helper.make_node(
            "Transpose",
            ["hd_r0"],
            ["hd_tr"],
            perm=[0, 2, 1, 3],
            name="/hd/dfl/Transpose",
        )
    )
    nodes.append(
        helper.make_node(
            "Softmax", ["hd_tr"], ["hd_sm"], axis=1, name="/hd/dfl/Softmax"
        )
    )
    dfl_w = np.arange(16, dtype=np.float32).reshape(1, 16, 1, 1)
    nodes.append(
        helper.make_node(
            "Conv",
            ["hd_sm", _const(inits, "dfl_w", dfl_w, np.float32)],
            ["hd_dfl_c"],
            name="/hd/dfl/conv/Conv",
        )
    )
    nodes.append(
        helper.make_node(
            "Reshape",
            ["hd_dfl_c", _const(inits, "hd_r1_s", [1, 4, total_a])],
            ["hd_r1"],
            name="/hd/dfl/Reshape_1",
        )
    )
    nodes.append(
        helper.make_node(
            "Split",
            ["hd_r1", _const(inits, "hd_sp1", [2, 2])],
            ["hd_lt", "hd_rb"],
            axis=1,
            name="/hd/Split_1",
        )
    )
    anc = np.concatenate(anc_cols, axis=1)[None, :, :]
    strides = np.concatenate(str_cols, axis=0)[None, :]
    ac = _const(inits, "hd_anc", anc, np.float32)
    nodes.append(helper.make_node("Sub", [ac, "hd_lt"], ["hd_x1y1"], name="/hd/Sub"))
    nodes.append(helper.make_node("Add", [ac, "hd_rb"], ["hd_x2y2"], name="/hd/Add"))
    nodes.append(
        helper.make_node("Add", ["hd_x1y1", "hd_x2y2"], ["hd_a1"], name="/hd/Add_1")
    )
    nodes.append(
        helper.make_node("Sub", ["hd_x2y2", "hd_x1y1"], ["hd_s1"], name="/hd/Sub_1")
    )
    nodes.append(
        helper.make_node(
            "Div",
            ["hd_a1", _const(inits, "hd_two", 2.0, np.float32)],
            ["hd_cxcy"],
            name="/hd/Div",
        )
    )
    nodes.append(
        helper.make_node(
            "Concat", ["hd_cxcy", "hd_s1"], ["hd_c4"], axis=1, name="/hd/Concat_4"
        )
    )
    nodes.append(
        helper.make_node(
            "Mul",
            ["hd_c4", _const(inits, "hd_str", strides, np.float32)],
            ["hd_mul"],
            name="/hd/Mul",
        )
    )
    nodes.append(
        helper.make_node(
            "Concat", ["hd_mul", "hd_sig"], ["output0"], axis=1, name="/hd/Concat_5"
        )
    )
    return "output0"


def _yolov9_t_like_model():
    """Unaligned [0:16]/[16:32] slices + Concat coalescing."""
    rng = np.random.default_rng(1)
    inits, nodes = [], []
    x = _conv_node(inits, nodes, "c0", "images", 3, 32, 3, 2, rng=rng)  # 160
    x = _conv_node(inits, nodes, "c1", x, 32, 32, 3, 2, rng=rng)  # 80
    y = _conv_node(inits, nodes, "cv1", x, 32, 32, 1, rng=rng)
    nodes.append(
        helper.make_node(
            "Slice",
            [
                y,
                _const(inits, "t_s0", [0]),
                _const(inits, "t_e0", [16]),
                _const(inits, "t_ax", [1]),
            ],
            ["ts0"],
            name="/m/model.2/Slice",
        )
    )
    nodes.append(
        helper.make_node(
            "Slice",
            [
                y,
                _const(inits, "t_s1", [16]),
                _const(inits, "t_e1", [32]),
                _const(inits, "t_ax1", [1]),
            ],
            ["ts1"],
            name="/m/model.2/Slice_1",
        )
    )
    c2 = _conv_node(inits, nodes, "t_cv2", "ts1", 16, 16, 3, rng=rng)
    c3 = _conv_node(inits, nodes, "t_cv3", c2, 16, 16, 3, rng=rng)
    nodes.append(
        helper.make_node(
            "Concat",
            ["ts0", "ts1", c2, c3],
            ["t_cat"],
            axis=1,
            name="/m/model.2/Concat",
        )
    )
    p40 = _conv_node(inits, nodes, "t_cv4", "t_cat", 64, 32, 3, 2, rng=rng)  # 40
    p20 = _conv_node(inits, nodes, "t_d20", p40, 32, 32, 3, 2, rng=rng)  # 20
    p10 = _conv_node(inits, nodes, "t_d10", p20, 32, 32, 3, 2, rng=rng)  # 10
    out = _attach_dfl_head(inits, nodes, [p40, p20, p10], 320, 80, rng)
    g = helper.make_graph(
        nodes,
        "t_like",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 320, 320])],
        [helper.make_tensor_value_info(out, TensorProto.FLOAT, None)],
        inits,
    )
    return shape_inference.infer_shapes(
        helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    )


def _yolov9_mc_adown_model(img_size=320, cc=80):
    """ADown block (AveragePool 2x2 s1 -> Split -> Conv 3x3 s2 + MaxPool 3x3 s2)."""
    rng = np.random.default_rng(2)
    inits, nodes = [], []
    x = _conv_node(inits, nodes, "mc_c0", "images", 3, 32, 3, 2, rng=rng)  # H/2
    x = _conv_node(inits, nodes, "mc_c1", x, 32, 64, 3, 2, rng=rng)  # H/4
    nodes.append(
        helper.make_node(
            "AveragePool",
            [x],
            ["ad_avg"],
            kernel_shape=[2, 2],
            strides=[1, 1],
            pads=[0, 0, 0, 0],
            name="/m/adown/AvgPool",
        )
    )
    nodes.append(
        helper.make_node(
            "Split",
            ["ad_avg", _const(inits, "ad_sp", [32, 32])],
            ["ad_x1", "ad_x2"],
            axis=1,
            name="/m/adown/Split",
        )
    )
    b1 = _conv_node(inits, nodes, "ad_b1", "ad_x1", 32, 16, 3, 2, rng=rng)  # H/8
    nodes.append(
        helper.make_node(
            "MaxPool",
            ["ad_x2"],
            ["ad_mp"],
            kernel_shape=[3, 3],
            strides=[2, 2],
            pads=[1, 1, 1, 1],
            name="/m/adown/MaxPool",
        )
    )
    b2 = _conv_node(inits, nodes, "ad_b2", "ad_mp", 32, 16, 1, 1, rng=rng)  # H/8
    nodes.append(
        helper.make_node("Concat", [b1, b2], ["p8"], axis=1, name="/m/adown/Concat")
    )
    p16 = _conv_node(inits, nodes, "mc_d16", "p8", 32, 32, 3, 2, rng=rng)  # H/16
    p32 = _conv_node(inits, nodes, "mc_d32", p16, 32, 32, 3, 2, rng=rng)  # H/32
    out = _attach_dfl_head(inits, nodes, ["p8", p16, p32], img_size, cc, rng)
    g = helper.make_graph(
        nodes,
        "mc_adown",
        [
            helper.make_tensor_value_info(
                "images", TensorProto.FLOAT, [1, 3, img_size, img_size]
            )
        ],
        [helper.make_tensor_value_info(out, TensorProto.FLOAT, None)],
        inits,
    )
    return shape_inference.infer_shapes(
        helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    )


def _yolov9_e_cbfuse_model():
    """CBFuse (Resize x2/x4 + Sum) + multi-consumer copy fallback."""
    rng = np.random.default_rng(3)
    inits, nodes = [], []
    p4 = _conv_node(inits, nodes, "e_c0", "images", 3, 32, 3, 2, rng=rng)  # 160
    p8 = _conv_node(inits, nodes, "e_c1", p4, 32, 32, 3, 2, rng=rng)  # 80
    p8 = _conv_node(inits, nodes, "e_c2", p8, 32, 32, 3, 2, rng=rng)  # 40
    p16 = _conv_node(inits, nodes, "e_c3", p8, 32, 32, 3, 2, rng=rng)  # 20
    p32 = _conv_node(inits, nodes, "e_c4", p16, 32, 32, 3, 2, rng=rng)  # 10
    nodes.append(
        helper.make_node(
            "Resize",
            [
                p16,
                _const(inits, "e_roi2", [], np.float32),
                _const(inits, "e_sc2", [1.0, 1.0, 2.0, 2.0], np.float32),
            ],
            ["e_r2"],
            mode="nearest",
            name="/m/cbfuse/Resize2",
        )
    )
    nodes.append(
        helper.make_node(
            "Resize",
            [
                p32,
                _const(inits, "e_roi4", [], np.float32),
                _const(inits, "e_sc4", [1.0, 1.0, 4.0, 4.0], np.float32),
            ],
            ["e_r4"],
            mode="nearest",
            name="/m/cbfuse/Resize4",
        )
    )
    nodes.append(
        helper.make_node("Sum", [p8, "e_r2", "e_r4"], ["e_sum"], name="/m/cbfuse/Sum")
    )
    p8_out = _conv_node(inits, nodes, "e_post2", "e_sum", 32, 32, 1, rng=rng)
    nodes.append(
        helper.make_node(
            "Concat", [p8, p8_out], ["e_cat"], axis=1, name="/m/Concat_dup"
        )
    )
    p8_final = _conv_node(inits, nodes, "e_fin", "e_cat", 64, 32, 1, rng=rng)
    out = _attach_dfl_head(inits, nodes, [p8_final, p16, p32], 320, 80, rng)
    g = helper.make_graph(
        nodes,
        "e_cbfuse",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 320, 320])],
        [helper.make_tensor_value_info(out, TensorProto.FLOAT, None)],
        inits,
    )
    return shape_inference.infer_shapes(
        helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    )


def _ref_conv_model_head(model, P, x_chw):
    """Exact fp32 numpy reference for backbone up to P.head_tensors."""
    from onnx import numpy_helper

    g = model.graph
    init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    env = {"images": x_chw}
    head_set = set(P.head_tensors)
    for n in g.node:
        if all(h in env for h in head_set):
            break
        t = n.op_type
        if t == "Conv":
            w = init[n.input[1]]
            if w.shape[:2] == (1, 16):
                continue
            x = env[n.input[0]]
            b = init[n.input[2]]
            st = (
                2
                if any(
                    a.name == "strides" and list(a.ints) == [2, 2] for a in n.attribute
                )
                else 1
            )
            kh = w.shape[2]
            if kh == 1:
                y = (
                    np.einsum("nchw,oc->nohw", x, w[:, :, 0, 0])
                    + b[None, :, None, None]
                )
            else:
                h = x.shape[2]
                ho = (h + 2 - 3) // st + 1
                p = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
                y = np.zeros((1, w.shape[0], ho, ho), np.float32)
                for dy in range(3):
                    for dx in range(3):
                        patch = p[:, :, dy : dy + st * ho : st, dx : dx + st * ho : st]
                        y += np.einsum("nchw,oc->nohw", patch, w[:, :, dy, dx])
                y += b[None, :, None, None]
            env[n.output[0]] = y
        elif t == "Sigmoid":
            raw = env[n.input[0]].astype(np.float64)
            env[n.output[0]] = (1.0 / (1.0 + np.exp(-raw))).astype(np.float32)
        elif t == "Mul" and n.input[0] in env and n.input[1] in env:
            env[n.output[0]] = env[n.input[0]] * env[n.input[1]]
        elif t == "Slice":
            st_i = int(init[n.input[1]][0])
            en_i = int(init[n.input[2]][0])
            env[n.output[0]] = env[n.input[0]][:, st_i:en_i]
        elif t == "Split" and n.input[0] in env and len(n.output) == 2:
            sz = [int(v) for v in init[n.input[1]]]
            env[n.output[0]] = env[n.input[0]][:, : sz[0]]
            env[n.output[1]] = env[n.input[0]][:, sz[0] : sz[0] + sz[1]]
        elif t in ("Add", "Sum") and all(i in env for i in n.input):
            acc = env[n.input[0]].copy()
            for i in n.input[1:]:
                acc = acc + env[i]
            env[n.output[0]] = acc
        elif t == "Concat" and all(i in env for i in n.input):
            env[n.output[0]] = np.concatenate([env[i] for i in n.input], axis=1)
        elif t == "AveragePool":
            x = env[n.input[0]]
            env[n.output[0]] = 0.25 * (
                x[:, :, :-1, :-1]
                + x[:, :, 1:, :-1]
                + x[:, :, :-1, 1:]
                + x[:, :, 1:, 1:]
            )
        elif t == "MaxPool":
            x = env[n.input[0]]
            ks = int(
                next(a.ints for a in n.attribute if a.name == "kernel_shape")[0]
            )
            st = int(next(a.ints for a in n.attribute if a.name == "strides")[0])
            pd = int(next(a.ints for a in n.attribute if a.name == "pads")[0])
            h = x.shape[2]
            ho = (h + 2 * pd - ks) // st + 1
            p = np.pad(
                x, ((0, 0), (0, 0), (pd, pd), (pd, pd)), constant_values=-np.inf
            )
            out = np.full((1, x.shape[1], ho, ho), -np.inf, np.float32)
            for u in range(ks):
                for v in range(ks):
                    patch = p[:, :, u : u + st * ho : st, v : v + st * ho : st]
                    out = np.maximum(out, patch)
            env[n.output[0]] = out
        elif t == "Resize":
            x = env[n.input[0]]
            sc = int(init[n.input[2]][2])
            env[n.output[0]] = np.repeat(np.repeat(x, sc, axis=2), sc, axis=3)
    return {h: env[h] for h in head_set}


@unittest.skipUnless(HAVE_ONNX, "onnx not installed")
class TestPlanModelSynthetic(unittest.TestCase):
    def setUp(self):
        from frigate_xdna.backends.xdna1 import plan_model

        self.pm = plan_model
        self.P = plan_model.build(_tiny_model(), 128)

    def test_static_check_passes_and_no_copy_fallbacks(self):
        self.assertEqual(self.pm.check(self.P), [])
        self.assertEqual(self.P.copies, [])

    def test_add_is_stored_as_two_slots_with_duplicated_logical_channels(self):
        s = self.P.slots["sum"]
        self.assertEqual(len(s.li), 64)  # [x | y] stored
        self.assertEqual(s.li[:32], s.li[32:])  # the same logical channels twice
        cat = self.P.slots["cat"]
        self.assertEqual(len(cat.li), 96)  # slice0 (32) + add (2 x 32)

    def test_slices_are_views_of_their_source_and_children_sit_in_the_parent_region(
        self,
    ):
        y, s1, _a, summ = (self.P.slots[k] for k in ("cv1_a", "s1", "cv2_a", "sum"))
        self.assertEqual(s1.region, y.region)
        self.assertEqual(s1.c0, y.c0 + 32)
        self.assertEqual(
            summ.region, self.P.slots["cat"].region
        )  # Add and Concat share one region

    def test_layers_and_specs(self):
        kinds = [(e.spec.kind, e.spec.mode, e.spec.Nreal) for e in self.P.layers]
        self.assertEqual(
            kinds, [("p", 1, 64), ("p", 1, 64), ("t", 1, 32), ("p", 0, 18)]
        )
        head = self.P.layers[3].spec
        self.assertEqual(head.Cin, 96)  # stored width of the concat: 32 + 2 x 32
        self.assertEqual(head.N, 32)
        self.assertEqual(self.P.layers[0].spec.N, 64)
        self.assertEqual(self.P.layers[2].spec.N, 32)

    def test_consumer_weights_duplicate_the_add_rows(self):
        head = self.P.layers[3]
        w = head.w  # (18, 96, 1, 1) stored weights
        np.testing.assert_array_equal(
            w[:, 32:64], w[:, 64:96]
        )  # x and y terms of the sum share their weights

    def test_arena_sizes_are_consistent(self):
        from frigate_xdna.backends.xdna1 import plan

        total = sum(
            r["pix"] * r["pitch"] for r in self.P.regions.values() if not r.get("skip")
        )
        self.assertGreaterEqual(self.P.act_elems, total)
        want_weights = sum((e.spec.K + 32) * e.spec.N for e in self.P.layers)
        self.assertEqual(self.P.w_weights_elems, want_weights)
        self.assertEqual(
            self.P.w_elems, want_weights + plan.seg_header_elems(self.P.segments)
        )


@unittest.skipUnless(HAVE_ONNX, "onnx not installed")
class TestPlanModelMultiSize(unittest.TestCase):

    def setUp(self):
        # in-process gcc fallback builds go to a private tempdir, not ~/.cache
        import tempfile
        from unittest import mock

        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        p = mock.patch.dict(os.environ, {"HOSTPASS_BUILD": d.name})
        p.start()
        self.addCleanup(p.stop)
    def _verify_fp32(self, model, m=None):
        from frigate_xdna.backends.xdna1 import (
            hostpass,
            make_artifact,
            plan,
            plan_exec,
            plan_model,
        )

        P = plan_model.build(model, m or plan_model.DEFAULT_TILE_M)
        self.assertEqual(plan_model.check(P), [])
        dfl = make_artifact.detect_dfl_head(model, P, P.head_tensors)
        self.assertIsNotNone(dfl)
        ex = plan_exec.Exec(P, model, fp32=True)
        rng = np.random.default_rng(42)
        sz = P.input_size
        x_chw = rng.uniform(0.0, 1.0, (1, 3, sz, sz)).astype(np.float32)
        ex.run(np.ascontiguousarray(x_chw[0].transpose(1, 2, 0)))
        want = _ref_conv_model_head(model, P, x_chw)
        for h in P.head_tensors:
            got = ex.get(h).transpose(2, 0, 1)[None]
            np.testing.assert_allclose(got, want[h], atol=1e-4, rtol=1e-4)

        if shutil.which("gcc"):
            ex_bf = plan_exec.Exec(P, model, fp32=False)
            ex_bf.run(np.ascontiguousarray(x_chw[0].transpose(1, 2, 0)))
            a16 = plan.bf16_bits(ex_bf.arena)
            hpx = hostpass.HostPasses(P, a16)
            for hp in [st[1] for st in P.steps if st[0] == "host"]:
                if hp.kind == "im2col_img":
                    pn = hp.info["pix"] * hp.info["pitch"]
                    po = hp.info["base"]
                    a16[po : po + pn] = 0
                    hpx.run_planes_img_chw_checked(hp, x_chw[0])
                    np.testing.assert_array_equal(
                        plan.from_bf16_bits(a16[po : po + pn]),
                        ex_bf.arena[po : po + pn],
                    )
                elif hp.kind == "planes_img":
                    pn = hp.info["pix"] * 32
                    for po in (hp.info["E"], hp.info["O"]):
                        a16[po : po + pn] = 0
                    hpx.run_planes_img_chw_checked(hp, x_chw[0])
                    for po in (hp.info["E"], hp.info["O"]):
                        np.testing.assert_array_equal(
                            plan.from_bf16_bits(a16[po : po + pn]),
                            ex_bf.arena[po : po + pn],
                        )
                elif hp.kind.startswith("planes"):
                    s = P.slots[hp.src]
                    pn = hp.info["pix"] * len(s.li)
                    for po in (hp.info["E"], hp.info["O"]):
                        a16[po : po + pn] = 0
                    hpx.run(hp)
                    for po in (hp.info["E"], hp.info["O"]):
                        np.testing.assert_array_equal(
                            plan.from_bf16_bits(a16[po : po + pn]),
                            ex_bf.arena[po : po + pn],
                        )
                else:
                    ds = P.slots[hp.dst]
                    dr = P.regions[ds.region]
                    doff = dr["base"] + (ds.c0 // 32) * dr["pix"] * 32
                    dn = len(ds.li) * dr["pix"]
                    a16[doff : doff + dn] = 0
                    hpx.run(hp)
                    np.testing.assert_array_equal(
                        plan.from_bf16_bits(a16[doff : doff + dn]),
                        ex_bf.arena[doff : doff + dn],
                    )
        return P, dfl

    def test_yolov9_t_unaligned_slices_coalesce_without_copies(self):
        P, dfl = self._verify_fp32(_yolov9_t_like_model())
        self.assertEqual(P.copies, [])
        self.assertEqual(dfl["class_count"], 80)

    def test_yolov9_mc_adown_80_classes(self):
        P, dfl = self._verify_fp32(_yolov9_mc_adown_model(320, 80))
        self.assertEqual(P.copies, [])
        self.assertEqual(dfl["class_count"], 80)
        self.assertTrue(
            any(st[0] == "host" and st[1].kind == "avgpool" for st in P.steps)
        )
        self.assertTrue(
            any(
                st[0] == "host" and st[1].kind == "maxpool" and st[1].info["k"] == 3
                for st in P.steps
            )
        )

    def test_yolov9_e_cbfuse_sum_resize_and_copy_fallback(self):
        P, dfl = self._verify_fp32(_yolov9_e_cbfuse_model())
        self.assertEqual(dfl["class_count"], 80)
        self.assertTrue(
            any(st[0] == "host" and st[1].kind == "copy" for st in P.steps)
        )
        self.assertTrue(
            any(
                st[0] == "host" and st[1].kind == "resize" and st[1].info["scale"] == 4
                for st in P.steps
            )
        )

    def test_640_input_resolution_and_8400_anchors(self):
        P, dfl = self._verify_fp32(_yolov9_mc_adown_model(640, 80))
        self.assertEqual(P.input_size, 640)
        self.assertEqual(sum(sc["level"] ** 2 for sc in dfl["scales"]), 8400)


@unittest.skipUnless(
    HAVE_ONNX
    and os.environ.get("MODEL")
    and os.path.exists(os.environ.get("MODEL", "")),
    "set MODEL to the target ONNX to run the whole-model plan check",
)
class TestPlanModelReal(unittest.TestCase):
    def test_whole_model_static_check(self):
        from frigate_xdna.backends.xdna1 import plan_model

        P = plan_model.build(
            shape_inference.infer_shapes(onnx.load(os.environ["MODEL"]))
        )
        self.assertEqual(plan_model.check(P), [])
        self.assertEqual(P.copies, [])
        self.assertGreaterEqual(len(P.layers), 130)
        self.assertGreaterEqual(len(P.segments), 1)


@unittest.skipUnless(HAVE_ONNX, "onnx not installed")
class TestConstantNodes(unittest.TestCase):
    """opset <= 12 exports (Frigate route) carry int64 constants as nodes."""

    def test_constant_nodes_plan_like_initializers(self):
        from frigate_xdna.backends.xdna1 import plan_model

        base = _yolov9_t_like_model()
        m = onnx.ModelProto()
        m.CopyFrom(base)
        g = m.graph
        moved = [i for i in g.initializer if i.data_type == TensorProto.INT64]
        self.assertTrue(moved)
        names = {i.name for i in moved}
        keep = [i for i in g.initializer if i.name not in names]
        consts = [
            helper.make_node("Constant", [], [i.name], value=i, name="c_" + i.name)
            for i in moved
        ]
        del g.initializer[:]
        g.initializer.extend(keep)
        nodes = list(g.node)
        del g.node[:]
        g.node.extend(consts + nodes)
        P0 = plan_model.build(shape_inference.infer_shapes(base))
        P1 = plan_model.build(shape_inference.infer_shapes(m))
        self.assertEqual(len(P1.steps), len(P0.steps))
        self.assertEqual(P1.copies, P0.copies)


@unittest.skipUnless(HAVE_ONNX, "onnx not installed")
class TestNormalize(unittest.TestCase):
    """Passes that let unsimplified Frigate exports (dbro, WongKinYiu) plan."""

    def _pm(self):
        from frigate_xdna.backends.xdna1 import plan_model

        return plan_model

    def _model(self, nodes, inits, outputs, inputs=None):
        g = helper.make_graph(
            nodes,
            "g",
            inputs
            or [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8, 8])],
            outputs,
            initializer=inits,
        )
        return helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])

    def test_shape_gather_add_chain_folds_to_an_initializer(self):
        pm = self._pm()
        inits = []
        idx = _const(inits, "idx", [2])
        one = _const(inits, "one", [1])
        nodes = [
            helper.make_node("Shape", ["x"], ["s"]),
            helper.make_node("Gather", ["s", idx], ["h"], axis=0),
            helper.make_node("Add", ["h", one], ["h1"]),
            helper.make_node("Relu", ["x"], ["y"]),
        ]
        out = [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 8, 8])]
        m = pm.normalize(self._model(nodes, inits, out))
        self.assertEqual([n.op_type for n in m.graph.node], ["Relu"])
        got = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
        self.assertEqual(got["h1"].tolist(), [9])

    def test_data_path_nodes_are_never_folded(self):
        pm = self._pm()
        inits = []
        k = _const(inits, "k", [1.0], np.float32)
        nodes = [helper.make_node("Add", ["x", k], ["y"])]
        out = [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 8, 8])]
        m = pm.normalize(self._model(nodes, inits, out))
        self.assertEqual([n.op_type for n in m.graph.node], ["Add"])

    def test_unsqueeze_concat_reducesum_becomes_sum(self):
        pm = self._pm()
        inits = []
        ax = _const(inits, "ax", [0])
        nodes = [
            helper.make_node("Relu", ["x"], ["a"]),
            helper.make_node("Neg", ["x"], ["b"]),
            helper.make_node("Unsqueeze", ["a", ax], ["ua"]),
            helper.make_node("Unsqueeze", ["b", ax], ["ub"]),
            helper.make_node("Concat", ["ua", "ub"], ["c"], axis=0),
            helper.make_node("ReduceSum", ["c", ax], ["y"], keepdims=0),
        ]
        out = [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 8, 8])]
        m = pm.normalize(self._model(nodes, inits, out))
        self.assertEqual([n.op_type for n in m.graph.node], ["Relu", "Neg", "Sum"])
        self.assertEqual(list(m.graph.node[-1].input), ["a", "b"])

    def test_identity_resize_is_removed_but_real_resize_stays(self):
        pm = self._pm()
        inits = []
        same = _const(inits, "same", [1, 4, 8, 8])
        up = _const(inits, "up", [1, 4, 16, 16])
        nodes = [
            helper.make_node("Resize", ["x", "", "", same], ["r"], mode="nearest"),
            helper.make_node("Resize", ["r", "", "", up], ["y"], mode="nearest"),
        ]
        out = [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 16, 16])]
        m = pm.normalize(self._model(nodes, inits, out))
        self.assertEqual([n.op_type for n in m.graph.node], ["Resize"])
        self.assertEqual(m.graph.node[0].input[0], "x")


@unittest.skipUnless(HAVE_ONNX, "onnx not installed")
class TestOpsetTwelveForms(unittest.TestCase):
    def test_resize_x16_by_sizes_and_scales(self):
        from frigate_xdna.backends.xdna1 import plan_model as pm

        n = helper.make_node("Resize", ["x", "", "sc", "sz"], ["y"])
        init = {"sc": np.array([], np.float32), "sz": np.array([1, 64, 160, 160])}
        self.assertEqual(pm._resize_scale(n, init, {"x": [1, 64, 10, 10]}, "r"), 16)
        init = {"sc": np.array([1, 1, 16, 16], np.float32)}
        self.assertEqual(pm._resize_scale(n, init, {}, "r"), 16)
        with self.assertRaises(pm.PlanError):
            init = {"sc": np.array([1, 1, 32, 32], np.float32)}
            pm._resize_scale(n, init, {}, "r")

    def test_near_integer_resize_scales_are_not_rounded(self):
        from frigate_xdna.backends.xdna1 import plan_model as pm

        n = helper.make_node("Resize", ["x", "", "sc"], ["y"])
        for factor in (1.0, 2.0):
            near = np.nextafter(np.float32(factor), np.float32(100.0))
            for hw in ((near, near), (factor, near), (near, factor)):
                init = {"sc": np.array([1, 1, *hw], np.float32)}
                with self.assertRaises(pm.PlanError, msg=hw):
                    pm._resize_scale(n, init, {}, "r")
                self.assertFalse(pm._is_identity_resize(n, init, {}), msg=hw)
        init = {"sc": np.ones(4, np.float32)}
        self.assertTrue(pm._is_identity_resize(n, init, {}))
        for shape in ((2, 2), (1, 4), (4, 1)):
            init = {"sc": np.ones(shape, np.float32)}
            self.assertFalse(pm._is_identity_resize(n, init, {}), msg=shape)

    def test_resize_axes_and_non_1d_scales_validation(self):
        from frigate_xdna.backends.xdna1 import plan_model as pm

        # Incompatible subset/reordered axes must neither drop as identity nor validate
        bad_scales = {"sc": np.ones(4, np.float32)}
        for axes in ([2, 3], [0, 1, 3, 2]):
            n_axes = helper.make_node("Resize", ["x", "", "sc"], ["y"], axes=axes)
            self.assertFalse(pm._is_identity_resize(n_axes, bad_scales, {}))
            with self.assertRaises(pm.PlanError, msg=axes):
                pm._resize_scale(n_axes, bad_scales, {}, "r")

        n_two = helper.make_node("Resize", ["x", "", "sc"], ["y"], axes=[2, 3])
        two_scales = {"sc": np.ones(2, np.float32)}
        self.assertFalse(pm._is_identity_resize(n_two, two_scales, {}))
        with self.assertRaises(pm.PlanError):
            pm._resize_scale(n_two, two_scales, {}, "r")

        n_sz = helper.make_node("Resize", ["x", "", "", "sz"], ["y"], axes=[2, 3])
        sz_init = {"sz": np.array([1, 4, 8, 8], np.int64)}
        self.assertFalse(pm._is_identity_resize(n_sz, sz_init, {"x": [1, 4, 8, 8]}))
        with self.assertRaises(pm.PlanError):
            pm._resize_scale(n_sz, sz_init, {"x": [1, 4, 8, 8]}, "r")

        # normalize() must keep Resize with axes=[2, 3] instead of dropping it
        sc_init = numpy_helper.from_array(np.ones(4, np.float32), "sc")
        g = helper.make_graph(
            [
                helper.make_node(
                    "Resize", ["x", "", "sc"], ["r"], mode="nearest", axes=[2, 3]
                ),
                helper.make_node("Relu", ["r"], ["y"]),
            ],
            "g",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8, 8])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 8, 8])],
            [sc_init],
        )
        model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)])
        m = pm.normalize(model)
        self.assertEqual([node.op_type for node in m.graph.node], ["Resize", "Relu"])

        # Explicit full NCHW axes (positive or negative) work normally
        for axes in ([0, 1, 2, 3], [-4, -3, -2, -1]):
            n_ok = helper.make_node("Resize", ["x", "", "sc"], ["y"], axes=axes)
            self.assertTrue(pm._is_identity_resize(n_ok, bad_scales, {}))
            up_init = {"sc": np.array([1, 1, 2, 2], np.float32)}
            self.assertEqual(pm._resize_scale(n_ok, up_init, {}, "r"), 2)

        # Non-1D scales raise PlanError (never TypeError) in _resize_scale
        n_plain = helper.make_node("Resize", ["x", "", "sc"], ["y"])
        for vals in (np.ones((2, 2), np.float32), np.full((2, 2), 2.0, np.float32)):
            with self.assertRaises(pm.PlanError):
                pm._resize_scale(n_plain, {"sc": vals}, {}, "r")

    def test_split_sizes_from_attribute_plan_like_the_input_form(self):
        from frigate_xdna.backends.xdna1 import plan_model as pm

        base = _yolov9_t_like_model()
        m = onnx.ModelProto()
        m.CopyFrom(base)
        g = m.graph
        inits = {i.name: i for i in g.initializer}
        done = 0
        for n in g.node:
            if n.op_type == "Split" and len(n.input) > 1 and n.input[1] in inits:
                sizes = [int(v) for v in numpy_helper.to_array(inits[n.input[1]])]
                del n.input[1:]
                n.attribute.append(helper.make_attribute("split", sizes))
                done += 1
        if not done:
            self.skipTest("model has no Split with an input form")
        # the `split` attribute only exists before Split-13: declare the
        # converted fixture at opset 12 so it is a valid model
        del m.opset_import[:]
        m.opset_import.append(helper.make_opsetid("", 12))
        P0 = pm.build(shape_inference.infer_shapes(base))
        P1 = pm.build(shape_inference.infer_shapes(m))
        self.assertEqual(len(P1.steps), len(P0.steps))


@unittest.skipUnless(HAVE_ONNX, "needs onnx")
class TestEqualSplit(unittest.TestCase):
    """Split-13/18 equal form: no `split` input and no opset-12
    attribute, so the axis dimension is chunked by output count
    (the form onnxsim/PyTorch exports emit; issue #43)."""

    def _node(self, dim_outputs, axis=1, num_outputs=None):
        return helper.make_node(
            "Split", ["x"], [f"y{i}" for i in range(dim_outputs)],
            axis=axis, num_outputs=num_outputs, name="/sp")

    def test_sizes_match_onnxruntime_semantics(self):
        # Ground truth from onnxruntime 1.32 (Split num_outputs form,
        # opset 18): every output except the last gets ceil(dim/N); the
        # last gets the remainder — 10/3 -> [4,4,2], 7/3 -> [3,3,1],
        # 6/4 -> [2,2,2,0].
        from frigate_xdna.backends.xdna1 import plan_model as pm

        for dim, count, want in ((10, 3, [4, 4, 2]), (7, 3, [3, 3, 1]),
                                 (8, 4, [2, 2, 2, 2]), (10, 2, [5, 5]),
                                 (8, 2, [4, 4])):
            node = self._node(count, num_outputs=count)
            self.assertEqual(pm._equal_split_sizes(node, dim, 18), want,
                             (dim, count))

    def _refused(self, node, dim, opset=18):
        from frigate_xdna.backends.xdna1 import plan_model as pm

        with self.assertRaises(pm.PlanError):
            pm._equal_split_sizes(node, dim, opset)

    def test_remainder_that_empties_the_last_output_is_refused(self):
        # 6/4 -> [2,2,2,0]: an empty channel slot cannot be planned.
        self._refused(self._node(4, num_outputs=4), 6)

    def test_non_channel_axis_is_refused(self):
        self._refused(self._node(2, axis=0), 8)
        self._refused(self._node(2, axis=2), 8)

    def test_num_outputs_mismatch_is_refused(self):
        self._refused(self._node(2, num_outputs=3), 8)

    def test_split13_requires_even_divisibility(self):
        # Ground truth from onnxruntime 1.32, opset 13: the equal form
        # without `num_outputs` must divide evenly ("not evenly
        # splittable" otherwise) — unlike Split-18's remainder rule.
        from frigate_xdna.backends.xdna1 import plan_model as pm

        self.assertEqual(pm._equal_split_sizes(self._node(2), 8, 13),
                         [4, 4])
        self._refused(self._node(3), 10, opset=13)
        self._refused(self._node(3), 7, opset=13)

    def test_num_outputs_before_opset_18_is_refused(self):
        # The num_outputs attribute does not exist before Split-18.
        self._refused(self._node(2, num_outputs=2), 8, opset=13)

    def test_supplied_nonconstant_sizes_tensor_is_refused(self):
        # A supplied but unresolved sizes input defines the split: the
        # equal form must NOT be inferred from it. Point the sizes
        # input at a real computed tensor so the dangling-input guard
        # does not fire first — the Split-specific refusal is what
        # this pins.
        from frigate_xdna.backends.xdna1 import plan_model as pm

        base = _yolov9_mc_adown_model()
        m = onnx.ModelProto()
        m.CopyFrom(base)
        for n in m.graph.node:
            if n.op_type == "Split" and len(n.input) > 1:
                n.input[1] = n.input[0]  # computed tensor, not constant
                break
        else:
            self.skipTest("model has no sized Split")
        with self.assertRaises(pm.PlanError):
            pm.build(shape_inference.infer_shapes(m))

    def test_equal_form_plans_like_the_sized_form(self):
        # Same plan when the equal form replaces an all-equal sized
        # Split: identical step list, identical slot key set, and
        # identical channel slots (C, c0, li) for every former split
        # output that is slot-tracked; the DFL head is still found.
        from frigate_xdna.backends.xdna1 import make_artifact
        from frigate_xdna.backends.xdna1 import plan_model as pm

        base = _yolov9_mc_adown_model()
        m = onnx.ModelProto()
        m.CopyFrom(base)
        g = m.graph
        inits = {i.name: i for i in g.initializer}
        converted = []
        for n in g.node:
            if (n.op_type == "Split" and len(n.input) > 1
                    and n.input[1] in inits):
                sizes = [int(v) for v in
                         numpy_helper.to_array(inits[n.input[1]])]
                if len(set(sizes)) != 1:
                    continue  # only all-equal sizes can become the equal form
                del n.input[1:]
                n.attribute.append(helper.make_attribute(
                    "num_outputs", len(n.output)))
                converted.extend(n.output)
        if not converted:
            self.skipTest("model has no all-equal sized Split")
        # the `num_outputs` form only exists from Split-18: declare the
        # converted fixture at opset 18 so it is a valid model
        del m.opset_import[:]
        m.opset_import.append(helper.make_opsetid("", 18))
        P0 = pm.build(shape_inference.infer_shapes(base))
        P1 = pm.build(shape_inference.infer_shapes(m))
        self.assertEqual(len(P1.steps), len(P0.steps))
        self.assertEqual(sorted(P1.slots), sorted(P0.slots))
        compared = 0
        for out in converted:
            if out not in P0.slots:
                continue  # head-region tensors are not channel slots
            self.assertEqual(
                (P1.slots[out].C, P1.slots[out].c0, P1.slots[out].li),
                (P0.slots[out].C, P0.slots[out].c0, P0.slots[out].li), out)
            compared += 1
        self.assertGreater(compared, 0)
        self.assertIsNotNone(
            make_artifact.detect_dfl_head(m, P1, P1.head_tensors))

    def test_uneven_equal_split_channel_slots(self):
        # A 10-channel tensor split 3 ways: slot sizes [4, 4, 2] as
        # contiguous views of the source region (the ORT/ceil
        # semantics carried into the plan, not just the size table).
        from frigate_xdna.backends.xdna1 import plan_model as pm

        rng = np.random.default_rng(3)
        inits, nodes = [], []
        y = _conv_node(inits, nodes, "cv1", "images", 3, 10, 3, 2, rng=rng)
        nodes.append(self._node(3, num_outputs=3))
        nodes[-1].input[0] = y
        nodes.append(helper.make_node("Concat", ["y0", "y1", "y2"], ["cat"],
                                      axis=1, name="/cat"))
        out = _conv_node(inits, nodes, "cv4", "cat", 10, 18, 1,
                         silu=False, rng=rng)
        g = helper.make_graph(
            nodes, "uneven",
            [helper.make_tensor_value_info("images", TensorProto.FLOAT,
                                           [1, 3, 320, 320])],
            [helper.make_tensor_value_info(out, TensorProto.FLOAT, None)],
            inits)
        m = shape_inference.infer_shapes(
            helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)]))
        P = pm.build(m)
        self.assertEqual([P.slots[t].C for t in ("y0", "y1", "y2")],
                         [4, 4, 2])
        for t, start in (("y0", 0), ("y1", 4), ("y2", 8)):
            sl = P.slots[t]
            live = [(i, v) for i, v in enumerate(sl.li) if v != -1]
            # the split's channels occupy exactly the source window
            # [start, start + C) of the 32-aligned region, remapped
            # to 0..C-1: [0:4], [4:8], [8:10]
            self.assertEqual([i for i, _ in live],
                             list(range(start, start + sl.C)), t)
            self.assertEqual([v for _, v in live], list(range(sl.C)), t)
        self.assertEqual(P.slots["cat"].C, 10)


@unittest.skipUnless(HAVE_ONNX, "onnx not installed")
class TestSiblingViewOverlap(unittest.TestCase):
    """Neighbouring unaligned Split windows share only zero-weight padding."""

    def _plan(self, written=()):
        from types import SimpleNamespace

        from frigate_xdna.backends.xdna1 import plan_model

        a_li = [-1] * 384
        for k in range(360):
            a_li[240 - 224 + k] = k
        b_li = [-1] * 512
        for k in range(480):
            b_li[600 - 576 + k] = k
        slots = {
            "a": plan_model.Slot("a", 1, 360, a_li, "r", 224),
            "b": plan_model.Slot("b", 1, 480, b_li, "r", 576),
        }
        layers = [SimpleNamespace(out_tensor=t) for t in written]
        return plan_model, SimpleNamespace(slots=slots, layers=layers, steps=[])

    def test_disjoint_readonly_windows_may_overlap_in_padding(self):
        pm, P = self._plan()
        self.assertTrue(pm._disjoint_readonly_views(P, "a", "b"))

    def test_a_written_slot_never_overlaps(self):
        pm, P = self._plan(written=["b"])
        self.assertFalse(pm._disjoint_readonly_views(P, "a", "b"))

    def test_overlapping_live_channels_are_refused(self):
        pm, P = self._plan()
        P.slots["b"].li[0] = 0  # position 576 is live in both windows
        self.assertFalse(pm._disjoint_readonly_views(P, "a", "b"))

    def test_identity_resize_on_a_split_window_is_kept(self):
        from frigate_xdna.backends.xdna1 import plan_model as pm

        inits = []
        sz = _const(inits, "sz", [1, 4, 8, 8])
        sp = _const(inits, "sp", [2, 2])
        nodes = [
            helper.make_node("Split", ["x", sp], ["a", "b"], axis=1),
            helper.make_node("Resize", ["a", "", "", sz], ["r"], mode="nearest"),
        ]
        out = [helper.make_tensor_value_info("r", TensorProto.FLOAT, [1, 4, 8, 8])]
        inp = [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8, 8])]
        g = helper.make_graph(nodes, "g", inp, out, initializer=inits)
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
        ops = [n.op_type for n in pm.normalize(m).graph.node]
        self.assertEqual(ops, ["Split", "Resize"])


@unittest.skipUnless(HAVE_ONNX, "needs onnx")
class TestSliceBounds(unittest.TestCase):
    """Slice bounds follow ONNX semantics or are refused; never planned as literal."""

    INT64_MAX = 2**63 - 1

    def _model(self, start, end, steps=None):
        from frigate_xdna.backends.xdna1 import plan_model  # noqa: F401

        m = _tiny_model()
        by_name = {i.name: i for i in m.graph.initializer}
        by_name["st1"].CopyFrom(numpy_helper.from_array(
            np.array([start], np.int64), "st1"))
        by_name["en1"].CopyFrom(numpy_helper.from_array(
            np.array([end], np.int64), "en1"))
        if steps is not None:
            m.graph.initializer.append(numpy_helper.from_array(
                np.array([steps], np.int64), "stp1"))
            node = next(n for n in m.graph.node if n.name == "/m/model.0/Slice1")
            node.input.append("stp1")
        return m

    def test_to_the_end_encoding_plans_like_the_explicit_end(self):
        from frigate_xdna.backends.xdna1 import plan_model

        want = plan_model.build(self._model(32, 64), 128).slots["s1"]
        for start, end in ((32, self.INT64_MAX), (-32, self.INT64_MAX), (-32, 64)):
            got = plan_model.build(self._model(start, end), 128).slots["s1"]
            self.assertEqual((got.C, got.c0, got.li), (want.C, want.c0, want.li))

    def test_unrepresentable_slices_are_refused(self):
        from frigate_xdna.backends.xdna1 import plan_model

        for start, end, steps in (
            (32, 64, 2),  # strided
            (40, 40, None),  # empty
            (48, 16, None),  # inverted
            (100, self.INT64_MAX, None),  # starts past the end
        ):
            with self.assertRaises(plan_model.PlanError, msg=(start, end, steps)):
                plan_model.build(self._model(start, end, steps), 128)


@unittest.skipUnless(HAVE_ONNX, "needs onnx")
class TestArtifactBounds(unittest.TestCase):
    def _plan_dict(self):
        from frigate_xdna.backends.xdna1 import plan_io, plan_model

        P = plan_model.build(_tiny_model(), 128)
        return plan_io.runtime_plan(P, P.head_tensors)

    def test_valid_plan_loads(self):
        from frigate_xdna.backends.xdna1 import plan_io

        P = plan_io.load_runtime_plan(self._plan_dict())
        self.assertGreater(len(P.regions), 0)

    def test_region_outside_the_arena_is_refused(self):
        import json

        from frigate_xdna.backends.xdna1 import plan_io

        for field, value in (("base", 1 << 40), ("base", -1), ("pitch", 0)):
            d = json.loads(json.dumps(self._plan_dict()))
            name = next(iter(d["regions"]))
            d["regions"][name][field] = value
            with self.assertRaises(ValueError, msg=(field, value)):
                plan_io.load_runtime_plan(d)

    def test_too_many_members_are_refused(self):
        import io
        import tarfile
        import tempfile

        from frigate_xdna.backends.xdna1 import plan_io

        path = os.path.join(tempfile.mkdtemp(), "m.rai")
        with tarfile.open(path, "w") as tf:
            for i in range(plan_io.MAX_MEMBERS + 2):
                ti = tarfile.TarInfo(f"seg{i}_{i + 1}.bin")
                ti.size = 1
                tf.addfile(ti, io.BytesIO(b"x"))
        with self.assertRaises(ValueError):
            plan_io.read(path)


@unittest.skipUnless(HAVE_ONNX, "needs onnx")
class TestWaveAndUnsplit(unittest.TestCase):
    def _dual_branch_model(self, cout_wide=256):
        rng = np.random.default_rng(7)
        inits, nodes = [], []
        b0 = _conv_node(inits, nodes, "stem0", "images", 3, 32, 3, 2, rng=rng)
        b1 = _conv_node(inits, nodes, "stem1", "images", 3, 32, 3, 2, rng=rng)
        s0 = _conv_node(inits, nodes, "s0", b0, 32, cout_wide, 3, 2, rng=rng)
        s1 = _conv_node(inits, nodes, "s1", b1, 32, 64, 3, 2, rng=rng)
        t0 = _conv_node(inits, nodes, "t0", s0, cout_wide, cout_wide, 3, 1, rng=rng)
        t1 = _conv_node(inits, nodes, "t1", s1, 64, 64, 3, 1, rng=rng)
        nodes.append(
            helper.make_node("Concat", [t0, t1], ["cat"], name="/m/cat/Concat", axis=1)
        )
        out = _conv_node(
            inits, nodes, "head", "cat", cout_wide + 64, 18, 1, silu=False, rng=rng
        )
        g = helper.make_graph(
            nodes,
            "dual_branch",
            [
                helper.make_tensor_value_info(
                    "images", TensorProto.FLOAT, [1, 3, 320, 320]
                )
            ],
            [helper.make_tensor_value_info(out, TensorProto.FLOAT, None)],
            inits,
        )
        return shape_inference.infer_shapes(
            helper.make_model(g, opset_imports=[helper.make_opsetid("", 14)])
        )

    def test_wide_ts_convs_emit_single_layer_without_128_split(self):
        from frigate_xdna.backends.xdna1 import plan_model

        P = plan_model.build(self._dual_branch_model(cout_wide=256), 64)
        self.assertEqual(plan_model.check(P), [])
        s0_layers = [L for L in P.layers if L.node == "/m/s0/Conv"]
        t0_layers = [L for L in P.layers if L.node == "/m/t0/Conv"]
        self.assertEqual(len(s0_layers), 1)
        self.assertEqual(len(t0_layers), 1)
        self.assertEqual(s0_layers[0].spec.N, 256)
        self.assertEqual(t0_layers[0].spec.N, 256)

    def test_im2col_dedup_and_wave_coalescing(self):
        from frigate_xdna.backends.xdna1 import plan_model

        P = plan_model.build(self._dual_branch_model(cout_wide=256), 64)
        im2cols = [
            st[1] for st in P.steps if st[0] == "host" and st[1].kind == "im2col_img"
        ]
        self.assertEqual(len(im2cols), 1)
        stems = [L for L in P.layers if L.node in ("/m/stem0/Conv", "/m/stem1/Conv")]
        self.assertEqual(len(stems), 2)
        self.assertEqual(stems[0].spec.in_base, stems[1].spec.in_base)
        # [im2col] -> [stem0, stem1] -> [planes0, planes1] -> [s0, s1, t0, t1, head]
        self.assertEqual(P.segments, [(0, 2), (2, 7)])


if __name__ == "__main__":
    unittest.main()
