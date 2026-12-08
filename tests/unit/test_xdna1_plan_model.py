import os
import sys
import unittest

import numpy as np

try:
    import onnx
    from onnx import TensorProto, helper, numpy_helper, shape_inference

    HAVE_ONNX = True
except ImportError:  # pragma: no cover
    HAVE_ONNX = False

_dir = os.path.join(os.path.dirname(__file__), "..", "..", "tools", "xdna1")
sys.path.insert(0, os.path.abspath(_dir))


def _tiny_model():
    """A tiny model with the block types of the real one.

    images -> conv0 (3x3 s2) -> cv1 1x1 -> slice -> 3x3 on slice1 ->
    Add(slice1, conv) -> Concat(slice0, add) -> 1x1 head conv (identity).
    All convs but the head are followed by SiLU.
    """
    rng = np.random.default_rng(0)
    inits, nodes = [], []

    def conv(name, x, cin, cout, k, stride=1, silu=True):
        w = rng.standard_normal((cout, cin, k, k)).astype(np.float32) * 0.1
        b = rng.standard_normal(cout).astype(np.float32) * 0.1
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
                name=f"/m/model.0/{name}/Conv",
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
                name=f"/m/model.0/{name}/Sigmoid",
            )
        )
        nodes.append(
            helper.make_node(
                "Mul",
                [name + "_c", name + "_s"],
                [name + "_a"],
                name=f"/m/model.0/{name}/Mul",
            )
        )
        return name + "_a"

    def const(name, vals):
        inits.append(numpy_helper.from_array(np.array(vals, np.int64), name))
        return name

    x0 = conv("c0", "images", 3, 64, 3, 2)  # 40x40 -> 20x20, 64 ch (layer 0)
    y = conv("cv1", x0, 64, 64, 1)
    nodes.append(
        helper.make_node(
            "Slice",
            [y, const("st0", [0]), const("en0", [32]), const("ax", [1])],
            ["s0"],
            name="/m/model.0/Slice0",
        )
    )
    nodes.append(
        helper.make_node(
            "Slice",
            [y, const("st1", [32]), const("en1", [64]), const("ax1", [1])],
            ["s1"],
            name="/m/model.0/Slice1",
        )
    )
    a = conv("cv2", "s1", 32, 32, 3)
    nodes.append(helper.make_node("Add", ["s1", a], ["sum"], name="/m/model.0/Add"))
    nodes.append(
        helper.make_node(
            "Concat", ["s0", "sum"], ["cat"], name="/m/model.0/Concat", axis=1
        )
    )
    out = conv("cv4", "cat", 64, 18, 1, silu=False)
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


@unittest.skipUnless(HAVE_ONNX, "onnx not installed")
class TestPlanModelSynthetic(unittest.TestCase):
    def setUp(self):
        import plan_model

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
        y, s1, a, summ = (self.P.slots[k] for k in ("cv1_a", "s1", "cv2_a", "sum"))
        self.assertEqual(s1.region, y.region)
        self.assertEqual(s1.c0, y.c0 + 32)
        self.assertEqual(
            summ.region, self.P.slots["cat"].region
        )  # Add and Concat share one region

    def test_layers_and_specs(self):
        kinds = [(e.spec.kind, e.spec.mode, e.spec.Nreal) for e in self.P.layers]
        self.assertEqual(
            kinds, [("s", 1, 64), ("p", 1, 64), ("t", 1, 32), ("p", 0, 18)]
        )
        head = self.P.layers[3].spec
        self.assertEqual(head.Cin, 96)  # stored width of the concat: 32 + 2 x 32
        self.assertEqual(head.N, 128)

    def test_consumer_weights_duplicate_the_add_rows(self):
        head = self.P.layers[3]
        w = head.w  # (18, 96, 1, 1) stored weights
        np.testing.assert_array_equal(
            w[:, 32:64], w[:, 64:96]
        )  # x and y terms of the sum share their weights

    def test_arena_sizes_are_consistent(self):
        total = sum(
            r["pix"] * r["pitch"] for r in self.P.regions.values() if not r.get("skip")
        )
        self.assertGreaterEqual(self.P.act_elems, total)
        self.assertEqual(
            self.P.w_elems, sum((e.spec.K + 32) * e.spec.N for e in self.P.layers)
        )


@unittest.skipUnless(
    HAVE_ONNX
    and os.environ.get("MODEL")
    and os.path.exists(os.environ.get("MODEL", "")),
    "set MODEL to the target ONNX to run the whole-model plan check",
)
class TestPlanModelReal(unittest.TestCase):
    def test_whole_model_static_check(self):
        import plan_model

        P = plan_model.build(
            shape_inference.infer_shapes(onnx.load(os.environ["MODEL"])), 128
        )
        self.assertEqual(plan_model.check(P), [])
        self.assertEqual(P.copies, [])
        self.assertEqual(len(P.layers), 141)
        self.assertEqual(len(P.segments), 8)


if __name__ == "__main__":
    unittest.main()
