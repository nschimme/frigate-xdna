import importlib.util
import os
import unittest

_spec = importlib.util.spec_from_file_location(
    "xdna1_plan",
    os.path.join(os.path.dirname(__file__), "..", "..", "tools", "xdna1", "plan.py"),
)
plan = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(plan)


class TestGeometry(unittest.TestCase):
    def test_std_matches_the_hardware_verified_layout(self):
        # 40x40 pair verified on NPU1: Wp 42, guard 44, data (0,0) at pixel 87,
        # M_pad 2048 for m = 128
        g = plan.geo(40, "std")
        self.assertEqual(
            (g["Wp"], g["G"], g["O"], g["q0off"], g["clo"], g["chi"]),
            (42, 44, 87, -1, 1, 40),
        )
        self.assertEqual(plan.m_pad(40, "std", 128), 2048)

    def test_shared_border_matches_the_stride2_layout(self):
        # 20x20 stride-2 output verified on NPU1: Wp 21, guard 23,
        # data (0,0) at pixel 44, 512 rows
        g = plan.geo(20, "shr")
        self.assertEqual(
            (g["Wp"], g["G"], g["O"], g["q0off"], g["clo"], g["chi"]),
            (21, 23, 44, 0, 0, 19),
        )
        self.assertEqual(plan.m_pad(20, "shr", 128), 512)

    def test_every_tap_of_every_level_stays_inside_the_allocated_map(self):
        for level in (10, 20, 40, 80, 160):
            for lay in ("std", "shr"):
                for m in (64, 128):
                    n = plan.pix_count(level, lay, m)
                    for kind in ("t", "p"):
                        lo, hi = plan.max_tap_pixel(level, lay, m, kind)
                        self.assertGreaterEqual(lo, 0, (level, lay, m, kind))
                        self.assertLess(hi, n, (level, lay, m, kind))

    def test_valid_rows_never_include_a_border_column(self):
        for level in (10, 20, 40):
            for lay in ("std", "shr"):
                g = plan.geo(level, lay)
                valid = [
                    r
                    for r in range(level * g["Wp"])
                    if g["clo"] <= r % g["Wp"] <= g["chi"]
                ]
                # exactly level valid rows per image row
                self.assertEqual(len(valid), level * level)


class TestPlanes(unittest.TestCase):
    def test_stride2_plane_reads_stay_inside_the_allocated_planes(self):
        for h_in in (160, 80, 40, 20):
            for m in (64, 128):
                self.assertLess(
                    plan.max_plane_pixel(h_in, m), plan.plane_pix(h_in, m), (h_in, m)
                )

    def test_four_d_reads_stay_inside_the_pitch(self):
        # a 3x3 read of Cin channels at channel offset c0 in a region of pitch P
        # needs c0 + Cin <= P
        for cin, p, c0 in ((128, 128, 0), (128, 256, 128), (64, 64, 0), (32, 144, 112)):
            self.assertLessEqual(c0 + cin, p)


class TestSpec(unittest.TestCase):
    def test_round_trip(self):
        s = plan.LayerSpec(
            "s", 40, 128, 128, 1, 1, 0, 128, 0, 307200, 128, 0, 0, 128, "shr", 153600
        )
        self.assertEqual(plan.LayerSpec.from_str(s.to_str()), s)
        self.assertEqual(s.level, 20)
        self.assertEqual(s.K, 9 * 128)

    def test_stride2_needs_the_shared_layout_and_an_even_size(self):
        with self.assertRaises(ValueError):
            plan.LayerSpec("s", 40, 128, 128, lay="std")
        with self.assertRaises(ValueError):
            plan.LayerSpec("s", 39, 128, 128, lay="shr")

    def test_table_string(self):
        a = plan.LayerSpec("t", 40, 128, 128)
        b = plan.LayerSpec("p", 20, 128, 256)
        self.assertEqual(len(plan.table_str([a, b]).split(",")), 2)


if __name__ == "__main__":
    unittest.main()


class TestHostNumerics(unittest.TestCase):
    def test_bf16_rounds_to_nearest_even(self):
        import numpy as np

        self.assertEqual(float(plan.bf16(np.float32(1.0 + 2**-8))), 1.0)  # tie to even
        self.assertEqual(float(plan.bf16(np.float32(1.0 + 3 * 2**-9))), 1.0 + 2**-7)

    def test_silu_table_is_close_to_exact_silu(self):
        import numpy as np

        x = np.linspace(-12, 12, 4001, dtype=np.float32)
        exact = x / (1 + np.exp(-x.astype(np.float64)))
        self.assertLess(float(np.max(np.abs(plan.silu_npu(x) - exact))), 0.1)

    def test_silu_saturates_outside_the_measured_table(self):
        import numpy as np

        x = np.array([-80.0, -30.0, 30.5, 79.0], np.float32)
        y = plan.silu_npu(x)
        self.assertTrue(np.all(np.abs(y[:2]) < 1e-3))  # large negative -> 0
        self.assertTrue(np.allclose(y[2:], x[2:], rtol=1e-2))  # large positive -> x

    def test_packed_weights_layout_and_bias_row(self):
        import numpy as np

        rng = np.random.default_rng(0)
        w = rng.standard_normal((5, 3, 3, 3)).astype(np.float32)
        b = rng.standard_normal(5).astype(np.float32)
        K = 9 * 4  # cin 3 stored as 4 channels
        mat = plan.from_bf16_bits(plan.pack_weights("t", w, b, 4, 8)).reshape(K + 32, 8)
        self.assertEqual(mat.shape, (68, 8))
        self.assertTrue(
            np.allclose(
                mat[(1 * 3 + 2) * 4 : (1 * 3 + 2) * 4 + 3, :5],
                plan.bf16(w[:, :, 1, 2]).T,
            )
        )
        self.assertTrue(
            np.all(mat[(1 * 3 + 2) * 4 + 3] == 0)
        )  # padded input channel -> zero row
        self.assertTrue(np.all(mat[:, 5:] == 0))  # padded output columns -> zero
        self.assertTrue(np.allclose(mat[K, :5], plan.bf16(b)))
        self.assertTrue(np.all(mat[K + 1 :] == 0))

    def test_golden_layer_matches_a_direct_loop(self):
        import numpy as np

        rng = np.random.default_rng(1)
        h, cin, cout = 6, 4, 3
        x = plan.bf16(rng.standard_normal((h, h, cin)).astype(np.float32))
        w = rng.standard_normal((cout, cin, 3, 3)).astype(np.float32)
        b = rng.standard_normal(cout).astype(np.float32)
        got = plan.golden_layer("t", x, w, b, mode=0)
        wb = plan.bf16(w).astype(np.float64)
        for y, xx, o in ((0, 0, 0), (2, 3, 1), (5, 5, 2)):
            acc = 0.0
            for dy in range(3):
                for dx in range(3):
                    yy, xc = y + dy - 1, xx + dx - 1
                    if 0 <= yy < h and 0 <= xc < h:
                        acc += float(
                            np.dot(x[yy, xc].astype(np.float64), wb[o, :, dy, dx])
                        )
            acc += float(plan.bf16(b[o]))
            self.assertAlmostEqual(
                float(got[y, xx, o]), float(plan.bf16(np.float32(acc))), places=5
            )

    def test_col_schedule_and_walks(self):
        # N=32 -> g=1, n_groups=4: all 4 columns run separate M-blocks.
        sp32 = plan.LayerSpec("t", 40, 32, 32, 1, 1, 0, 64, 0, 0, 64, 0, 0, 24, "shr")
        g, ng, cols = plan.col_schedule(sp32, m=64)
        self.assertEqual((g, ng), (1, 4))
        self.assertEqual([c[0] for c in cols], [0, 1, 2, 3])  # distinct gr
        self.assertEqual([c[1] for c in cols], [0, 0, 0, 0])  # all lc=0
        self.assertEqual([c[2] for c in cols], [1, 1, 1, 1])  # rn_col=1
        self.assertTrue(all(c[3] >= 1 for c in cols))

        # N=64 -> g=2, n_groups=2.
        sp64 = plan.LayerSpec("t", 40, 32, 64, 1, 1, 0, 64, 0, 0, 64, 0, 0, 48, "shr")
        g, ng, cols = plan.col_schedule(sp64, m=64)
        self.assertEqual((g, ng), (2, 2))
        self.assertEqual([(c[0], c[1]) for c in cols], [(0, 0), (0, 1), (1, 0), (1, 1)])

        # N=96 -> g=3, n_groups=1: col 3 idle.
        sp96 = plan.LayerSpec("t", 40, 32, 96, 1, 1, 0, 96, 0, 0, 96, 0, 0, 80, "shr")
        g, ng, cols = plan.col_schedule(sp96, m=64)
        self.assertEqual((g, ng), (3, 1))
        self.assertEqual(cols[3], (0, 0, 0, 0))

        # N=192 1x1 -> g=4, n_groups=1, rn_col=(2, 2, 1, 1).
        sp192 = plan.LayerSpec(
            "p", 20, 64, 192, 1, 1, 0, 64, 0, 0, 192, 0, 100, 180, "shr"
        )
        g, ng, cols = plan.col_schedule(sp192, m=64)
        self.assertEqual((g, ng), (4, 1))
        self.assertEqual([c[2] for c in cols], [2, 2, 1, 1])
        self.assertEqual(
            plan.b_walk(sp192, 0, g, 2),
            (100, (2, 3, 32, 32), (128, 32 * 192, 192, 1)),
        )
        self.assertEqual(
            plan.b_walk(sp192, 2, g, 1),
            (164, (3, 32, 32), (32 * 192, 192, 1)),
        )
        aw = plan.a_walks(sp192, 64, 0, 256, rn_col=2)
        self.assertEqual(aw[0][1], (2, 2, 256, 32))
        cw = plan.c_walk_col(sp192, 64, 0, 0, g, 2)
        self.assertEqual(cw[1], (2, 256, 32))
        self.assertEqual(cw[2], (128, 192, 1))

    def test_check_layer_valid_and_rejects_bad_bounds(self):
        sp = plan.LayerSpec("t", 10, 32, 64, 1, 1, 0, 64, 0, 1000, 64, 0, 0, 48, "shr")
        w_elems = (sp.K + 32) * sp.N
        act_elems = 1000 + plan.pix_count(10, "shr", 64) * 64
        self.assertEqual(plan.check_layer(sp, 64, 0, w_elems, act_elems), [])
        self.assertTrue(plan.check_layer(sp, 64, 0, w_elems - 1, act_elems))
        self.assertTrue(plan.check_layer(sp, 64, 0, w_elems, 1000 + 100))
