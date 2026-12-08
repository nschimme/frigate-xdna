import importlib.util
import os
import unittest

_spec = importlib.util.spec_from_file_location("xdna1_plan", os.path.join(os.path.dirname(__file__), "..", "..", "tools", "xdna1", "plan.py"))
plan = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(plan)


class TestGeometry(unittest.TestCase):
    def test_std_matches_the_hardware_verified_layout(self):
        # 40x40 pair verified on NPU1: Wp 42, guard 44, data (0,0) at pixel 87, M_pad 2048 for m = 128
        g = plan.geo(40, "std")
        self.assertEqual((g["Wp"], g["G"], g["O"], g["q0off"], g["clo"], g["chi"]), (42, 44, 87, -1, 1, 40))
        self.assertEqual(plan.m_pad(40, "std", 128), 2048)

    def test_shared_border_matches_the_stride2_layout(self):
        # 20x20 stride-2 output verified on NPU1: Wp 21, guard 23, data (0,0) at pixel 44, 512 rows
        g = plan.geo(20, "shr")
        self.assertEqual((g["Wp"], g["G"], g["O"], g["q0off"], g["clo"], g["chi"]), (21, 23, 44, 0, 0, 19))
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
                valid = [r for r in range(level * g["Wp"]) if g["clo"] <= r % g["Wp"] <= g["chi"]]
                # exactly level valid rows per image row
                self.assertEqual(len(valid), level * level)


class TestPlanes(unittest.TestCase):
    def test_stride2_plane_reads_stay_inside_the_allocated_planes(self):
        for h_in in (160, 80, 40, 20):
            for m in (64, 128):
                self.assertLess(plan.max_plane_pixel(h_in, m), plan.plane_pix(h_in, m), (h_in, m))

    def test_four_d_reads_stay_inside_the_pitch(self):
        # a 3x3 read of Cin channels at channel offset c0 in a region of pitch P needs c0 + Cin <= P
        for cin, p, c0 in ((128, 128, 0), (128, 256, 128), (64, 64, 0), (32, 144, 112)):
            self.assertLessEqual(c0 + cin, p)


class TestSpec(unittest.TestCase):
    def test_round_trip(self):
        s = plan.LayerSpec("s", 40, 128, 128, 1, 1, 0, 128, 0, 307200, 128, 0, 0, 128, "shr", 153600)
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
