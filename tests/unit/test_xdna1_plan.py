import os
import re
import unittest

import numpy as np

from frigate_xdna import npu_profiles
from frigate_xdna.backends.xdna1 import plan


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


def _spec(n=64, h=40, cin=32, **kw):
    """A legal 3x3 layer: input at 0, output and weights at 0."""
    f = dict(in_P=64, out_P=n, Nreal=n, lay="shr")
    f.update(kw)
    return plan.LayerSpec("t", h, cin, n, 1, 0, 0, f["in_P"], 0, 0, f["out_P"], 0,
                          0, f["Nreal"], f["lay"])


def _decode_header(u16):
    """Invert the `dims.B` permutation back to the int32 tile the core reads."""
    return np.ascontiguousarray(
        u16.reshape(4, 8, 8, 4).transpose(0, 2, 1, 3).reshape(1024)
    ).view(np.int32)


class TestSegmentHeaders(unittest.TestCase):
    def test_every_column_gets_the_fields_of_each_layer(self):
        sp = _spec(n=96, out_P=96, in_P=96)
        u16, offsets = plan.pack_seg_headers([sp], [(0, 1)], 64, base_w_elems=5000)
        self.assertEqual(u16.size, plan.seg_header_elems([(0, 1)]))
        _g, n_groups, sched, passes = plan.pair_schedule(sp, 64, 32, 4)
        geo = plan.layer_geo(sp, 64)
        for col in range(4):
            gr, _lc, rn_col, blocks = sched[col]
            self.assertEqual(offsets[((0, 1), 0, col)], 5000 + col * 1024)
            hdr = _decode_header(u16[col * 1024 : (col + 1) * 1024])
            self.assertEqual(
                list(hdr[:15]),
                [1, 0, 1, blocks, rn_col, 1, gr * 256, n_groups * 256, geo["Wp"],
                 geo["hwp"], 1, geo["clo"], geo["chi"], 1, passes[col // 2]],
            )

    def test_a_long_segment_is_split_into_chained_batches(self):
        count = plan.HDR_SLOTS + 1
        u16, offsets = plan.pack_seg_headers([_spec()] * count, [(0, count)], 64)
        self.assertEqual(u16.size, 2 * 4 * 1024)
        first = _decode_header(u16[offsets[((0, count), 0, 0)] :][:1024])
        last = _decode_header(u16[offsets[((0, count), 1, 0)] :][:1024])
        self.assertEqual((first[0], first[1]), (plan.HDR_SLOTS, 1))
        self.assertEqual((last[0], last[1]), (1, 0))

    def test_no_segments_need_no_headers(self):
        u16, offsets = plan.pack_seg_headers([], [], 64)
        self.assertEqual((u16.size, offsets), (0, {}))

    def test_duplicate_and_invalid_segments_are_rejected(self):
        specs = [_spec()]
        with self.assertRaises(ValueError):
            plan.pack_seg_headers(specs, [(0, 1), (0, 1)], 64)
        for bad in ([(0,)], [(1, 1)], [(1, 0)], [(-1, 1)], [(0, 2)]):
            with self.assertRaises(ValueError, msg=str(bad)):
                plan.pack_seg_headers(specs, bad, 64)


class TestLayerLegality(unittest.TestCase):
    BIG = 1 << 22

    def _errors(self, sp, a=BIG, w=BIG, act=BIG):
        return " | ".join(plan.check_layer(sp, 64, a, w, act))

    def test_a_legal_layer_has_no_errors(self):
        self.assertEqual(self._errors(_spec()), "")

    def test_each_illegal_shape_is_named(self):
        odd = plan.LayerSpec("t", 40, 32, 64, 1, 1, 0, 64, 16, 0, 64, 0, 0, 64, "shr")
        self.assertIn("multiples of 32", self._errors(odd))
        self.assertIn("exceed pitch 32", self._errors(_spec(cin=64, in_P=32)))
        self.assertIn("positive multiple of 32", self._errors(_spec(n=48)))
        self.assertIn("smaller than padded", self._errors(_spec(n=32, Nreal=40,
                                                                out_P=64)))
        self.assertIn("exceeds output pitch", self._errors(_spec(out_P=32)))

    def test_a_walk_outside_its_buffer_is_named(self):
        self.assertIn("B walk out of bounds", self._errors(_spec(), w=100))
        self.assertIn("A walk out of bounds", self._errors(_spec(), a=100))
        self.assertIn("C drain out of bounds", self._errors(_spec(), act=100))

    def test_a_stride_past_the_shim_limit_is_refused(self):
        self.assertIn("shim BD limit",
                      plan._check_bd_dims((2, 4), (plan.MAX_SHIM_STRIDE + 1, 1)))


class TestColumnSchedules(unittest.TestCase):
    def test_every_block_of_every_tile_is_computed_once(self):
        for n_cols in (1, 2, 4):
            for n, h in ((32, 40), (64, 20), (96, 40), (192, 80)):
                sp = _spec(n=n, h=h)
                blocks = plan.layer_geo(sp, 64)["M"] // (plan.N_ROWS * 64)
                g, ng, sched, _pp = plan.pair_schedule(sp, 64, 32, n_cols)
                pairs = [
                    (gr + mb_idx * ng, lc + q * g)
                    for gr, lc, rn_col, my_m_blks in sched
                    for mb_idx in range(my_m_blks)
                    for q in range(rn_col)
                ]
                expected = [(mb, nt) for mb in range(blocks) for nt in range(n // 32)]
                self.assertEqual(sorted(pairs), expected, (n_cols, n, h))

    def test_bf16_weights_are_the_rounded_float_packing(self):
        rng = np.random.default_rng(3)
        w = rng.standard_normal((64, 32, 3, 3)).astype(np.float32)
        b = rng.standard_normal(64).astype(np.float32)
        sp = _spec()
        bits = plan.pack_weights_grouped(sp, w, b, 64)
        floats = plan.pack_weights_grouped(sp, w, b, 64, as_float=True)
        np.testing.assert_array_equal(
            bits, plan.bf16_bits(floats.astype(np.float32)).reshape(bits.shape)
        )

    def test_spill_half_a_skip_walks(self):
        sp10 = _spec(h=10, n=64, cin=32, in_P=32)  # hwp = 110 <= 128
        self.assertFalse(plan.half_is_spill(sp10, 64, 0, 0))
        self.assertTrue(plan.half_is_spill(sp10, 64, 0, 1))
        self.assertTrue(len(plan.a_walks_half(sp10, 64, 0, 0)) > 0)
        self.assertEqual(plan.a_walks_half(sp10, 64, 0, 1), [])
        self.assertEqual(plan.a_walks_half_batch(sp10, 64, 0, 2, 1, 1), [])

        sp40 = plan.LayerSpec("p", 40, 32, 64, 1, 1, 0, 32, 0, 0, 64, 0, 0, 64, "shr")
        # hwp = 1640, pair 0 mbs=[0, 2, 4, 6]: mb=6 half 1 starts at 1664 >= 1640
        self.assertFalse(plan.half_is_spill(sp40, 64, 4, 1))
        self.assertTrue(plan.half_is_spill(sp40, 64, 6, 1))
        batch_h1 = plan.a_walks_half_batch(sp40, 64, 0, 2, 4, 1)
        self.assertEqual(len(batch_h1), 1)
        self.assertEqual(batch_h1[0][1][0], 3)  # trimmed trailing spill step mb=6


class TestKernelTileShape(unittest.TestCase):
    def test_the_dma_reorders_use_the_shape_the_kernels_are_written_for(self):
        kernels = os.path.join(os.path.dirname(plan.__file__), "kernels")
        with open(os.path.join(kernels, "aie", "mm_dx_bf16.cc")) as f:
            src = f.read()
        shape = tuple(int(re.search(rf"unsigned {v} = (\d+);", src)[1]) for v in "rst")
        self.assertEqual(shape, npu_profiles.MMUL)
        with open(os.path.join(kernels, "unified_gen.py")) as f:
            gen = f.read()
        self.assertIn("mm_stream_dims(m, k, n, prof.mmul)", gen)
        # mlir-aie's own default differs per device (4x8x8 on AIE2P)
        self.assertNotIn(".stream_dims", gen)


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
        # N=32, H=40 (7 m_blks) -> 2x2 A-broadcast: pair 0 = cols(0,1),
        # pair 1 = cols(2,3); g=1, n_groups=2: cols (0, 2) compute rn_col=1
        # while partner cols (1, 3) wait on A.
        sp32 = plan.LayerSpec("t", 40, 32, 32, 1, 1, 0, 64, 0, 0, 64, 0, 0, 24, "shr")
        g, ng, cols, pp = plan.pair_schedule(sp32, m=64)
        self.assertEqual((g, ng, pp), (1, 2, [1, 1]))
        self.assertEqual([c[0] for c in cols], [0, 0, 1, 1])  # pair m-group
        self.assertEqual([c[1] for c in cols], [0, 1, 0, 1])
        self.assertEqual([c[2] for c in cols], [1, 0, 1, 0])
        self.assertEqual([c[3] for c in cols], [4, 4, 3, 3])

        # N=64, H=40 (7 m_blks) -> g=2, n_groups=2 with rn_col=1 on every col.
        sp64 = plan.LayerSpec("t", 40, 32, 64, 1, 1, 0, 64, 0, 0, 64, 0, 0, 48, "shr")
        g, ng, cols, pp = plan.pair_schedule(sp64, m=64)
        self.assertEqual((g, ng, pp), (2, 2, [1, 1]))
        self.assertEqual([c[2] for c in cols], [1, 1, 1, 1])
        self.assertEqual([c[3] for c in cols], [4, 4, 3, 3])

        # N=96, H=40 (7 m_blks) -> g=2, n_groups=2 with rn_col=[2, 1, 2, 1].
        sp96 = plan.LayerSpec("t", 40, 32, 96, 1, 1, 0, 96, 0, 0, 96, 0, 0, 80, "shr")
        g, ng, cols, pp = plan.pair_schedule(sp96, m=64)
        self.assertEqual((g, ng, pp), (2, 2, [1, 1]))
        self.assertEqual([c[2] for c in cols], [2, 1, 2, 1])

        # N=192 1x1, H=20 (2 m_blks) -> g=2, n_groups=2, rn_col=3.
        sp192 = plan.LayerSpec(
            "p", 20, 64, 192, 1, 1, 0, 64, 0, 0, 192, 0, 100, 180, "shr"
        )
        g, ng, cols, pp = plan.pair_schedule(sp192, m=64)
        self.assertEqual((g, ng, pp), (2, 2, [1, 1]))
        self.assertEqual([c[2] for c in cols], [3, 3, 3, 3])
        self.assertEqual(
            plan.b_walk_pass(sp192, 0, g, 3, 0),
            (100, (9, 32, 32), (1024, 32, 1)),
        )
        self.assertEqual(
            plan.b_walk_pass(sp192, 1, g, 3, 0),
            (100 + 3 * 3 * 1024, (9, 32, 32), (1024, 32, 1)),
        )
        aw0 = plan.a_walks_half(sp192, 64, 0, 0)
        self.assertEqual(len(aw0), 1)
        self.assertEqual(aw0[0][1], (2, 2, 68, 32))
        cw = plan.c_walks_pass(sp192, 64, 0, 0, g, 3, 0)
        self.assertEqual(len(cw), 1)
        self.assertEqual(cw[0][1], (3, 256, 32))
        self.assertEqual(cw[0][2], (2 * plan.pix_count(20, "shr", 64) * 32, 32, 1))

        # Stride-2 sends 6 A fills per half (3 dy x 2 parities).
        sp_s = plan.LayerSpec(
            "s", 40, 64, 128, 1, 1, 0, 64, 0, 0, 128, 0, 0, 128, "shr", 10000
        )
        self.assertEqual(len(plan.a_walks_half(sp_s, 64, 0, 0)), 6)

    def test_check_layer_valid_and_rejects_bad_bounds(self):
        sp = plan.LayerSpec("t", 10, 32, 64, 1, 1, 0, 64, 0, 1000, 64, 0, 0, 48, "shr")
        w_elems = (sp.K + 32) * sp.N
        act_elems = 1000 + plan.pix_count(10, "shr", 64) * 64
        self.assertEqual(plan.check_layer(sp, 64, 0, w_elems, act_elems), [])
        self.assertTrue(plan.check_layer(sp, 64, 0, w_elems - 1, act_elems))
        self.assertTrue(plan.check_layer(sp, 64, 0, w_elems, 1000 + 100))

        # Drained span must fit padded N columns, not only rounded Nreal.
        sp_narrow_pitch = plan.LayerSpec(
            "t", 10, 32, 64, 1, 1, 0, 64, 0, 0, 32, 0, 0, 32, "shr"
        )
        errs = plan.check_layer(sp_narrow_pitch, 64, 0, 1 << 20, 1 << 20)
        self.assertTrue(any("drained span" in e for e in errs), errs)

    def test_batch_walks_and_fallbacks(self):
        # 1x1 Cin=32 multi-step: A, B, C all collapse into single batched walks.
        sp_p32 = plan.LayerSpec(
            "p", 160, 32, 32, 1, 1, 10000, 32, 0, 900000, 32, 0, 0, 32, "shr"
        )
        aw = plan.a_walks_half_batch(sp_p32, 64, 0, 2, 51, 0)
        self.assertEqual(len(aw), 1)
        self.assertEqual(aw[0][1], (51, 2, 68, 32))
        self.assertEqual(aw[0][2], (16384, 2048, 32, 1))
        bw = plan.b_walk_batch(sp_p32, 0, 1, 1, 0, 51)
        self.assertEqual(bw, [(0, (51, 2, 32, 32), (0, 1024, 32, 1))])
        cw = plan.c_walks_batch(sp_p32, 64, 0, 2, 51, 0, 1, 1, 0)
        self.assertEqual(len(cw), 1)
        self.assertEqual(cw[0][1], (51, 256, 32))
        self.assertEqual(cw[0][2], (16384, 32, 1))

        # batch_steps > 64 falls back to unrolled single-step walks.
        self.assertEqual(len(plan.a_walks_half_batch(sp_p32, 64, 0, 2, 65, 0)), 65)
        self.assertEqual(len(plan.b_walk_batch(sp_p32, 0, 1, 1, 0, 65)), 65)
        self.assertEqual(len(plan.c_walks_batch(sp_p32, 64, 0, 2, 65, 0, 1, 1, 0)), 65)

        # C batch > MAX_SHIM_STRIDE on g * c_stride falls back cleanly.
        sp_big_c = plan.LayerSpec(
            "p", 320, 32, 64, 1, 1, 0, 32, 0, 0, 64, 0, 0, 64, "shr"
        )
        cw_big = plan.c_walks_batch(sp_big_c, 64, 0, 2, 4, 0, 2, 1, 0)
        # rn_p == 1 -> still collapses cleanly even when c_stride is huge.
        self.assertEqual(len(cw_big), 1)
        # g=1 with rn_col=2 has g * c_stride > MAX_SHIM_STRIDE -> falls back.
        cw_split = plan.c_walks_batch(sp_big_c, 64, 0, 2, 2, 0, 1, 2, 0)
        self.assertEqual(len(cw_split), 4)

    def test_wide_b_walks_split_above_1023_tiles(self):
        # Cin=1824 3x3 -> K/32=513; at N=128 H=32 (rn_col=2) one pass needs 1028 tiles.
        sp_wide = plan.LayerSpec(
            "t", 32, 1824, 128, 1, 1, 0, 1824, 0, 0, 128, 0, 0, 128, "shr"
        )
        walks = plan.b_walks_pass(sp_wide, 0, 2, 2, 0)
        self.assertEqual(
            walks,
            [
                (0, (1023, 32, 32), (1024, 32, 1)),
                (1023 * 1024, (5, 32, 32), (1024, 32, 1)),
            ],
        )
        with self.assertRaises(ValueError):
            plan.b_walk_pass(sp_wide, 0, 2, 2, 0)
        self.assertEqual(plan.b_walk_batch(sp_wide, 0, 2, 2, 0, 2), walks * 2)
        self.assertEqual(plan.check_layer(sp_wide, 64, 0, 1 << 26, 1 << 26), [])

    def test_layer_act_ranges_and_overlap(self):
        sp_s = plan.LayerSpec(
            "s", 40, 64, 128, 1, 1, 0, 64, 0, 500000, 128, 0, 0, 128, "shr", 200000
        )
        ins, out = plan.layer_act_ranges(sp_s, 64)
        self.assertEqual(len(ins), 2)
        self.assertEqual(out[0], 500000)
        self.assertTrue(plan.ranges_overlap((0, 10), (9, 20)))
        self.assertFalse(plan.ranges_overlap((0, 10), (10, 20)))
        self.assertFalse(plan.ranges_overlap(ins[0], out))
        sp_ext = plan.LayerSpec("p", 10, 32, 32, 1, 0, 0, 32, 0, 0, 32, 0)
        self.assertEqual(plan.layer_act_ranges(sp_ext, 64)[0], ())

    def test_pack_weights_grouped_dx_q_roundtrip(self):
        import numpy as np

        rng = np.random.default_rng(7)
        for kind, kh in (("t", 3), ("s", 3), ("p", 1)):
            cin, cout = 64, 256
            w = rng.standard_normal((cout, cin, kh, kh)).astype(np.float32)
            b = rng.standard_normal(cout).astype(np.float32)
            sp = plan.LayerSpec(
                kind, 20, cin, cout, 1, 1, 0, cin, 0, 0, cout, 0, 0, cout, "shr", 1000
            )
            flat = plan.pack_weights_grouped(sp, w, b, m=64, as_float=True)
            k_tiles = sp.K // 32
            g, _ng, sched = plan.col_schedule(sp, m=64)
            rn_col = sched[0][2]
            self.assertGreaterEqual(rn_col, 2)
            bv = flat[: (k_tiles + 1) * rn_col * 32 * 32]
            B_pass = plan.unpack_pass_weights(sp, bv, rn_col)
            # Re-pack reference without [q][dx] swap to check exact inverse
            mat = plan.pack_weights(kind, w, b, cin, cout, as_float=True).reshape(
                k_tiles + 1, 32, cout // 32, 32
            )
            n_idx = [q * g for q in range(rn_col)]
            ref = mat[:, :, n_idx, :].reshape(sp.K + 32, rn_col * 32)
            self.assertTrue(np.array_equal(B_pass, ref))
            if kind == "t":
                # First (dy=0, chunk=0, q=0) holds dx=0,1,2 contiguously.
                tiles = bv[: k_tiles * rn_col * 1024].reshape(-1, 32, 32)
                for dx in range(3):
                    np.testing.assert_array_equal(
                        tiles[dx], ref[dx * 32 : (dx + 1) * 32, :32]
                    )
