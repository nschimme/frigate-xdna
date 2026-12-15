"""Tests for the static XDNA1 stream simulator (tools/xdna1/check_stream.py)."""

import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

_TOOLS = os.path.join(os.path.dirname(__file__), "..", "..", "tools", "xdna1")
sys.path.insert(0, _TOOLS)
import check_stream  # noqa: E402

from frigate_xdna.backends.xdna1 import plan  # noqa: E402


def _make_plan(specs, segments=None):
    """Build a tiny plan with non-overlapping W offsets and packed header offsets."""
    w_off = 0
    placed = []
    for sp in specs:
        placed.append(
            plan.LayerSpec(
                sp.kind,
                sp.H,
                sp.Cin,
                sp.N,
                sp.mode,
                sp.in_buf,
                sp.in_base,
                sp.in_P,
                sp.in_c0,
                sp.out_base,
                sp.out_P,
                sp.out_c0,
                w_off,
                sp.Nreal,
                sp.lay,
                sp.ib2,
            )
        )
        w_off += (sp.K + 32) * sp.N
    segs = segments if segments is not None else [(0, len(placed))]
    return SimpleNamespace(
        m=64,
        layers=[SimpleNamespace(spec=s) for s in placed],
        segments=segs,
        w_weights_elems=w_off,
    )


def _spec(kind="p", H=8, Cin=32, N=64, in_buf=0):
    return plan.LayerSpec(
        kind, H, Cin, N, 1, in_buf, 0, Cin, 0, 0, N, 0, 0, N, "shr", 1000
    )


def _aie_mlir(device="npu1", n_cols=4, is_2x2=True):
    """Minimal valid `aie.mlir` with the compiled FIFO depths and object sizes."""
    lines = [f"module {{\n  aie.device({device}) {{"]
    a_l2 = 4352 if is_2x2 else 8704
    if is_2x2:
        assert n_cols == 4
        for p in range(2):
            for half in range(2):
                idx = 2 * p + half
                r0, r1 = 2 * half, 2 * half + 1
                lines.append(
                    f"    aie.objectfifo @A_L3L2_{idx}(%s{idx}, {{%m{idx}}}, 2 : i32)"
                    f" : !aie.objectfifo<memref<{a_l2}xbf16>>"
                )
                lines.append(
                    f"    aie.objectfifo @A_L2L1_p{p}_r{r0}(%m{idx},"
                    f" {{%c_{2 * p}_{r0}, %c_{2 * p + 1}_{r0}}}, 2 : i32)"
                    f" : !aie.objectfifo<memref<68x32xbf16>>"
                )
                lines.append(
                    f"    aie.objectfifo @A_L2L1_p{p}_r{r1}(%m{idx},"
                    f" {{%c_{2 * p}_{r1}, %c_{2 * p + 1}_{r1}}}, 2 : i32)"
                    f" : !aie.objectfifo<memref<68x32xbf16>>"
                )
                lines.append(
                    f"    aie.objectfifo.link [@A_L3L2_{idx}] ->"
                    f" [@A_L2L1_p{p}_r{r0}, @A_L2L1_p{p}_r{r1}]([] [0, 2176])"
                )
    else:
        for col in range(n_cols):
            lines.append(
                f"    aie.objectfifo @A_L3L2_{col}(%s{col}, {{%m{col}}}, 2 : i32)"
                f" : !aie.objectfifo<memref<{a_l2}xbf16>>"
            )
            dsts = []
            for row in range(4):
                nm = f"A_L2L1_{col}_{row}"
                dsts.append(f"@{nm}")
                lines.append(
                    f"    aie.objectfifo @{nm}(%m{col}, {{%c_{col}_{row}}}, 2 : i32)"
                    f" : !aie.objectfifo<memref<68x32xbf16>>"
                )
            lines.append(
                f"    aie.objectfifo.link [@A_L3L2_{col}] -> [{', '.join(dsts)}]"
                f"([] [0, 2176, 4352, 6528])"
            )
    for col in range(n_cols):
        cores = ", ".join(f"%c_{col}_{r}" for r in range(4))
        lines.append(
            f"    aie.objectfifo @B_L3L2_{col}(%sb{col}, {{%mb{col}}}, 4 : i32)"
            f" : !aie.objectfifo<memref<1024xbf16>>"
        )
        lines.append(
            f"    aie.objectfifo @B_L2L1_{col}(%mb{col}, {{{cores}}}, 4 : i32)"
            f" : !aie.objectfifo<memref<32x32xbf16>>"
        )
        lines.append(
            f"    aie.objectfifo.link [@B_L3L2_{col}] -> [@B_L2L1_{col}]([] [0])"
        )
        lines.append(
            f"    aie.objectfifo @C_L2L3_{col}(%mc{col}, {{%sc{col}}}, 2 : i32)"
            f" : !aie.objectfifo<memref<8192xbf16>>"
        )
        srcs = []
        for row in range(4):
            nm = f"C_L1L2_{col}_{row}"
            srcs.append(f"@{nm}")
            lines.append(
                f"    aie.objectfifo @{nm}(%c_{col}_{row}, {{%mc{col}}}, 1 : i32)"
                f" : !aie.objectfifo<memref<64x32xbf16>>"
            )
        lines.append(
            f"    aie.objectfifo.link [{', '.join(srcs)}] -> [@C_L2L3_{col}]"
            f"([0, 2048, 4096, 6144] [])"
        )
    for col in range(n_cols):
        for row in range(4):
            a_nm = f"A_L2L1_p{col // 2}_r{row}" if is_2x2 else f"A_L2L1_{col}_{row}"
            lines.append(
                f"    %core_{col}_{row} = aie.core(%c_{col}_{row}) {{\n"
                f"      aie.objectfifo.acquire @{a_nm}(Consume, 1)\n"
                f"      aie.objectfifo.acquire @B_L2L1_{col}(Consume, 1)\n"
                f"      aie.objectfifo.acquire @C_L1L2_{col}_{row}(Produce, 1)\n"
                f"    }}"
            )
    lines.append("  }\n}")
    return "\n".join(lines)


class _SeqBuilder:
    """Emit `aiex.dma_*` tasks and track task IDs."""

    def __init__(self):
        self.next_id = 0
        self.lines = ["    aie.runtime_sequence(%arg0, %arg1, %arg2) {"]

    def cfg_start(
        self,
        fifo,
        arg,
        off,
        length,
        sizes=None,
        strides=None,
        repeat=0,
        token=False,
    ):
        tid = f"%{self.next_id}"
        self.next_id += 1
        bd_dims = ""
        if sizes is not None:
            s_str = ", ".join(str(v) for v in sizes)
            st_str = ", ".join(str(v) for v in strides)
            bd_dims = f" sizes = [{s_str}] strides = [{st_str}]"
        attrs = []
        if token:
            attrs.append("issue_token = true")
        if repeat:
            attrs.append(f"repeat_count = {repeat} : i32")
        attr_s = f" {{{', '.join(attrs)}}}" if attrs else ""
        self.lines.append(
            f"      {tid} = aiex.dma_configure_task_for @{fifo}__shim_alloc {{\n"
            f"        aie.dma_bd(%arg{arg} : memref<1xbf16> offset = {off}"
            f" len = {length}{bd_dims})\n"
            f"        aie.end\n"
            f"      }}{attr_s}\n"
            f"      aiex.dma_start_task({tid})"
        )
        return tid

    def await_task(self, tid):
        self.lines.append(f"      aiex.dma_await_task({tid})")

    def free_task(self, tid):
        self.lines.append(f"      aiex.dma_free_task({tid})")

    def finish(self):
        return "\n".join(self.lines + ["    }"])


def _emit_header(sb, hdr_offs, seg, b_idx, n_cols):
    tids = [
        sb.cfg_start(
            f"B_L3L2_{col}", 1, hdr_offs[(seg, b_idx, col)], 1024, token=True
        )
        for col in range(n_cols)
    ]
    for tid in tids:
        sb.await_task(tid)


def _emit_layer_step(sb, sp, step, ap, n_cols=4, is_2x2=True, repeat_b=False):
    """Emit C drains, B fill, and A fills for one `(step, a_pass)`, returning C tids."""
    g, ng, sched, pp = plan.pair_schedule(sp, 64, 32, n_cols)
    a_obj = 4352 if is_2x2 else 8704
    strips = (sp.Cin // 32) * {"p": 1, "t": 3, "s": 6}[sp.kind]
    c_tids = []
    for col in range(n_cols):
        _gr, lc, rn_col, my_mbs = sched[col]
        if ap * 4 >= rn_col or step >= my_mbs:
            continue
        rn_p = min(4, rn_col - ap * 4)
        c_tids.append(
            sb.cfg_start(f"C_L2L3_{col}", 2, 0, rn_p * 8192, token=True)
        )
        off, sizes, strides = plan.b_walk_pass(sp, lc, g, rn_col, ap, 32, 32)
        if repeat_b:
            sb.cfg_start(
                f"B_L3L2_{col}",
                1,
                off,
                math.prod(sizes),
                sizes=sizes,
                strides=strides,
                repeat=1,
            )
        else:
            sb.cfg_start(
                f"B_L3L2_{col}",
                1,
                off,
                math.prod(sizes),
                sizes=sizes,
                strides=strides,
            )
    a_arg = 0 if sp.in_buf == 0 else 2
    if is_2x2:
        for p in range(2):
            p_gr, _, _, p_mbs = sched[2 * p]
            if step < p_mbs and ap < pp[p]:
                mb = p_gr + step * ng
                send_h1 = not plan.half_is_spill(sp, 64, mb, 1)
                for _ in range(strips):
                    sb.cfg_start(f"A_L3L2_{2 * p}", a_arg, 0, a_obj)
                    if send_h1:
                        sb.cfg_start(f"A_L3L2_{2 * p + 1}", a_arg, 0, a_obj)
    else:
        for col in range(n_cols):
            if step < sched[col][3] and ap < pp[col]:
                for _ in range(strips):
                    sb.cfg_start(f"A_L3L2_{col}", a_arg, 0, a_obj)
    return c_tids


def _emit_segment(P, seg, n_cols=4, is_2x2=True):
    specs = [layer.spec for layer in P.layers]
    _, hdr_offs = plan.pack_seg_headers(
        specs, P.segments, P.m, k=32, n=32, n_cols=n_cols,
        base_w_elems=P.w_weights_elems,
    )
    sb = _SeqBuilder()
    for b_idx, b0 in enumerate(range(seg[0], seg[1], plan.HDR_SLOTS)):
        b1 = min(seg[1], b0 + plan.HDR_SLOTS)
        _emit_header(sb, hdr_offs, seg, b_idx, n_cols)
        for li in range(b0, b1):
            sp = specs[li]
            _g, _ng, sched, pp = plan.pair_schedule(sp, 64, 32, n_cols)
            n_steps = max((c[3] for c in sched), default=0)
            max_passes = max(pp, default=0)
            for step in range(n_steps):
                for ap in range(max_passes):
                    for tid in _emit_layer_step(sb, sp, step, ap, n_cols, is_2x2):
                        sb.await_task(tid)
    return sb.finish()


def _write_prj(testcase, aie_text, seq_text):
    d = tempfile.mkdtemp()
    testcase.addCleanup(shutil.rmtree, d, ignore_errors=True)
    prj = os.path.join(d, "design.prj")
    os.makedirs(prj)
    with open(os.path.join(prj, "aie.mlir"), "w") as f:
        f.write(aie_text)
    with open(os.path.join(prj, "input_with_addresses.mlir"), "w") as f:
        f.write(seq_text)
    return prj


class TestCheckStream(unittest.TestCase):
    def _check(self, P, seg, seq_text, device="npu1", n_cols=4, is_2x2=True):
        aie = _aie_mlir(device=device, n_cols=n_cols, is_2x2=is_2x2)
        prj = _write_prj(self, aie, seq_text)
        return check_stream.check(prj, P, seg)

    def test_valid_tiny_plan_4col_2x2_passes(self):
        # Covers p, t, s kinds, N=32 where partner cols have rn_col=0 yet take A,
        # and repeated B tasks with sizes/strides + repeat_count.
        specs = [
            _spec("p", H=8, Cin=32, N=32, in_buf=0),
            _spec("t", H=8, Cin=32, N=64, in_buf=1),
            _spec("s", H=16, Cin=32, N=64, in_buf=1),
        ]
        P = _make_plan(specs)
        self.assertEqual(self._check(P, (0, 3), _emit_segment(P, (0, 3))), [])

        # Repeat-count B fill across 2 M-blocks on pair 0 (H=32 -> my_m_blks >= 2).
        P_rep = _make_plan([_spec("p", H=32, Cin=32, N=64)])
        specs_r = [layer.spec for layer in P_rep.layers]
        _, hdr_offs = plan.pack_seg_headers(
            specs_r, P_rep.segments, P_rep.m, k=32, n=32, n_cols=4,
            base_w_elems=P_rep.w_weights_elems,
        )
        sb = _SeqBuilder()
        _emit_header(sb, hdr_offs, (0, 1), 0, 4)
        sp = specs_r[0]
        g, _ng, sched, _pp = plan.pair_schedule(sp, 64, 32, 4)
        self.assertGreaterEqual(sched[0][3], 2)
        c_tids = []
        for col in range(4):
            _gr, lc, rn_col, my_mbs = sched[col]
            off, sizes, strides = plan.b_walk_pass(sp, lc, g, rn_col, 0, 32, 32)
            for _ in range(my_mbs):
                c_tids.append(sb.cfg_start(f"C_L2L3_{col}", 2, 0, 8192, token=True))
            if my_mbs > 1:
                sb.cfg_start(
                    f"B_L3L2_{col}",
                    1,
                    off,
                    math.prod(sizes),
                    sizes=sizes,
                    strides=strides,
                    repeat=my_mbs - 1,
                )
            else:
                sb.cfg_start(
                    f"B_L3L2_{col}",
                    1,
                    off,
                    math.prod(sizes),
                    sizes=sizes,
                    strides=strides,
                )
        for p in range(2):
            p_gr, _, _, p_mbs = sched[2 * p]
            for step in range(p_mbs):
                sb.cfg_start(f"A_L3L2_{2 * p}", 0, 0, 4352)
                if not plan.half_is_spill(sp, 64, p_gr + step * 2, 1):
                    sb.cfg_start(f"A_L3L2_{2 * p + 1}", 0, 0, 4352)
        for tid in c_tids:
            sb.await_task(tid)
        self.assertEqual(self._check(P_rep, (0, 1), sb.finish()), [])

    def test_valid_1col_non_2x2_passes(self):
        P = _make_plan([_spec("p", H=8, Cin=32, N=32), _spec("t", H=8, Cin=32, N=32)])
        seq = _emit_segment(P, (0, 2), n_cols=1, is_2x2=False)
        self.assertEqual(self._check(P, (0, 2), seq, n_cols=1, is_2x2=False), [])

    def test_dx3_multi_q_with_full_b_fifos_does_not_false_deadlock(self):
        # core.ops increments per q iteration so full B FIFOs keep moving.
        P = _make_plan([_spec("t", H=8, Cin=32, N=128)])  # rn_col=2, n_dx=3
        self.assertEqual(self._check(P, (0, 1), _emit_segment(P, (0, 1))), [])

    def test_header_position_and_identity(self):
        # Finding 2: 2-batch segment (HDR_SLOTS + 1 = 40 layers)
        specs = [_spec("p", H=8, Cin=32, N=64) for _ in range(plan.HDR_SLOTS + 1)]
        P = _make_plan(specs)
        seg = (0, len(specs))
        self.assertEqual(self._check(P, seg, _emit_segment(P, seg)), [])

        _, hdr_offs = plan.pack_seg_headers(
            [layer.spec for layer in P.layers], P.segments, P.m,
            k=32, n=32, n_cols=4, base_w_elems=P.w_weights_elems,
        )
        # Moving batch 2 header before batch 1 ends fails when layer 0 runs.
        sb = _SeqBuilder()
        _emit_header(sb, hdr_offs, seg, 0, 4)
        _emit_header(sb, hdr_offs, seg, 1, 4)
        for tid in _emit_layer_step(sb, P.layers[0].spec, 0, 0):
            sb.await_task(tid)
        errs = self._check(P, seg, sb.finish())
        self.assertTrue(
            any("expects layer 0" in e and "header tile" in e for e in errs), errs
        )

        # Sending weights when a header is expected is flagged.
        sb = _SeqBuilder()
        w_off = P.layers[0].spec.w_off
        for col in range(4):
            sb.cfg_start(f"B_L3L2_{col}", 1, w_off, 1024, token=True)
        errs = self._check(P, seg, sb.finish())
        self.assertTrue(any("expects the header tile" in e for e in errs), errs)

        # Swapping col 0 and col 1 header tiles is flagged.
        sb = _SeqBuilder()
        t0 = sb.cfg_start("B_L3L2_0", 1, hdr_offs[(seg, 0, 1)], 1024, token=True)
        t1 = sb.cfg_start("B_L3L2_1", 1, hdr_offs[(seg, 0, 0)], 1024, token=True)
        sb.await_task(t0)
        sb.await_task(t1)
        errs = self._check(P, seg, sb.finish())
        self.assertTrue(any("expects the header tile" in e for e in errs), errs)

    def test_full_output_queue_checks_input_amounts(self):
        # Finding 3: 5 layers -> pushing 5th C drain overflows queue_depth=4.
        specs = [_spec("p", H=8, Cin=32, N=64) for _ in range(5)]
        P = _make_plan(specs)
        _, hdr_offs = plan.pack_seg_headers(
            [layer.spec for layer in P.layers], P.segments, P.m,
            k=32, n=32, n_cols=4, base_w_elems=P.w_weights_elems,
        )

        # Oldest drain has no A -> 5th C push blocks.
        sb = _SeqBuilder()
        _emit_header(sb, hdr_offs, (0, 5), 0, 4)
        for i in range(4):
            sb.cfg_start("C_L2L3_0", 2, 0, 8192, token=True)
            off, sz, st = plan.b_walk_pass(P.layers[i].spec, 0, 2, 1, 0, 32, 32)
            sb.cfg_start("B_L3L2_0", 1, off, math.prod(sz), sizes=sz, strides=st)
        sb.cfg_start("C_L2L3_0", 2, 0, 8192, token=True)
        errs = self._check(P, (0, 5), sb.finish())
        self.assertTrue(any("start of" in e and "C_L2L3_0" in e for e in errs), errs)

        # Oldest drain is short by 1 B tile (Cin=64 -> 2 weight + 1 bias = 3072,
        # send only 2048 so 1 tile short) -> 5th C push blocks.
        specs_b = [_spec("p", H=8, Cin=64, N=64) for _ in range(5)]
        P_b = _make_plan(specs_b)
        _, hdr_b = plan.pack_seg_headers(
            [layer.spec for layer in P_b.layers], P_b.segments, P_b.m,
            k=32, n=32, n_cols=4, base_w_elems=P_b.w_weights_elems,
        )
        sb = _SeqBuilder()
        _emit_header(sb, hdr_b, (0, 5), 0, 4)
        sb.cfg_start("C_L2L3_0", 2, 0, 8192, token=True)
        sb.cfg_start("B_L3L2_0", 1, P_b.layers[0].spec.w_off, 2048)
        for _ in range(2):
            sb.cfg_start("A_L3L2_0", 0, 0, 4352)
        for _ in range(3):
            sb.cfg_start("C_L2L3_0", 2, 0, 8192, token=True)
        sb.cfg_start("C_L2L3_0", 2, 0, 8192, token=True)
        errs = self._check(P_b, (0, 5), sb.finish())
        self.assertTrue(any("start of" in e and "C_L2L3_0" in e for e in errs), errs)

        # Oldest drain is short by 1 A strip (Cin=64 needs 2 strips, send 1)
        # -> 5th C push blocks.
        sb = _SeqBuilder()
        _emit_header(sb, hdr_b, (0, 5), 0, 4)
        sb.cfg_start("C_L2L3_0", 2, 0, 8192, token=True)
        off, sz, st = plan.b_walk_pass(P_b.layers[0].spec, 0, 2, 1, 0, 32, 32)
        sb.cfg_start("B_L3L2_0", 1, off, math.prod(sz), sizes=sz, strides=st)
        sb.cfg_start("A_L3L2_0", 0, 0, 4352)
        for _ in range(3):
            sb.cfg_start("C_L2L3_0", 2, 0, 8192, token=True)
        sb.cfg_start("C_L2L3_0", 2, 0, 8192, token=True)
        errs = self._check(P_b, (0, 5), sb.finish())
        self.assertTrue(any("start of" in e and "C_L2L3_0" in e for e in errs), errs)

    def test_awaiting_a_batch_requires_b(self):
        # Finding 4: 't' with H=12 (hwp=156: 1 M-block, both halves active) and Cin=64
        # needs 6 A strips > A FIFO depth (4), so awaiting the 5th needs B first.
        P = _make_plan([_spec("t", H=12, Cin=64, N=64)])
        _, hdr_offs = plan.pack_seg_headers(
            [layer.spec for layer in P.layers], P.segments, P.m,
            k=32, n=32, n_cols=4, base_w_elems=P.w_weights_elems,
        )
        sb = _SeqBuilder()
        _emit_header(sb, hdr_offs, (0, 1), 0, 4)
        sb.cfg_start("C_L2L3_0", 2, 0, 8192, token=True)
        for _ in range(5):
            a0 = sb.cfg_start("A_L3L2_0", 0, 0, 4352, token=True)
            sb.cfg_start("A_L3L2_1", 0, 0, 4352)
        sb.await_task(a0)
        errs = self._check(P, (0, 1), sb.finish())
        self.assertTrue(any("await of" in e and "waits for B" in e for e in errs), errs)

        # Short B (send only 10 of 19 tiles) also blocks when awaiting the 6th A strip.
        sb = _SeqBuilder()
        _emit_header(sb, hdr_offs, (0, 1), 0, 4)
        sb.cfg_start("C_L2L3_0", 2, 0, 8192, token=True)
        sb.cfg_start("B_L3L2_0", 1, P.layers[0].spec.w_off, 10 * 1024)
        for _ in range(6):
            a0 = sb.cfg_start("A_L3L2_0", 0, 0, 4352, token=True)
            sb.cfg_start("A_L3L2_1", 0, 0, 4352)
        sb.await_task(a0)
        errs = self._check(P, (0, 1), sb.finish())
        self.assertTrue(any("await of" in e and "waits for B" in e for e in errs), errs)

        # With full B queued, awaiting A succeeds.
        sb = _SeqBuilder()
        _emit_header(sb, hdr_offs, (0, 1), 0, 4)
        c_tids = []
        sp0 = P.layers[0].spec
        sched0 = plan.pair_schedule(sp0, 64, 32, 4)[2]
        for col in range(4):
            _gr, lc, rn_col, my_mbs = sched0[col]
            if my_mbs:
                c_tids.append(sb.cfg_start(f"C_L2L3_{col}", 2, 0, 8192, token=True))
                off, sz, st = plan.b_walk_pass(sp0, lc, 2, rn_col, 0, 32, 32)
                sb.cfg_start(
                    f"B_L3L2_{col}", 1, off, math.prod(sz), sizes=sz, strides=st
                )
        for i in range(6):
            a0 = sb.cfg_start("A_L3L2_0", 0, 0, 4352, token=(i == 4))
            a1 = sb.cfg_start("A_L3L2_1", 0, 0, 4352, token=(i == 4))
            if i == 4:
                sb.await_task(a0)
                sb.await_task(a1)
        for tid in c_tids:
            sb.await_task(tid)
        self.assertEqual(self._check(P, (0, 1), sb.finish()), [])

    def test_prior_review_findings(self):
        P = _make_plan([_spec("p", H=8, Cin=32, N=64)])
        _, hdr_offs = plan.pack_seg_headers(
            [layer.spec for layer in P.layers], P.segments, P.m,
            k=32, n=32, n_cols=4, base_w_elems=P.w_weights_elems,
        )
        sp = P.layers[0].spec

        # 1. C drain awaited without A (or missing half of 2x2 pair on H=16).
        P_active = _make_plan([_spec("p", H=16, Cin=32, N=64)])
        _, hdr_act = plan.pack_seg_headers(
            [layer.spec for layer in P_active.layers], P_active.segments, P_active.m,
            k=32, n=32, n_cols=4, base_w_elems=P_active.w_weights_elems,
        )
        sp_act = P_active.layers[0].spec
        sb = _SeqBuilder()
        _emit_header(sb, hdr_act, (0, 1), 0, 4)
        c0 = sb.cfg_start("C_L2L3_0", 2, 0, 8192, token=True)
        off, sz, st = plan.b_walk_pass(sp_act, 0, 2, 1, 0, 32, 32)
        sb.cfg_start("B_L3L2_0", 1, off, math.prod(sz), sizes=sz, strides=st)
        sb.cfg_start("A_L3L2_0", 0, 0, 4352)  # missing A_L3L2_1
        sb.await_task(c0)
        errs = self._check(P_active, (0, 1), sb.finish())
        self.assertTrue(any("await of" in e and "C_L2L3_0" in e for e in errs), errs)

        # 2. C task awaited twice.
        sb = _SeqBuilder()
        _emit_header(sb, hdr_offs, (0, 1), 0, 4)
        c_tids = _emit_layer_step(sb, sp, 0, 0)
        sb.await_task(c_tids[0])
        sb.await_task(c_tids[0])
        errs = self._check(P, (0, 1), sb.finish())
        self.assertTrue(any("awaited twice" in e for e in errs), errs)

        # 3. Dropped await on token task.
        sb = _SeqBuilder()
        _emit_header(sb, hdr_offs, (0, 1), 0, 4)
        c_tids = _emit_layer_step(sb, sp, 0, 0)
        for tid in c_tids[:-1]:
            sb.await_task(tid)
        errs = self._check(P, (0, 1), sb.finish())
        self.assertTrue(any("unawaited tasks" in e for e in errs), errs)

        # 4. Await on task without issue_token = true.
        sb = _SeqBuilder()
        _emit_header(sb, hdr_offs, (0, 1), 0, 4)
        b0 = sb.cfg_start("B_L3L2_0", 1, sp.w_off, 2048, token=False)
        sb.await_task(b0)
        errs = self._check(P, (0, 1), sb.finish())
        self.assertTrue(any("issues no token" in e for e in errs), errs)

        # 5. Non-multiple task length.
        sb = _SeqBuilder()
        _emit_header(sb, hdr_offs, (0, 1), 0, 4)
        sb.cfg_start("A_L3L2_0", 0, 0, 4353)
        errs = self._check(P, (0, 1), sb.finish())
        self.assertTrue(any("not a whole number" in e for e in errs), errs)

        # 6. Swapped B weight fills (same byte total, wrong W offset).
        P2 = _make_plan([_spec("p", H=8, Cin=32, N=64), _spec("p", H=8, Cin=32, N=64)])
        _, hdr2 = plan.pack_seg_headers(
            [layer.spec for layer in P2.layers], P2.segments, P2.m,
            k=32, n=32, n_cols=4, base_w_elems=P2.w_weights_elems,
        )
        sb = _SeqBuilder()
        _emit_header(sb, hdr2, (0, 2), 0, 4)
        c0 = sb.cfg_start("C_L2L3_0", 2, 0, 8192, token=True)
        off1, sz1, st1 = plan.b_walk_pass(P2.layers[1].spec, 0, 2, 1, 0, 32, 32)
        sb.cfg_start("B_L3L2_0", 1, off1, math.prod(sz1), sizes=sz1, strides=st1)
        sb.cfg_start("A_L3L2_0", 0, 0, 4352)
        sb.await_task(c0)
        errs = self._check(P2, (0, 2), sb.finish())
        self.assertTrue(any("expects layer 0" in e for e in errs), errs)

        # 7. Wrong memref argument (%arg0 on B, %arg1 on C).
        sb = _SeqBuilder()
        sb.cfg_start("B_L3L2_0", 0, hdr_offs[((0, 1), 0, 0)], 1024, token=True)
        sb.cfg_start("C_L2L3_0", 1, 0, 8192, token=True)
        errs = self._check(P, (0, 1), sb.finish())
        self.assertTrue(any("B_L3L2_0 reads %arg0" in e for e in errs), errs)
        self.assertTrue(any("C_L2L3_0 reads %arg1" in e for e in errs), errs)

        # 8. Legacy RTP stream refused.
        rtp_seq = (
            "    aie.runtime_sequence(%arg0) {\n"
            "      aiex.npu.rtp_write(@rtp_0_0, 0, 1)\n"
            "      aiex.set_lock(%l, 1)\n"
            "    }"
        )
        errs = self._check(P, (0, 1), rtp_seq)
        self.assertTrue(any("legacy RTP stream" in e for e in errs), errs)

        # 9. Commented-out A start is ignored, so await hangs / end state fails.
        seq_ok = _emit_segment(P, (0, 1))
        lines_c = seq_ok.splitlines()
        a_start_idx = next(
            i for i, ln in enumerate(lines_c)
            if "A_L3L2_0" in lines_c[i - 4] and "aiex.dma_start_task(" in ln
        )
        lines_c[a_start_idx] = lines_c[a_start_idx].replace(
            "aiex.dma_start_task(", "// aiex.dma_start_task("
        )
        errs = self._check(P, (0, 1), "\n".join(lines_c))
        self.assertTrue(errs, "commented-out A dma_start_task must be flagged")

    def test_split_b_fill_across_multiple_tasks_passes(self):
        # Contiguous B tiles split across two B_L3L2 tasks (2048 + 1024 for Cin=64).
        P = _make_plan([_spec("p", H=8, Cin=64, N=64)])
        _, hdr_offs = plan.pack_seg_headers(
            [layer.spec for layer in P.layers], P.segments, P.m,
            k=32, n=32, n_cols=4, base_w_elems=P.w_weights_elems,
        )
        sp = P.layers[0].spec
        sb = _SeqBuilder()
        _emit_header(sb, hdr_offs, (0, 1), 0, 4)
        c_tids = []
        for col in range(4):
            _gr, lc, rn_col, my_mbs = plan.pair_schedule(sp, 64, 32, 4)[2][col]
            if not my_mbs:
                continue
            c_tids.append(sb.cfg_start(f"C_L2L3_{col}", 2, 0, 8192, token=True))
            off, _sz, _st = plan.b_walk_pass(sp, lc, 2, rn_col, 0, 32, 32)
            sb.cfg_start(f"B_L3L2_{col}", 1, off, 2048)
            sb.cfg_start(f"B_L3L2_{col}", 1, off + 2048, 1024)
        for _ in range(2):
            sb.cfg_start("A_L3L2_0", 0, 0, 4352)
        for tid in c_tids:
            sb.await_task(tid)
        self.assertEqual(self._check(P, (0, 1), sb.finish()), [])

    def test_device_profiles_npu_and_npu2(self):
        P = _make_plan([_spec("p", H=8, Cin=32, N=64)])
        seq = _emit_segment(P, (0, 1))
        self.assertEqual(self._check(P, (0, 1), seq, device="npu1"), [])
        self.assertEqual(self._check(P, (0, 1), seq, device="npu2_4col"), [])
        errs = self._check(P, (0, 1), seq, device="npu9")
        self.assertTrue(any("no device profile" in e for e in errs), errs)

    def test_main_requires_exact_plan_segment_dirs(self):
        # Finding 5: non-seg<a>_<b> dirs do not count as checked segments.
        work = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, work, ignore_errors=True)
        bogus = os.path.join(work, "seg_bogus", "design.prj")
        os.makedirs(bogus)
        open(os.path.join(bogus, "input_with_addresses.mlir"), "w").close()
        fake_plan = SimpleNamespace(segments=[(0, 1)], layers=[])
        with mock.patch.object(check_stream, "_load_plan", return_value=fake_plan):
            with self.assertRaisesRegex(SystemExit, "0, 1"):
                check_stream.main(work, "model.onnx")

        # When seg0_1 exists, stray seg_bogus or extra seg9_10 still fails main().
        real_prj = os.path.join(work, "seg0_1", "design.prj")
        os.makedirs(real_prj)
        open(os.path.join(real_prj, "input_with_addresses.mlir"), "w").close()
        with (
            mock.patch.object(check_stream, "_load_plan", return_value=fake_plan),
            mock.patch.object(check_stream, "check", return_value=[]),
        ):
            self.assertEqual(check_stream.main(work, "model.onnx"), 1)

        # Clean workdir with exact plan segments passes.
        clean = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, clean, ignore_errors=True)
        os.makedirs(os.path.join(clean, "seg0_1", "design.prj"))
        open(
            os.path.join(clean, "seg0_1", "design.prj", "input_with_addresses.mlir"),
            "w",
        ).close()
        with (
            mock.patch.object(check_stream, "_load_plan", return_value=fake_plan),
            mock.patch.object(check_stream, "check", return_value=[]),
        ):
            self.assertEqual(check_stream.main(clean, "model.onnx"), 0)

    def test_empty_workdir_and_cli_require_model(self):
        work = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, work, ignore_errors=True)
        fake_plan = SimpleNamespace(segments=[(0, 1)], layers=[])
        with mock.patch.object(check_stream, "_load_plan", return_value=fake_plan):
            with self.assertRaises(SystemExit):
                check_stream.main(work, "model.onnx")
        r = subprocess.run(
            [sys.executable, os.path.join(_TOOLS, "check_stream.py"), work],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("MODEL.onnx", r.stderr)

    def test_dma_free_task_lifecycle(self):
        # Valid frees on finished A/B/C tasks pass.
        P = _make_plan([_spec("p", H=8, Cin=32, N=64)])
        specs = [layer.spec for layer in P.layers]
        _, hdr_offs = plan.pack_seg_headers(
            specs, P.segments, P.m, k=32, n=32, n_cols=4,
            base_w_elems=P.w_weights_elems,
        )
        sb = _SeqBuilder()
        hdr_tids = [
            sb.cfg_start(
                f"B_L3L2_{col}", 1, hdr_offs[((0, 1), 0, col)], 1024, token=True
            )
            for col in range(4)
        ]
        for tid in hdr_tids:
            sb.await_task(tid)
            sb.free_task(tid)
        sp = specs[0]
        g, _ng, sched, _pp = plan.pair_schedule(sp, 64, 32, 4)
        c_tids = []
        b_tids = []
        a_tids = []
        for col in range(4):
            _gr, lc, rn_col, my_mbs = sched[col]
            if not my_mbs or rn_col == 0:
                continue
            c_tids.append(sb.cfg_start(f"C_L2L3_{col}", 2, 0, 8192, token=True))
            off, sz, st = plan.b_walk_pass(sp, lc, g, rn_col, 0, 32, 32)
            b_tids.append(
                sb.cfg_start(
                    f"B_L3L2_{col}", 1, off, math.prod(sz), sizes=sz, strides=st
                )
            )
        a_tids.append(sb.cfg_start("A_L3L2_0", 0, 0, 4352))
        for tid in c_tids:
            sb.await_task(tid)
            sb.free_task(tid)
        for tid in a_tids + b_tids:
            sb.free_task(tid)
        self.assertEqual(self._check(P, (0, 1), sb.finish()), [])

        # Double free is rejected.
        sb_dup = _SeqBuilder()
        h0 = sb_dup.cfg_start("B_L3L2_0", 1, hdr_offs[((0, 1), 0, 0)], 1024, token=True)
        for col in range(1, 4):
            sb_dup.await_task(
                sb_dup.cfg_start(
                    f"B_L3L2_{col}", 1, hdr_offs[((0, 1), 0, col)], 1024, token=True
                )
            )
        sb_dup.await_task(h0)
        sb_dup.free_task(h0)
        sb_dup.free_task(h0)
        errs = self._check(P, (0, 1), sb_dup.finish())
        self.assertTrue(any("freed twice" in e for e in errs), errs)

        # Freeing a token task before awaiting its token is rejected.
        sb_unawaited = _SeqBuilder()
        t0 = sb_unawaited.cfg_start(
            "B_L3L2_0", 1, hdr_offs[((0, 1), 0, 0)], 1024, token=True
        )
        sb_unawaited.free_task(t0)
        errs = self._check(P, (0, 1), sb_unawaited.finish())
        self.assertTrue(any("before awaiting its token" in e for e in errs), errs)

    def test_reuse_after_dma_free_before_completion_proof_fails(self):
        # Two-step layer (H=32, N=64 -> my_m_blks >= 2 per pair): even when
        # step 1's A fill drains from shim to memtile (task.done is True) while
        # awaiting step 0's C drain, freeing step 1's A task and reusing its
        # channel before awaiting step 1's C drain must fail.
        P = _make_plan([_spec("p", H=32, Cin=32, N=64)])
        specs = [layer.spec for layer in P.layers]
        _, hdr_offs = plan.pack_seg_headers(
            specs, P.segments, P.m, k=32, n=32, n_cols=4,
            base_w_elems=P.w_weights_elems,
        )
        sb = _SeqBuilder()
        _emit_header(sb, hdr_offs, (0, 1), 0, 4)
        c0 = _emit_layer_step(sb, specs[0], 0, 0)
        # Emit step 1 and record one A task on A_L3L2_0.
        sp = specs[0]
        g, _ng, sched, _pp = plan.pair_schedule(sp, 64, 32, 4)
        c1 = []
        for col in range(4):
            _gr, lc, rn_col, _ = sched[col]
            c1.append(sb.cfg_start(f"C_L2L3_{col}", 2, 0, 8192, token=True))
            off, sz, st = plan.b_walk_pass(sp, lc, g, rn_col, 0, 32, 32)
            sb.cfg_start(f"B_L3L2_{col}", 1, off, math.prod(sz), sizes=sz, strides=st)
        a1_0 = sb.cfg_start("A_L3L2_0", 0, 0, 4352)
        sb.cfg_start("A_L3L2_1", 0, 0, 4352)
        sb.cfg_start("A_L3L2_2", 0, 0, 4352)
        sb.cfg_start("A_L3L2_3", 0, 0, 4352)
        for tid in c0:
            sb.await_task(tid)
        # Step 1's A fill can already complete into memtile, yet step 1 is not
        # awaited; free + reuse on A_L3L2_0 before awaiting c1 must be rejected.
        sb.free_task(a1_0)
        sb.cfg_start("A_L3L2_0", 0, 0, 4352)
        for tid in c1:
            sb.await_task(tid)
        errs = self._check(P, (0, 1), sb.finish())
        self.assertTrue(any("before completion is proven" in e for e in errs), errs)

    def test_spill_half_a_skip(self):
        # On H=8 (hwp=72 < 128), sending A_L3L2_1 leaves objects unconsumed in half 1.
        P = _make_plan([_spec("p", H=8, Cin=32, N=64)])
        self.assertEqual(self._check(P, (0, 1), _emit_segment(P, (0, 1))), [])
        bad_seq = _emit_segment(P, (0, 1)).replace(
            "@A_L3L2_0__shim_alloc", "@A_L3L2_1__shim_alloc", 1
        )
        self.assertTrue(self._check(P, (0, 1), bad_seq))

    def test_dma_free_then_proof_then_reuse_passes(self):
        # Freeing non-token A/B tasks before awaiting C, awaiting C (which proves
        # completion), and only then reusing A/B descriptors is valid.
        P = _make_plan([_spec("p", H=32, Cin=32, N=64)])
        specs = [layer.spec for layer in P.layers]
        _, hdr_offs = plan.pack_seg_headers(
            specs, P.segments, P.m, k=32, n=32, n_cols=4,
            base_w_elems=P.w_weights_elems,
        )
        sb = _SeqBuilder()
        _emit_header(sb, hdr_offs, (0, 1), 0, 4)
        sp = specs[0]
        g, _ng, sched, _pp = plan.pair_schedule(sp, 64, 32, 4)
        c0, a0, b0 = [], [], []
        for col in range(4):
            _gr, lc, rn_col, _ = sched[col]
            c0.append(sb.cfg_start(f"C_L2L3_{col}", 2, 0, 8192, token=True))
            off, sz, st = plan.b_walk_pass(sp, lc, g, rn_col, 0, 32, 32)
            b0.append(
                sb.cfg_start(
                    f"B_L3L2_{col}", 1, off, math.prod(sz), sizes=sz, strides=st
                )
            )
        for shim in range(4):
            a0.append(sb.cfg_start(f"A_L3L2_{shim}", 0, 0, 4352))
        for tid in a0 + b0:
            sb.free_task(tid)
        for tid in c0:
            sb.await_task(tid)
        # Remaining steps reuse A_L3L2_* and B_L3L2_* after awaiting c0 proved step 0.
        for step in (1, 2):
            for tid in _emit_layer_step(sb, sp, step, 0):
                sb.await_task(tid)
        self.assertEqual(self._check(P, (0, 1), sb.finish()), [])

    def test_sequence_read_error_reported_as_segment_problem(self):
        work = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, work, ignore_errors=True)
        seg0_prj = os.path.join(work, "seg0_1", "design.prj")
        os.makedirs(os.path.join(seg0_prj, "input_with_addresses.mlir"))
        self.assertTrue(check_stream.check(seg0_prj, None, (0, 1)))

        P = _make_plan([_spec("p", H=8, Cin=32, N=64), _spec("p", H=8, Cin=32, N=64)],
                       segments=[(0, 1), (1, 2)])
        seg1_prj = os.path.join(work, "seg1_2", "design.prj")
        os.makedirs(seg1_prj)
        with open(os.path.join(seg1_prj, "aie.mlir"), "w") as f:
            f.write(_aie_mlir())
        with open(os.path.join(seg1_prj, "input_with_addresses.mlir"), "w") as f:
            f.write(_emit_segment(P, (1, 2)))
        with mock.patch.object(check_stream, "_load_plan", return_value=P):
            self.assertEqual(check_stream.main(work, "model.onnx"), 1)


if __name__ == "__main__":
    unittest.main()
