#
# Copyright (C) 2024-2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Modified for frigate-xdna (XDNA1 backend, tools/xdna1): derived from the mlir-aie
# programming example matrix_multiplication/whole_array. The changes (shapes,
# table-driven layers, fused epilogue, address walks, segmentation) are recorded in
# this repository's git history.
# Licence text: licenses/Apache-2.0-with-LLVM-exception.txt
#
"""Whole-array matrix multiply — IRON API design with ``@iron.jit`` compilation.

A 4xN_cols AIE array computes ``C = A @ B`` (optionally with ``B`` column-major
or ``C`` column-major).  Each compute tile owns one (m, n) output sub-tile and
streams (m, k) x (k, n) inputs through three layers of ObjectFifos.

``M``, ``K`` and ``N`` are ``DispatchTime`` scalars. Specialized
(``whole_array.specialize(M=.., K=.., N=..)``) they are constants and the
runtime sequence unrolls. Left free, the design compiles once and every call
rebuilds the instruction stream on the host from the same xclbin, in C++, with
no Python in the loop: the taps come out as arithmetic on ``M``, ``K`` and
``N``, and the row-block loop stays rolled. The tensors the design is called
with size its host buffers, so any shape whose ``A``, ``B`` and ``C`` fit them
(packed row-major at the front) runs on the same xclbin, and a shape that
breaks a constraint or does not fit is refused before it reaches the NPU.

Per-core trip counts (``K // k`` and the number of output tiles a core
produces) reach the workers as runtime parameters: each worker owns an RTP
buffer the sequence writes before releasing a barrier the worker waits on.
The worker steps the barrier back off once it has read them, so its next
dispatch waits for that dispatch's values instead of reusing these.
"""

import argparse
from pathlib import Path

import aie.iron as iron
import numpy as np
from aie.extras import types as T
from aie.extras.dialects import arith
from aie.helpers.npdtypes import np_ndarray_type_get_dtype, np_ndarray_type_get_shape
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import (
    Buffer,
    CompileTime,
    In,
    InOut,
    ObjectFifo,
    Program,
    Runtime,
    TaskGroup,
    Worker,
    str_to_dtype,
)
from aie.iron.controlflow import else_, if_, range_
from aie.iron.device import from_name
from aie.utils.hostruntime.argparse import add_compile_args
from aie.utils.hostruntime.cli import run_design_cli

from .... import npu_profiles
from .. import plan as plan_mod
from .. import plan_model as plan_model_mod

EPI_SRC = Path(__file__).resolve().parent / "aie" / "mm_bias_silu_bf16.cc"
MM_DX_SRC = Path(__file__).resolve().parent / "aie" / "mm_dx_bf16.cc"
COPY_HDR_SRC = Path(__file__).resolve().parent / "aie" / "copy_hdr_i32.cc"


def _a_store_memtile(strip, k, s):
    """How the memtile stores one core row's A strip: [k/s][pixel][s]."""
    return TensorAccessPattern._raw(
        (strip * k,), 0, (strip, k // s, s), (s, strip * s, 1), None
    )


def _as_tap(total_elems, offset, sizes, strides):
    lo, hi = plan_mod.walk_bounds(offset, sizes, strides)
    assert (
        lo >= 0 and hi < total_elems
    ), f"tap leaves buffer: [{lo}, {hi}] vs {total_elems}"
    return TensorAccessPattern._raw(
        (total_elems,), offset, tuple(sizes), tuple(strides), None
    )


def _make_kernels(m, k, n, strip, dtype_in, dtype_out):
    from aie.iron.kernels._common import (
        _kernel_source,
        _make_extern,
        _runtime_lib_include,
    )

    lut = _kernel_source("common/lut_kernel.cc")
    a_ty = np.ndarray[(strip * k,), np.dtype[dtype_in]]
    acc_ty = np.ndarray[(m * n,), np.dtype[np.float32]]
    b_ty = np.ndarray[(k * n,), np.dtype[dtype_in]]
    o_ty = np.ndarray[(m * n,), np.dtype[dtype_out]]
    ltab_ty = np.ndarray[(512,), np.dtype[np.int32]]
    inc_flags = [f"-I{_runtime_lib_include()}", f"-I{lut.parent.parent}"]
    mm_flags = [f"-DDIM_M={m}", f"-DDIM_K={k}", f"-DDIM_N={n}", f"-DSTRIP={strip}"]
    mm_flags += inc_flags
    mm_dx = _make_extern(
        "mm_dx_bf16", MM_DX_SRC, [a_ty, b_ty, acc_ty, np.int32],
        compile_flags=[*mm_flags, "-DBUILD_MM_DX1"],
    )
    mm_dx2 = _make_extern(
        "mm_dx2_bf16", MM_DX_SRC, [a_ty, b_ty, b_ty, acc_ty, np.int32],
        compile_flags=[*mm_flags, "-DBUILD_MM_DX2"],
    )
    mm_dx3 = _make_extern(
        "mm_dx3_bf16", MM_DX_SRC, [a_ty, b_ty, b_ty, b_ty, acc_ty, np.int32],
        compile_flags=[*mm_flags, "-DBUILD_MM_DX3"],
    )
    epi = _make_extern(
        "mm_bias_silu_bf16", lut, [acc_ty, b_ty, o_ty] + [np.int32] * 10,
        compile_flags=[f'-DAIE_LUT_KERNEL_SOURCE="{EPI_SRC}"', *inc_flags],
    )
    copy_hdr = _make_extern(
        "copy_hdr_i32", COPY_HDR_SRC, [b_ty, ltab_ty], compile_flags=inc_flags
    )
    return mm_dx, mm_dx2, mm_dx3, epi, copy_hdr


def _build_a_fifos(
    n_aie_cols, n_aie_rows, strip, k, fifo_depth, a_store, a_l2_ty, a_l1_ty
):
    a_l3l2 = []
    a_l2l1 = [[None] * n_aie_cols for _ in range(n_aie_rows)]
    if n_aie_cols == 4:
        for p in range(2):
            for half in range(2):
                idx = 2 * p + half
                fifo = ObjectFifo(a_l2_ty, name=f"A_L3L2_{idx}", depth=fifo_depth)
                a_l3l2.append(fifo)
                a_tmp = fifo.cons(from_stream=a_store).split(
                    [0, strip * k],
                    obj_types=[a_l1_ty, a_l1_ty],
                    names=[
                        f"A_L2L1_p{p}_r{2 * half}",
                        f"A_L2L1_p{p}_r{2 * half + 1}",
                    ],
                )
                for lc in range(2):
                    a_l2l1[2 * half][2 * p + lc] = a_tmp[0]
                    a_l2l1[2 * half + 1][2 * p + lc] = a_tmp[1]
        return a_l3l2, a_l2l1
    for col in range(n_aie_cols):
        fifo = ObjectFifo(a_l2_ty, name=f"A_L3L2_{col}", depth=fifo_depth)
        a_l3l2.append(fifo)
        a_tmp = fifo.cons(from_stream=a_store).split(
            [strip * k * i for i in range(n_aie_rows)],
            obj_types=[a_l1_ty] * n_aie_rows,
            names=[f"A_L2L1_{col}_{row}" for row in range(n_aie_rows)],
        )
        for j in range(n_aie_rows):
            a_l2l1[j][col] = a_tmp[j]
    return a_l3l2, a_l2l1


def _build_bc_fifos(
    n_aie_cols, n_aie_rows, m, n, fifo_depth, dims, b_l2_ty, b_l1_ty, c_l2_ty, c_l1_ty
):
    b_l3l2, b_l2l1, c_l2l3 = [], [], []
    c_l1l2 = [[] for _ in range(n_aie_rows)]
    for col in range(n_aie_cols):
        b_fifo = ObjectFifo(b_l2_ty, name=f"B_L3L2_{col}", depth=4)
        b_l3l2.append(b_fifo)
        b_l2l1.append(
            b_fifo.cons().forward(
                obj_type=b_l1_ty, depth=4, name=f"B_L2L1_{col}", to_stream=dims.B
            )
        )
        c_fifo = ObjectFifo(
            c_l2_ty, name=f"C_L2L3_{col}", depth=fifo_depth, to_stream=dims.C
        )
        c_l2l3.append(c_fifo)
        c_tmp = c_fifo.prod().join(
            [m * n * i for i in range(n_aie_rows)],
            obj_types=[c_l1_ty] * n_aie_rows,
            names=[f"C_L1L2_{col}_{row}" for row in range(n_aie_rows)],
            depths=[1] * n_aie_rows,
        )
        for j in range(n_aie_rows):
            c_l1l2[j].append(c_tmp[j])
    return b_l3l2, b_l2l1, c_l1l2, c_l2l3


def _dispatch_acc(q_idx, acc_list, c0, c1, c2, fn):
    with if_(q_idx == c0) as b0:
        fn(acc_list[0])
    with else_(b0):
        with if_(q_idx == c1) as b1:
            fn(acc_list[1])
        with else_(b1):
            with if_(q_idx == c2) as b2:
                fn(acc_list[2])
            with else_(b2):
                fn(acc_list[3])


def _emit_chunk_b(
    n_dx, rn_p, in_b, elem_in_a, z_i32, acc_list, consts, mm_dx, mm_dx2, mm_dx3
):
    c0, c1, c2, c3, _, _, _ = consts
    with if_(n_dx == c3) as is_dx3:
        for q in range_(rn_p):
            q_i32 = arith.index_cast(q, to=T.i32())
            bs = in_b.acquire(3)
            _dispatch_acc(
                q_i32, acc_list, c0, c1, c2,
                lambda acc, bs=bs: mm_dx3(
                    elem_in_a, bs[0], bs[1], bs[2], acc, z_i32
                ),
            )
            in_b.release(3)
    with else_(is_dx3):
        with if_(n_dx == c2) as is_dx2:
            for q in range_(rn_p):
                q_i32 = arith.index_cast(q, to=T.i32())
                bs = in_b.acquire(2)
                _dispatch_acc(
                    q_i32, acc_list, c0, c1, c2,
                    lambda acc, bs=bs: mm_dx2(elem_in_a, bs[0], bs[1], acc, z_i32),
                )
                in_b.release(2)
        with else_(is_dx2):
            for q in range_(rn_p):
                q_i32 = arith.index_cast(q, to=T.i32())
                b0 = in_b.acquire(1)
                _dispatch_acc(
                    q_i32, acc_list, c0, c1, c2,
                    lambda acc, b0=b0: mm_dx(elem_in_a, b0, acc, z_i32),
                )
                in_b.release(1)


def _emit_skip_a_pass(kind_code, n_chunks, rn_p, in_b, consts):
    c0, c1, _, _, _, _, c9 = consts
    n_taps = arith.select(kind_code == c0, c1, c9)
    total_b = n_taps * n_chunks * rn_p
    for _ in range_(total_b):
        in_b.acquire(1)
        in_b.release(1)


def _emit_active_a_pass(
    kind_code, n_a_groups, n_chunks, rn_p, in_a, in_b, acc_list, consts,
    mm_dx, mm_dx2, mm_dx3,
):
    c0, c1, c2, c3, _, _, _ = consts
    for g_idx in range_(n_a_groups):
        g_i32 = arith.index_cast(g_idx, to=T.i32())
        n_dx_s = arith.select((g_i32 & c1) == c0, c2, c1)
        n_dx = arith.select(
            kind_code == c0, c1, arith.select(kind_code == c1, c3, n_dx_s)
        )
        for c_idx in range_(n_chunks):
            c_i32 = arith.index_cast(c_idx, to=T.i32())
            z_i32 = arith.select((g_i32 == c0) & (c_i32 == c0), c1, c0)
            elem_in_a = in_a.acquire(1)
            _emit_chunk_b(
                n_dx, rn_p, in_b, elem_in_a, z_i32, acc_list,
                consts, mm_dx, mm_dx2, mm_dx3,
            )
            in_a.release(1)


def _emit_core_layer(
    l_idx, ltab, in_a, in_b, out_c, acc_list, consts, idx_c, kernels,
    row_off, row_off_c, m,
):
    c0, c1, c2, c3, c4, c6, _c9 = consts
    idx_2, idx_stride, idx_k = idx_c
    mm_dx, mm_dx2, mm_dx3, epi = kernels
    base = idx_2 + l_idx * idx_stride
    n_chunks = ltab[base + idx_k[0]]
    my_m_blks = ltab[base + idx_k[1]]
    rn_col = ltab[base + idx_k[2]]
    mode = ltab[base + idx_k[3]]
    r_start = ltab[base + idx_k[4]] + row_off_c
    r_step = ltab[base + idx_k[5]]
    wp = ltab[base + idx_k[6]]
    hwp = ltab[base + idx_k[7]]
    mask_on_v = ltab[base + idx_k[8]]
    clo = ltab[base + idx_k[9]]
    chi = ltab[base + idx_k[10]]
    kind_code = ltab[base + idx_k[11]]  # 0: pointwise, 1: 3x3, 2: stride-2
    pair_passes = ltab[base + idx_k[12]]
    n_a_groups = arith.select(
        kind_code == c0, c1, arith.select(kind_code == c1, c3, c6)
    )
    row2_delta = arith.constant(row_off - 2 * m) if row_off >= 2 * m else None
    for mb_idx in range_(my_m_blks):
        skip_a = (
            (r_start - row2_delta + arith.index_cast(mb_idx, to=T.i32()) * r_step)
            >= hwp
            if row_off >= 2 * m
            else None
        )
        for ap in range_(pair_passes):
            ap_i32 = arith.index_cast(ap, to=T.i32())
            rem = rn_col - ap_i32 * c4
            rem_pos = arith.select(rem > c0, rem, c0)
            rn_p = arith.select(rem_pos < c4, rem_pos, c4)
            if skip_a is not None:
                with if_(skip_a) as sk_b:
                    _emit_skip_a_pass(kind_code, n_chunks, rn_p, in_b, consts)
                with else_(sk_b):
                    _emit_active_a_pass(
                        kind_code, n_a_groups, n_chunks, rn_p, in_a, in_b,
                        acc_list, consts, mm_dx, mm_dx2, mm_dx3,
                    )
            else:
                _emit_active_a_pass(
                    kind_code, n_a_groups, n_chunks, rn_p, in_a, in_b,
                    acc_list, consts, mm_dx, mm_dx2, mm_dx3,
                )
            for q in range_(rn_p):
                q_i32 = arith.index_cast(q, to=T.i32())
                bias_tile = in_b.acquire(1)
                elem_out = out_c.acquire(1)
                _dispatch_acc(
                    q_i32, acc_list, c0, c1, c2,
                    lambda acc, bt=bias_tile, eo=elem_out: epi(
                        acc, bt, eo, m, mode, mb_idx,
                        r_start, r_step, wp, hwp, mask_on_v, clo, chi,
                    ),
                )
                in_b.release(1)
                out_c.release(1)


def _make_core_fn(row_off: int, m: int):
    def core_fn(
        in_a, in_b, out_c, mm_dx, mm_dx2, mm_dx3, epi, copy_hdr,
        acc0, acc1, acc2, acc3, ltab,
    ):
        # One batch (up to HDR_SLOTS layers) per header tile from B; the worker
        # repeats forever, so the core waits on the next header once the batch ends.
        hdr = in_b.acquire(1)
        copy_hdr(hdr, ltab)
        in_b.release(1)
        consts = tuple(arith.constant(i) for i in (0, 1, 2, 3, 4, 6, 9))
        row_off_c = arith.constant(row_off)
        idx_c = (
            arith.constant(2, index=True),
            arith.constant(plan_mod.HDR_STRIDE, index=True),
            [arith.constant(i, index=True) for i in range(plan_mod.HDR_STRIDE)],
        )
        acc_list = (acc0, acc1, acc2, acc3)
        kernels = (mm_dx, mm_dx2, mm_dx3, epi)
        n_layers = ltab[0]
        for l_idx in range_(n_layers):
            _emit_core_layer(
                l_idx, ltab, in_a, in_b, out_c, acc_list,
                consts, idx_c, kernels, row_off, row_off_c, m,
            )

    return core_fn


def _parse_interval(spec, n_layers, flag):
    parts = spec.split(":")
    if len(parts) != 2:
        raise SystemExit(f"{flag} {spec!r} must have two endpoints start:end")
    try:
        a, b = int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise SystemExit(f"{flag} {spec!r} has non-integer endpoints") from exc
    if not (0 <= a < b <= n_layers):
        raise SystemExit(f"{flag} {a}:{b} out of range for {n_layers} layers")
    return (a, b)


def _parse_segments(segments, segment, n_layers):
    seg0, seg1 = (
        _parse_interval(segment, n_layers, "--segment") if segment else (0, n_layers)
    )
    seg_list = (
        [_parse_interval(s, n_layers, "--segments") for s in segments.split(",")]
        if segments
        else [(seg0, seg1)]
    )
    if len(set(seg_list)) != len(seg_list):
        # a repeated range would get two header tiles, and the W layout one
        raise SystemExit(f"--segments {segments} lists a range twice")
    if (seg0, seg1) not in seg_list:
        raise SystemExit(f"--segment {seg0}:{seg1} is not one of --segments {segments}")
    return (seg0, seg1), seg_list


def _drain_prefix(open_groups, in_flight_q, count):
    for _ in range(count):
        tg_old, _, _, _, _, q_old, _, _ = open_groups.pop(0)
        tg_old.finish()
        for key, cnt in q_old.items():
            in_flight_q[key] -= cnt


def _can_batch_layer(sp, m, n, n_aie_cols, sched, bs, queue_depth):
    g, n_groups, _s, _pp = plan_mod.pair_schedule(sp, m, n, n_aie_cols)
    for gr, lc, rn_col, my_m_blks in sched:
        col_bs = min(bs, my_m_blks)
        if rn_col and col_bs > 1:
            c_walks = plan_mod.c_walks_batch(
                sp, m, gr, n_groups, col_bs, lc, g, rn_col, 0, n
            )
            b_walks = plan_mod.b_walk_batch(sp, lc, g, rn_col, 0, col_bs, 32, n)
            if max(len(c_walks), len(b_walks)) > queue_depth:
                return False
    return True


def _layer_units(sp, m, n, n_aie_cols, n_aie_rows, sched, pair_passes, queue_depth):
    n_steps = max((c[3] for c in sched), default=0)
    max_passes = max(pair_passes, default=0)
    fills_step = (
        len(plan_mod.a_walks_half(sp, m, 0, 0))
        if n_aie_cols == 4
        else len(plan_mod.a_walks(sp, m, 0, n_aie_rows * m))
    )
    use_batch = n_aie_cols == 4 and max_passes == 1 and n_steps > 1
    bs = (
        min(64, n_steps)
        if sp.kind == "p" and sp.Cin == 32
        else min(64, n_steps, max(1, 12 // max(1, fills_step)))
    )
    # On wide planes a batched drain/fill turns into one walk per step.
    if use_batch and _can_batch_layer(sp, m, n, n_aie_cols, sched, bs, queue_depth):
        return True, [
            (step0, min(bs, n_steps - step0), 0) for step0 in range(0, n_steps, bs)
        ]
    return False, [
        (step, 1, a_pass)
        for step in range(n_steps)
        for a_pass in range(max_passes)
    ]


def _unit_steps(use_batch, cur_bs, total_mbs, step0):
    if use_batch:
        return max(0, min(cur_bs, total_mbs - step0))
    return 1 if step0 < total_mbs else 0


def _unit_bc_ops(
    sp, m, k, n, n_aie_cols, g, n_groups, sched, use_batch, step0, cur_bs, a_pass
):
    c_ops, b_ops, cur_bc_tasks = [], [], {}
    for col in range(n_aie_cols):
        gr, lc, rn_col, my_m_blks = sched[col]
        if a_pass * plan_mod.MAX_RN >= rn_col:
            continue
        col_bs = _unit_steps(use_batch, cur_bs, my_m_blks, step0)
        if col_bs <= 0:
            continue
        mb0 = gr + step0 * n_groups
        if col_bs > 1:
            c_walks = plan_mod.c_walks_batch(
                sp, m, mb0, n_groups, col_bs, lc, g, rn_col, a_pass, n
            )
            b_walks = plan_mod.b_walk_batch(sp, lc, g, rn_col, a_pass, col_bs, k, n)
        else:
            c_walks = plan_mod.c_walks_pass(sp, m, mb0, lc, g, rn_col, a_pass, n)
            b_walks = plan_mod.b_walks_pass(sp, lc, g, rn_col, a_pass, k, n)
        c_ops.append((col, c_walks))
        b_ops.append((col, b_walks))
        cur_bc_tasks[("C", col)] = len(c_walks)
        cur_bc_tasks[("B", col)] = len(b_walks)
    return c_ops, b_ops, cur_bc_tasks


def _pair_a_walks(sp, m, n_groups, p_gr, p_mbs, use_batch, step0, cur_bs):
    pair_bs = _unit_steps(use_batch, cur_bs, p_mbs, step0)
    if pair_bs <= 0:
        return None
    mb0 = p_gr + step0 * n_groups
    if pair_bs > 1:
        return (
            plan_mod.a_walks_half_batch(sp, m, mb0, n_groups, pair_bs, 0),
            plan_mod.a_walks_half_batch(sp, m, mb0, n_groups, pair_bs, 1),
        )
    return (
        plan_mod.a_walks_half(sp, m, mb0, 0),
        plan_mod.a_walks_half(sp, m, mb0, 1),
    )


def _unit_a_fills(
    sp, m, n_aie_cols, n_groups, sched, pair_passes, use_batch, step0, cur_bs, a_pass
):
    a_fills = []
    if n_aie_cols == 4:
        for p in range(2):
            if a_pass >= pair_passes[p]:
                continue
            p_gr, _, _, p_mbs = sched[2 * p]
            pair_w = _pair_a_walks(
                sp, m, n_groups, p_gr, p_mbs, use_batch, step0, cur_bs
            )
            if pair_w is not None:
                if pair_w[0]:
                    a_fills.append((2 * p, pair_w[0]))
                if pair_w[1]:
                    a_fills.append((2 * p + 1, pair_w[1]))
        return a_fills
    for col in range(n_aie_cols):
        gr, _, _rn_col, my_m_blks = sched[col]
        if step0 < my_m_blks and a_pass < pair_passes[col]:
            a_fills.append((col, plan_mod.a_walks(sp, m, gr + step0 * n_groups)))
    return a_fills


def _last_hazard_idx(open_groups, layer_idx, ranges, check_in):
    hit = -1
    for i, og in enumerate(open_groups):
        if og[1] == layer_idx:
            continue
        if check_in:
            if any(plan_mod.ranges_overlap(og[7], r) for r in ranges):
                hit = i
        elif plan_mod.ranges_overlap(og[7], ranges) or any(
            plan_mod.ranges_overlap(r, ranges) for r in og[6]
        ):
            hit = i
    return hit


def _queue_a_batches(a_fills, src, src_n, a_hs, tg, cur_a_max, a_room, split_a):
    batch = a_room if split_a else max(cur_a_max, 1)
    for first in range(0, cur_a_max, batch):
        a_tg = TaskGroup() if split_a else tg
        for i in range(first, min(first + batch, cur_a_max)):
            # every A shim's i-th fill in one batch: a column needs both halves
            for col, walks in a_fills:
                if i < len(walks):
                    a_off, a_sizes, a_strides = walks[i]
                    a_hs[col].fill(
                        src, tap=_as_tap(src_n, a_off, a_sizes, a_strides),
                        wait=split_a, group=a_tg,
                    )
        if split_a:
            a_tg.finish()


def _drain_for_budget(
    open_groups, in_flight_q, cur_a_max, cur_b_max, cur_c_max, cur_bc_tasks,
    max_inflight_bds, max_bc_queued,
):
    while open_groups and (
        sum(og[2] + og[3] + og[4] for og in open_groups)
        + cur_a_max + cur_b_max + cur_c_max > max_inflight_bds
        or any(
            in_flight_q.get(key, 0) + cnt > max_bc_queued
            for key, cnt in cur_bc_tasks.items()
        )
    ):
        _drain_prefix(open_groups, in_flight_q, 1)


def _queue_bc_ops(c_ops, b_ops, act, act_elems, weights, w_elems, b_hs, c_hs, tg):
    for col, c_walks in c_ops:
        for c_off, c_sizes, c_strides in c_walks:
            c_hs[col].drain(
                act, tap=_as_tap(act_elems, c_off, c_sizes, c_strides),
                wait=True, group=tg,
            )
    for col, b_walks in b_ops:
        for b_off, b_sizes, b_strides in b_walks:
            b_hs[col].fill(
                weights, tap=_as_tap(w_elems, b_off, b_sizes, b_strides), group=tg
            )


def _emit_unit(
    layer_idx, sp, tile, n_aie_cols, sched_info, unit_info, bufs, hs, limits, state
):
    m, k, n = tile
    g, n_groups, sched, pair_passes = sched_info
    use_batch, step0, cur_bs, a_pass = unit_info
    a_buf, weights, act, a_elems0, w_elems, act_elems = bufs
    a_hs, b_hs, c_hs = hs
    max_inflight_bds, max_bc_queued, queue_depth = limits
    open_groups, in_flight_q = state
    src, src_n = (a_buf, a_elems0) if sp.in_buf == 0 else (act, act_elems)
    in_ranges, out_range = plan_mod.layer_act_ranges(sp, m)
    c_ops, b_ops, cur_bc_tasks = _unit_bc_ops(
        sp, m, k, n, n_aie_cols, g, n_groups, sched, use_batch, step0, cur_bs, a_pass
    )
    a_fills = _unit_a_fills(
        sp, m, n_aie_cols, n_groups, sched, pair_passes,
        use_batch, step0, cur_bs, a_pass,
    )
    cur_a_max = max((len(w) for _, w in a_fills), default=0)
    cur_b_max = max((len(w) for _, w in b_ops), default=0)
    cur_c_max = max((len(w) for _, w in c_ops), default=0)

    waw_war = _last_hazard_idx(open_groups, layer_idx, out_range, check_in=False)
    if waw_war >= 0:
        _drain_prefix(open_groups, in_flight_q, waw_war + 1)

    _drain_for_budget(
        open_groups, in_flight_q, cur_a_max, cur_b_max, cur_c_max, cur_bc_tasks,
        max_inflight_bds, max_bc_queued,
    )
    a_room = max_inflight_bds - cur_b_max - cur_c_max
    split_a = cur_a_max > a_room
    if a_room < 1 or any(cnt > queue_depth for cnt in cur_bc_tasks.values()):
        raise SystemExit(
            f"UNSUPPORTED_MODEL: layer {layer_idx} needs more DMA "
            "transfers in one step than the shim can queue"
        )

    tg = TaskGroup()
    _queue_bc_ops(c_ops, b_ops, act, act_elems, weights, w_elems, b_hs, c_hs, tg)

    raw_idx = _last_hazard_idx(open_groups, layer_idx, in_ranges, check_in=True)
    if raw_idx >= 0:
        _drain_prefix(open_groups, in_flight_q, raw_idx + 1)

    _queue_a_batches(a_fills, src, src_n, a_hs, tg, cur_a_max, a_room, split_a)
    open_groups.append(
        (
            tg, layer_idx, 0 if split_a else cur_a_max, cur_b_max, cur_c_max,
            cur_bc_tasks, in_ranges, out_range,
        )
    )
    for key, cnt in cur_bc_tasks.items():
        in_flight_q[key] = in_flight_q.get(key, 0) + cnt


def _emit_batch_headers(
    b_hs, weights, w_elems, hdr_offs, seg_key, b_idx, n_aie_cols, k, n
):
    hdr_tg = TaskGroup()
    for col in range(n_aie_cols):
        hdr_off = hdr_offs[(seg_key, b_idx, col)]
        b_hs[col].fill(
            weights, tap=_as_tap(w_elems, hdr_off, (k, n), (n, 1)),
            wait=True, group=hdr_tg,
        )
    hdr_tg.finish()


def _emit_batch(specs, seg, batch, tile, grid, hdr_offs, bufs, hs, limits):
    seg0, seg1 = seg
    b_idx, b0, b1 = batch
    m, k, n = tile
    n_aie_cols, n_aie_rows = grid
    _a_buf, weights, _act, _a_elems0, w_elems, _act_elems = bufs
    _a_hs, b_hs, _c_hs = hs
    queue_depth = limits[2]
    _emit_batch_headers(
        b_hs, weights, w_elems, hdr_offs, (seg0, seg1), b_idx, n_aie_cols, k, n
    )
    open_groups, in_flight_q = [], {}
    for layer_idx in range(b0, b1):
        sp = specs[layer_idx]
        g, n_groups, sched, pair_passes = plan_mod.pair_schedule(sp, m, n, n_aie_cols)
        use_batch, units = _layer_units(
            sp, m, n, n_aie_cols, n_aie_rows, sched, pair_passes, queue_depth
        )
        for step0, cur_bs, a_pass in units:
            _emit_unit(
                layer_idx, sp, tile, n_aie_cols,
                (g, n_groups, sched, pair_passes),
                (use_batch, step0, cur_bs, a_pass),
                bufs, hs, limits, (open_groups, in_flight_q),
            )
    if open_groups:
        _drain_prefix(open_groups, in_flight_q, len(open_groups))


@iron.jit
def unified(
    A: In,
    W: In,
    ACT: InOut,
    *,
    layers: CompileTime[str],
    segments: CompileTime[str] = "",
    segment: CompileTime[str] = "",
    mask_on: CompileTime[int] = 1,
    sink_base: CompileTime[int] = 0,
    m: CompileTime[int],
    k: CompileTime[int],
    n: CompileTime[int],
    n_aie_cols: CompileTime[int],
    a_shims: CompileTime[int] = 4,
    target: CompileTime[str] = "npu",
):
    """Layer table = comma-separated `plan.LayerSpec` strings (kinds 't', 's', 'p').

    Every address walk comes from plan.a_walks / plan.b_walk / plan.c_walk_col,
    the same functions the static checks run, so what is checked is what is emitted.
    Nothing about the table reaches the core program.
    """
    assert k == 32 and n == 32, "the walks in plan.py assume 32-wide k and n tiles"
    if mask_on != 1:
        raise SystemExit(
            f"UNSUPPORTED_OPTION: --mask-on={mask_on}; "
            "only masked headers (--mask-on=1) are supported"
        )
    specs = [plan_mod.LayerSpec.from_str(spec) for spec in layers.split(",")]
    if any(sp.lay != "shr" for sp in specs):
        raise SystemExit("UNSUPPORTED_MODEL: only 'shr' layer layouts are supported")
    n_aie_rows, fifo_depth = 4, 2
    dtype_in = np_ndarray_type_get_dtype(A)
    dtype_out = np_ndarray_type_get_dtype(ACT)
    a_elems0 = int(np.prod(np_ndarray_type_get_shape(A)))
    w_elems = int(np.prod(np_ndarray_type_get_shape(W)))
    act_elems = int(np.prod(np_ndarray_type_get_shape(ACT)))
    from aie.iron.kernels.linalg import mm_stream_dims

    prof = npu_profiles.profile(target)
    strip = plan_mod.strip_pixels(m)
    mm_dx, mm_dx2, mm_dx3, epi, copy_hdr = _make_kernels(
        m, k, n, strip, dtype_in, dtype_out
    )
    r, s, t = prof.mmul
    dims = mm_stream_dims(m, k, n, prof.mmul)
    assert m % r == 0 and k % s == 0 and n % t == 0
    assert iron.get_current_device() is not None
    for sp in specs:
        assert sp.Cin % k == 0 and sp.N % n == 0, sp
        errs = plan_mod.check_layer(sp, m, a_elems0, w_elems, act_elems, n_aie_cols)
        assert not errs, (sp.to_str(), errs[:3])
    assert strip == m + r, "the strip is one micro-tile row group wider than m"

    a_l2_rows = 2 if n_aie_cols == 4 else n_aie_rows
    a_l3l2, a_l2l1 = _build_a_fifos(
        n_aie_cols, n_aie_rows, strip, k, fifo_depth,
        _a_store_memtile(strip, k, s),
        np.ndarray[(strip * k * a_l2_rows,), np.dtype[dtype_in]],
        np.ndarray[(strip, k), np.dtype[dtype_in]],
    )
    b_l3l2, b_l2l1, c_l1l2, c_l2l3 = _build_bc_fifos(
        n_aie_cols, n_aie_rows, m, n, fifo_depth, dims,
        np.ndarray[(k * n,), np.dtype[dtype_in]],
        np.ndarray[(k, n), np.dtype[dtype_in]],
        np.ndarray[(m * n * n_aie_rows,), np.dtype[dtype_out]],
        np.ndarray[(m, n), np.dtype[dtype_out]],
    )
    ltabs = [
        [Buffer(np.ndarray[(512,), np.dtype[np.int32]], name=f"ltab_{r}_{c}")
         for c in range(n_aie_cols)]
        for r in range(n_aie_rows)
    ]
    accs = [
        [[Buffer(np.ndarray[(m * n,), np.dtype[np.float32]], name=f"acc{q}_{r}_{c}")
          for c in range(n_aie_cols)] for r in range(n_aie_rows)]
        for q in range(plan_mod.MAX_RN)
    ]
    workers = Worker.grid(
        n_aie_rows,
        n_aie_cols,
        lambda row, col: Worker(
            _make_core_fn(row * m, m),
            [
                a_l2l1[row][col].cons(), b_l2l1[col].cons(), c_l1l2[row][col].prod(),
                mm_dx, mm_dx2, mm_dx3, epi, copy_hdr,
                accs[0][row][col], accs[1][row][col],
                accs[2][row][col], accs[3][row][col], ltabs[row][col],
            ],
            stack_size=0xD00,
        ),
    )
    flat_workers = [w for row in workers for w in row]
    (seg0, seg1), seg_list = _parse_segments(segments, segment, len(specs))
    base_w = sum((sp.K + k) * sp.N for sp in specs)
    _, hdr_offs = plan_mod.pack_seg_headers(
        specs, seg_list, m, mask_on=mask_on, k=k, n=n,
        n_cols=n_aie_cols, base_w_elems=base_w,
    )

    def sequence(a_buf, w_buf, act_buf, a_hs, b_hs, c_hs):
        max_inflight_bds = prof.max_inflight_bds
        max_bc_queued = prof.max_bc_queued
        queue_depth = prof.queue_depth  # one step alone may fill the whole queue
        limits = (max_inflight_bds, max_bc_queued, queue_depth)
        bufs = (a_buf, w_buf, act_buf, a_elems0, w_elems, act_elems)
        hs = (a_hs, b_hs, c_hs)
        for b_idx, b0 in enumerate(range(seg0, seg1, plan_mod.HDR_SLOTS)):
            b1 = min(seg1, b0 + plan_mod.HDR_SLOTS)
            _emit_batch(
                specs, (seg0, seg1), (b_idx, b0, b1), (m, k, n),
                (n_aie_cols, n_aie_rows), hdr_offs, bufs, hs, limits,
            )

    rt = Runtime(
        sequence,
        [
            A, W, ACT,
            [f.prod() for f in a_l3l2],
            [f.prod() for f in b_l3l2],
            [f.cons() for f in c_l2l3],
        ],
    )
    dev = iron.get_current_device()
    return Program(dev, rt, workers=flat_workers).resolve_program()


def _make_argparser():
    p = argparse.ArgumentParser(prog="unified table-driven epilogue-core generator")
    add_compile_args(p, short_dev=None)
    p.add_argument("--layers", type=str, required=True)
    p.add_argument("--segments", type=str, default="")
    p.add_argument("--segment", type=str, default="")
    p.add_argument("--a-elems", type=int, required=True)
    p.add_argument("--w-elems", type=int, required=True)
    p.add_argument("--act-elems", type=int, required=True)
    p.add_argument("--mask-on", type=int, choices=[1], default=1)
    p.add_argument("--sink-base", type=int, default=0)
    p.add_argument("-m", type=int, default=plan_model_mod.DEFAULT_TILE_M)
    p.add_argument("-k", type=int, default=32)
    p.add_argument("-n", type=int, default=32)
    p.add_argument("--n-aie-cols", type=int, choices=[1, 2, 4], default=4)
    return p


def _compile_kwargs(opts):
    di = str_to_dtype("bf16")

    def mk(shape):
        return np.ndarray[shape, np.dtype[di]]

    return dict(
        A=mk((opts.a_elems,)),
        W=mk((opts.w_elems,)),
        ACT=mk((opts.act_elems,)),
        layers=opts.layers,
        segments=opts.segments,
        segment=opts.segment,
        mask_on=opts.mask_on,
        sink_base=opts.sink_base,
        m=opts.m,
        k=opts.k,
        n=opts.n,
        n_aie_cols=opts.n_aie_cols,
        target=opts.dev,
    )


def main():
    opts = _make_argparser().parse_args()
    run_design_cli(
        unified,
        opts,
        compile_kwargs=_compile_kwargs,
        run_and_verify=lambda o: (_ for _ in ()).throw(
            SystemExit("use the bench scripts")
        ),
        device=lambda o: from_name(
            o.dev, n_cols=o.n_aie_cols if o.dev in ("npu", "npu2") else None
        ),
    )


if __name__ == "__main__":
    main()
