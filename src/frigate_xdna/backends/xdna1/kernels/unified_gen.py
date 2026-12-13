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
import aie.iron.kernels as kernels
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

from .. import plan as plan_mod
from .. import plan_model as plan_model_mod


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


EPI_SRC = Path(__file__).resolve().parent / "aie" / "mm_bias_silu_bf16.cc"
MM_DX_SRC = Path(__file__).resolve().parent / "aie" / "mm_dx_bf16.cc"
COPY_HDR_SRC = Path(__file__).resolve().parent / "aie" / "copy_hdr_i32.cc"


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
    emulate_bf16_mmul_with_bfp16: CompileTime[bool] = False,
    use_chess: CompileTime[bool] = False,
):
    """Layer table = comma-separated `plan.LayerSpec` strings (kinds 't', 's', 'p').

    Every address walk comes from plan.a_walks / plan.b_walk / plan.c_walk_col,
    the same functions the static checks run, so what is checked is what is emitted.
    Nothing about the table reaches the core program.
    """
    assert k == 32 and n == 32, "the walks in plan.py assume 32-wide k and n tiles"
    SP = [plan_mod.LayerSpec.from_str(spec) for spec in layers.split(",")]
    if any(sp.lay != "shr" for sp in SP):
        # the A walks and hazard ranges address the shared-border layout only
        raise SystemExit("UNSUPPORTED_MODEL: only 'shr' layer layouts are supported")
    L = len(SP)
    n_aie_rows = 4
    fifo_depth = 2
    dtype_in = np_ndarray_type_get_dtype(A)
    dtype_out = np_ndarray_type_get_dtype(ACT)
    A_elems0 = int(np.prod(np_ndarray_type_get_shape(A)))
    W_elems = int(np.prod(np_ndarray_type_get_shape(W)))
    ACT_elems = int(np.prod(np_ndarray_type_get_shape(ACT)))
    matmul_meta = kernels.mm(
        dim_m=m,
        dim_k=k,
        dim_n=n,
        input_dtype=dtype_in,
        output_dtype=np.float32,
        b_col_maj=False,
        c_col_maj=False,
        use_chess=use_chess,
        emulate_bf16_mmul_with_bfp16=emulate_bf16_mmul_with_bfp16,
        vectorized=True,
    )
    from aie.iron.kernels._common import (
        _kernel_source,
        _make_extern,
        _runtime_lib_include,
    )

    _lut = _kernel_source("common/lut_kernel.cc")
    _a_ty = np.ndarray[(plan_mod.strip_pixels(m) * k,), np.dtype[dtype_in]]
    _acc_ty = np.ndarray[(m * n,), np.dtype[np.float32]]
    _b_ty = np.ndarray[(k * n,), np.dtype[dtype_in]]
    _o_ty = np.ndarray[(m * n,), np.dtype[dtype_out]]
    _ltab_ty = np.ndarray[(512,), np.dtype[np.int32]]
    strip = plan_mod.strip_pixels(m)
    _mm_flags = [
        f"-DDIM_M={m}",
        f"-DDIM_K={k}",
        f"-DDIM_N={n}",
        f"-DSTRIP={strip}",
        f"-I{_runtime_lib_include()}",
        f"-I{_lut.parent.parent}",
    ]
    mm_dx_kernel = _make_extern(
        "mm_dx_bf16",
        MM_DX_SRC,
        [_a_ty, _b_ty, _acc_ty, np.int32],
        compile_flags=[*_mm_flags, "-DBUILD_MM_DX1"],
    )
    mm_dx2_kernel = _make_extern(
        "mm_dx2_bf16",
        MM_DX_SRC,
        [_a_ty, _b_ty, _b_ty, _acc_ty, np.int32],
        compile_flags=[*_mm_flags, "-DBUILD_MM_DX2"],
    )
    mm_dx3_kernel = _make_extern(
        "mm_dx3_bf16",
        MM_DX_SRC,
        [_a_ty, _b_ty, _b_ty, _b_ty, _acc_ty, np.int32],
        compile_flags=[*_mm_flags, "-DBUILD_MM_DX3"],
    )
    epi_kernel = _make_extern(
        "mm_bias_silu_bf16",
        _lut,
        [_acc_ty, _b_ty, _o_ty] + [np.int32] * 10,
        compile_flags=[
            f'-DAIE_LUT_KERNEL_SOURCE="{EPI_SRC}"',
            f"-I{_runtime_lib_include()}",
            f"-I{_lut.parent.parent}",
        ],
    )
    copy_hdr_kernel = _make_extern(
        "copy_hdr_i32",
        COPY_HDR_SRC,
        [_b_ty, _ltab_ty],
        compile_flags=[
            f"-I{_runtime_lib_include()}",
            f"-I{_lut.parent.parent}",
        ],
    )
    r, s, t = matmul_meta.mac_dims
    dims = matmul_meta.stream_dims
    assert m % r == 0 and k % s == 0 and n % t == 0
    dev = iron.get_current_device()
    assert dev is not None
    for sp in SP:
        assert sp.Cin % k == 0 and sp.N % n == 0, sp
        errs = plan_mod.check_layer(sp, m, A_elems0, W_elems, ACT_elems, n_aie_cols)
        assert not errs, (sp.to_str(), errs[:3])

    # A is carried as strips of `strip` pixels per core row (plan.a_walks); the core
    # reads dx windows directly from L1 via mm_dx_bf16.
    assert strip == m + r, "the strip is one micro-tile row group wider than m"
    a_store = _a_store_memtile(strip, k, s)
    A_l2_rows = 2 if n_aie_cols == 4 else n_aie_rows
    A_l2_ty = np.ndarray[(strip * k * A_l2_rows,), np.dtype[dtype_in]]
    B_l2_ty = np.ndarray[(k * n,), np.dtype[dtype_in]]
    C_l2_ty = np.ndarray[(m * n * n_aie_rows,), np.dtype[dtype_out]]
    A_l1_ty = np.ndarray[(strip, k), np.dtype[dtype_in]]
    B_l1_ty = np.ndarray[(k, n), np.dtype[dtype_in]]
    C_l1_ty = np.ndarray[(m, n), np.dtype[dtype_out]]

    # When n_aie_cols == 4: 2x2 A-broadcast (pair 0 = cols 0..1, pair 1 = cols 2..3;
    # 2 shims per pair each feed 2 core rows), plus independent B[col] and C[col].
    A_l3l2_fifos: list[ObjectFifo] = []
    A_l2l1_fifos: list[list[ObjectFifo]] = [
        [None] * n_aie_cols for _ in range(n_aie_rows)
    ]
    B_l3l2_fifos: list[ObjectFifo] = []
    B_l2l1_fifos: list[ObjectFifo] = []
    C_l1l2_fifos: list[list[ObjectFifo]] = [[] for _ in range(n_aie_rows)]
    C_l2l3_fifos: list[ObjectFifo] = []

    if n_aie_cols == 4:
        for p in range(2):
            for half in range(2):
                idx = 2 * p + half
                a_l3l2 = ObjectFifo(A_l2_ty, name=f"A_L3L2_{idx}", depth=fifo_depth)
                A_l3l2_fifos.append(a_l3l2)
                a_tmp = a_l3l2.cons(from_stream=a_store).split(
                    [0, strip * k],
                    obj_types=[A_l1_ty, A_l1_ty],
                    names=[f"A_L2L1_p{p}_r{2 * half}", f"A_L2L1_p{p}_r{2 * half + 1}"],
                )
                for lc in range(2):
                    A_l2l1_fifos[2 * half][2 * p + lc] = a_tmp[0]
                    A_l2l1_fifos[2 * half + 1][2 * p + lc] = a_tmp[1]
    else:
        for col in range(n_aie_cols):
            a_l3l2 = ObjectFifo(A_l2_ty, name=f"A_L3L2_{col}", depth=fifo_depth)
            A_l3l2_fifos.append(a_l3l2)
            a_tmp_fifos = a_l3l2.cons(from_stream=a_store).split(
                [strip * k * i for i in range(n_aie_rows)],
                obj_types=[A_l1_ty] * n_aie_rows,
                names=[f"A_L2L1_{col}_{row}" for row in range(n_aie_rows)],
            )
            for j in range(n_aie_rows):
                A_l2l1_fifos[j][col] = a_tmp_fifos[j]

    for col in range(n_aie_cols):
        b_l3l2 = ObjectFifo(B_l2_ty, name=f"B_L3L2_{col}", depth=4)
        B_l3l2_fifos.append(b_l3l2)
        B_l2l1_fifos.append(
            b_l3l2.cons().forward(
                obj_type=B_l1_ty, depth=4, name=f"B_L2L1_{col}", to_stream=dims.B
            )
        )
        c_l2l3 = ObjectFifo(
            C_l2_ty, name=f"C_L2L3_{col}", depth=fifo_depth, to_stream=dims.C
        )
        C_l2l3_fifos.append(c_l2l3)
        c_tmp_fifos = c_l2l3.prod().join(
            [m * n * i for i in range(n_aie_rows)],
            obj_types=[C_l1_ty] * n_aie_rows,
            names=[f"C_L1L2_{col}_{row}" for row in range(n_aie_rows)],
            depths=[1] * n_aie_rows,
        )
        for j in range(n_aie_rows):
            C_l1l2_fifos[j].append(c_tmp_fifos[j])

    ltabs = [
        [Buffer(_ltab_ty, name=f"ltab_{row}_{col}") for col in range(n_aie_cols)]
        for row in range(n_aie_rows)
    ]
    accs = [
        [
            [
                Buffer(
                    np.ndarray[(m * n,), np.dtype[np.float32]],
                    name=f"acc{q}_{row}_{col}",
                )
                for col in range(n_aie_cols)
            ]
            for row in range(n_aie_rows)
        ]
        for q in range(plan_mod.MAX_RN)
    ]

    def _make_core_fn(row_off: int):
        def core_fn(
            in_a,
            in_b,
            out_c,
            mm_dx,
            mm_dx2,
            mm_dx3,
            epi,
            copy_hdr,
            acc0,
            acc1,
            acc2,
            acc3,
            ltab,
        ):
            # One batch (up to HDR_SLOTS layers) per header tile from B; the worker
            # repeats forever, so the core code waits on the next header tile once
            # all layers in the batch complete.
            hdr = in_b.acquire(1)
            copy_hdr(hdr, ltab)
            in_b.release(1)

            c0 = arith.constant(0)
            c1 = arith.constant(1)
            c2 = arith.constant(2)
            c3 = arith.constant(3)
            c4 = arith.constant(4)
            c6 = arith.constant(6)
            row_off_c = arith.constant(row_off)
            idx_2 = arith.constant(2, index=True)
            idx_stride = arith.constant(plan_mod.HDR_STRIDE, index=True)
            idx_k = [arith.constant(i, index=True) for i in range(plan_mod.HDR_STRIDE)]
            acc_list = (acc0, acc1, acc2, acc3)

            def _dispatch_acc(q_idx, fn):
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

            def call_mm1(q_idx, elem_in_a, b0, z_i32):
                _dispatch_acc(q_idx, lambda acc: mm_dx(elem_in_a, b0, acc, z_i32))

            def call_mm2(q_idx, elem_in_a, b0, b1, z_i32):
                _dispatch_acc(
                    q_idx, lambda acc: mm_dx2(elem_in_a, b0, b1, acc, z_i32)
                )

            def call_mm3(q_idx, elem_in_a, b0, b1, b2, z_i32):
                _dispatch_acc(
                    q_idx, lambda acc: mm_dx3(elem_in_a, b0, b1, b2, acc, z_i32)
                )

            def call_epi(
                q_idx,
                bias_tile,
                elem_out,
                mode,
                mb_idx,
                r_start,
                r_step,
                wp,
                hwp,
                mask_on_v,
                clo,
                chi,
            ):
                with if_(q_idx == c0) as b0:
                    epi(
                        acc_list[0], bias_tile, elem_out, m, mode, mb_idx,
                        r_start, r_step, wp, hwp, mask_on_v, clo, chi,
                    )
                with else_(b0):
                    with if_(q_idx == c1) as b1:
                        epi(
                            acc_list[1], bias_tile, elem_out, m, mode, mb_idx,
                            r_start, r_step, wp, hwp, mask_on_v, clo, chi,
                        )
                    with else_(b1):
                        with if_(q_idx == c2) as b2:
                            epi(
                                acc_list[2], bias_tile, elem_out, m, mode, mb_idx,
                                r_start, r_step, wp, hwp, mask_on_v, clo, chi,
                            )
                        with else_(b2):
                            epi(
                                acc_list[3], bias_tile, elem_out, m, mode, mb_idx,
                                r_start, r_step, wp, hwp, mask_on_v, clo, chi,
                            )

            n_layers = ltab[0]
            for l_idx in range_(n_layers):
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
                kind_code = ltab[base + idx_k[11]]  # 0='p', 1='t', 2='s'
                pair_passes = ltab[base + idx_k[12]]

                n_a_groups = arith.select(
                    kind_code == c0,
                    c1,
                    arith.select(kind_code == c1, c3, c6),
                )

                for mb_idx in range_(my_m_blks):
                    for ap in range_(pair_passes):
                        ap_i32 = arith.index_cast(ap, to=T.i32())
                        rem = rn_col - ap_i32 * c4
                        rem_pos = arith.select(rem > c0, rem, c0)
                        rn_p = arith.select(rem_pos < c4, rem_pos, c4)
                        for g_idx in range_(n_a_groups):
                            g_i32 = arith.index_cast(g_idx, to=T.i32())
                            g_par = g_i32 & c1
                            n_dx_s = arith.select(g_par == c0, c2, c1)
                            n_dx = arith.select(
                                kind_code == c0,
                                c1,
                                arith.select(kind_code == c1, c3, n_dx_s),
                            )
                            for c_idx in range_(n_chunks):
                                c_i32 = arith.index_cast(c_idx, to=T.i32())
                                z_i32 = arith.select(
                                    (g_i32 == c0) & (c_i32 == c0),
                                    c1,
                                    c0,
                                )
                                elem_in_a = in_a.acquire(1)
                                with if_(n_dx == c3) as is_dx3:
                                    for q in range_(rn_p):
                                        q_i32 = arith.index_cast(q, to=T.i32())
                                        bs = in_b.acquire(3)
                                        call_mm3(
                                            q_i32,
                                            elem_in_a,
                                            bs[0],
                                            bs[1],
                                            bs[2],
                                            z_i32,
                                        )
                                        in_b.release(3)
                                with else_(is_dx3):
                                    with if_(n_dx == c2) as is_dx2:
                                        for q in range_(rn_p):
                                            q_i32 = arith.index_cast(q, to=T.i32())
                                            bs = in_b.acquire(2)
                                            call_mm2(
                                                q_i32,
                                                elem_in_a,
                                                bs[0],
                                                bs[1],
                                                z_i32,
                                            )
                                            in_b.release(2)
                                    with else_(is_dx2):
                                        for q in range_(rn_p):
                                            q_i32 = arith.index_cast(q, to=T.i32())
                                            b0 = in_b.acquire(1)
                                            call_mm1(q_i32, elem_in_a, b0, z_i32)
                                            in_b.release(1)
                                in_a.release(1)
                        for q in range_(rn_p):
                            q_i32 = arith.index_cast(q, to=T.i32())
                            bias_tile = in_b.acquire(1)
                            elem_out = out_c.acquire(1)
                            call_epi(
                                q_i32,
                                bias_tile,
                                elem_out,
                                mode,
                                mb_idx,
                                r_start,
                                r_step,
                                wp,
                                hwp,
                                mask_on_v,
                                clo,
                                chi,
                            )
                            in_b.release(1)
                            out_c.release(1)

        return core_fn

    workers = Worker.grid(
        n_aie_rows,
        n_aie_cols,
        lambda row, col: Worker(
            _make_core_fn(row * m),
            [
                A_l2l1_fifos[row][col].cons(),
                B_l2l1_fifos[col].cons(),
                C_l1l2_fifos[row][col].prod(),
                mm_dx_kernel,
                mm_dx2_kernel,
                mm_dx3_kernel,
                epi_kernel,
                copy_hdr_kernel,
                accs[0][row][col],
                accs[1][row][col],
                accs[2][row][col],
                accs[3][row][col],
                ltabs[row][col],
            ],
            stack_size=0xD00,
        ),
    )
    flat_workers = [w for row in workers for w in row]

    A_prods = [f.prod() for f in A_l3l2_fifos]
    B_prods = [f.prod() for f in B_l3l2_fifos]
    C_conses = [f.cons() for f in C_l2l3_fifos]

    seg0, seg1 = (int(v) for v in segment.split(":")) if segment else (0, L)
    seg_list = (
        [tuple(int(v) for v in s.split(":")) for s in segments.split(",")]
        if segments
        else [(seg0, seg1)]
    )
    base_w = sum((sp.K + k) * sp.N for sp in SP)
    _, hdr_offs = plan_mod.pack_seg_headers(
        SP,
        seg_list,
        m,
        mask_on=mask_on,
        k=k,
        n=n,
        n_cols=n_aie_cols,
        base_w_elems=base_w,
    )

    def sequence(A, W, ACT, A_hs, B_hs, C_hs):
        max_inflight_bds = 14
        max_bc_queued = 3
        queue_depth = 4  # shim DMA task queue: one step alone may fill it

        def _drain_prefix(open_groups, in_flight_q, count):
            for _ in range(count):
                tg_old, _, _, _, _, q_old, _, _ = open_groups.pop(0)
                tg_old.finish()
                for key, cnt in q_old.items():
                    in_flight_q[key] -= cnt

        for b_idx, b0 in enumerate(range(seg0, seg1, plan_mod.HDR_SLOTS)):
            b1 = min(seg1, b0 + plan_mod.HDR_SLOTS)
            hdr_tg = TaskGroup()
            for col in range(n_aie_cols):
                hdr_off = hdr_offs[((seg0, seg1), b_idx, col)]
                B_hs[col].fill(
                    W,
                    tap=_as_tap(W_elems, hdr_off, (k, n), (n, 1)),
                    wait=True,
                    group=hdr_tg,
                )
            hdr_tg.finish()
            open_groups = []
            in_flight_q: dict[tuple[str, int], int] = {}
            for layer_idx in range(b0, b1):
                sp = SP[layer_idx]
                g, n_groups, sched, pair_passes = plan_mod.pair_schedule(
                    sp, m, n, n_aie_cols
                )
                n_steps = max((c[3] for c in sched), default=0)
                max_passes = max(pair_passes, default=0)
                src, src_n = (A, A_elems0) if sp.in_buf == 0 else (ACT, ACT_elems)
                in_ranges, out_range = plan_mod.layer_act_ranges(sp, m)
                fills_step = (
                    len(plan_mod.a_walks_half(sp, m, 0, 0))
                    if n_aie_cols == 4
                    else len(plan_mod.a_walks(sp, m, 0, n_aie_rows * m))
                )
                use_batch = n_aie_cols == 4 and max_passes == 1 and n_steps > 1
                if use_batch:
                    if sp.kind == "p" and sp.Cin == 32:
                        bs = min(64, n_steps)
                    else:
                        bs = min(64, n_steps, max(1, 12 // max(1, fills_step)))
                    # On wide planes a "batched" drain or weight fill turns into
                    # one walk per step: past the queue depth it cannot be queued.
                    for col in range(n_aie_cols):
                        gr, lc, rn_col, my_m_blks = sched[col]
                        col_bs = min(bs, my_m_blks)
                        if rn_col and col_bs > 1:
                            c_walks = plan_mod.c_walks_batch(
                                sp, m, gr, n_groups, col_bs, lc, g, rn_col, 0, n
                            )
                            b_walks = plan_mod.b_walk_batch(
                                sp, lc, g, rn_col, 0, col_bs, k, n
                            )
                            if max(len(c_walks), len(b_walks)) > queue_depth:
                                use_batch = False
                if use_batch:
                    units = [
                        (step0, min(bs, n_steps - step0), 0)
                        for step0 in range(0, n_steps, bs)
                    ]
                else:
                    units = [
                        (step, 1, a_pass)
                        for step in range(n_steps)
                        for a_pass in range(max_passes)
                    ]

                for step0, cur_bs, a_pass in units:
                    c_ops = []
                    b_ops = []
                    cur_bc_tasks: dict[tuple[str, int], int] = {}
                    for col in range(n_aie_cols):
                        gr, lc, rn_col, my_m_blks = sched[col]
                        if a_pass * plan_mod.MAX_RN >= rn_col:
                            continue
                        col_bs = (
                            max(0, min(cur_bs, my_m_blks - step0))
                            if use_batch
                            else (1 if step0 < my_m_blks else 0)
                        )
                        if col_bs <= 0:
                            continue
                        mb0 = gr + step0 * n_groups
                        if col_bs > 1:
                            c_walks = plan_mod.c_walks_batch(
                                sp, m, mb0, n_groups, col_bs, lc, g, rn_col, a_pass, n
                            )
                            b_walks = plan_mod.b_walk_batch(
                                sp, lc, g, rn_col, a_pass, col_bs, k, n
                            )
                        else:
                            c_walks = plan_mod.c_walks_pass(
                                sp, m, mb0, lc, g, rn_col, a_pass, n
                            )
                            b_walks = [
                                plan_mod.b_walk_pass(sp, lc, g, rn_col, a_pass, k, n)
                            ]
                        c_ops.append((col, c_walks))
                        b_ops.append((col, b_walks))
                        cur_bc_tasks[("C", col)] = len(c_walks)
                        cur_bc_tasks[("B", col)] = len(b_walks)

                    a_fills = []
                    if n_aie_cols == 4:
                        for p in range(2):
                            p_gr, _, _, p_mbs = sched[2 * p]
                            if a_pass >= pair_passes[p]:
                                continue
                            pair_bs = (
                                max(0, min(cur_bs, p_mbs - step0))
                                if use_batch
                                else (1 if step0 < p_mbs else 0)
                            )
                            if pair_bs <= 0:
                                continue
                            mb0 = p_gr + step0 * n_groups
                            if pair_bs > 1:
                                w0 = plan_mod.a_walks_half_batch(
                                    sp, m, mb0, n_groups, pair_bs, 0
                                )
                                w1 = plan_mod.a_walks_half_batch(
                                    sp, m, mb0, n_groups, pair_bs, 1
                                )
                            else:
                                w0 = plan_mod.a_walks_half(sp, m, mb0, 0)
                                w1 = plan_mod.a_walks_half(sp, m, mb0, 1)
                            a_fills.append((2 * p, w0))
                            a_fills.append((2 * p + 1, w1))
                    else:
                        for col in range(n_aie_cols):
                            gr, _, rn_col, my_m_blks = sched[col]
                            if step0 < my_m_blks and a_pass < pair_passes[col]:
                                mb0 = gr + step0 * n_groups
                                a_fills.append((col, plan_mod.a_walks(sp, m, mb0)))

                    cur_a_max = max((len(w) for _, w in a_fills), default=0)
                    cur_b_max = max((len(w) for _, w in b_ops), default=0)
                    cur_c_max = max((len(w) for _, w in c_ops), default=0)

                    # Drain older layers with WAW/WAR hazards before queuing C/B.
                    waw_war = -1
                    for i, og in enumerate(open_groups):
                        if og[1] == layer_idx:
                            continue
                        if plan_mod.ranges_overlap(og[7], out_range) or any(
                            plan_mod.ranges_overlap(r, out_range) for r in og[6]
                        ):
                            waw_war = i
                    if waw_war >= 0:
                        _drain_prefix(open_groups, in_flight_q, waw_war + 1)

                    # Keep shim BD usage within 14 and C/B task queues within 3.
                    while open_groups and (
                        sum(og[2] + og[3] + og[4] for og in open_groups)
                        + cur_a_max
                        + cur_b_max
                        + cur_c_max
                        > max_inflight_bds
                        or any(
                            in_flight_q.get(key, 0) + cnt > max_bc_queued
                            for key, cnt in cur_bc_tasks.items()
                        )
                    ):
                        _drain_prefix(open_groups, in_flight_q, 1)
                    # A stride-2 layer on wide planes can need more A fills in one
                    # step than the shim has descriptors: those go out in awaited
                    # batches, behind the C drains and B fills that let them finish.
                    a_room = max_inflight_bds - cur_b_max - cur_c_max
                    split_a = cur_a_max > a_room
                    if a_room < 1 or any(
                        cnt > queue_depth for cnt in cur_bc_tasks.values()
                    ):
                        raise SystemExit(
                            f"UNSUPPORTED_MODEL: layer {layer_idx} needs more DMA "
                            "transfers in one step than the shim can queue"
                        )

                    tg = TaskGroup()
                    for col, c_walks in c_ops:
                        for c_off, c_sizes, c_strides in c_walks:
                            C_hs[col].drain(
                                ACT,
                                tap=_as_tap(ACT_elems, c_off, c_sizes, c_strides),
                                wait=True,
                                group=tg,
                            )
                    for col, b_walks in b_ops:
                        for b_off, b_sizes, b_strides in b_walks:
                            B_hs[col].fill(
                                W,
                                tap=_as_tap(W_elems, b_off, b_sizes, b_strides),
                                group=tg,
                            )

                    # Wait on any RAW producer only after C/B of this unit are queued.
                    raw_idx = -1
                    for i, og in enumerate(open_groups):
                        if og[1] == layer_idx:
                            continue
                        if any(plan_mod.ranges_overlap(og[7], r) for r in in_ranges):
                            raw_idx = i
                    if raw_idx >= 0:
                        _drain_prefix(open_groups, in_flight_q, raw_idx + 1)

                    batch = a_room if split_a else max(cur_a_max, 1)
                    for first in range(0, cur_a_max, batch):
                        a_tg = TaskGroup() if split_a else tg
                        for i in range(first, min(first + batch, cur_a_max)):
                            # every A shim's i-th fill in one batch: a column
                            # needs both halves of its pair to make progress
                            for col, walks in a_fills:
                                if i < len(walks):
                                    a_off, a_sizes, a_strides = walks[i]
                                    A_hs[col].fill(
                                        src,
                                        tap=_as_tap(src_n, a_off, a_sizes, a_strides),
                                        wait=split_a,
                                        group=a_tg,
                                    )
                        if split_a:
                            a_tg.finish()
                    open_groups.append(
                        (
                            tg,
                            layer_idx,
                            0 if split_a else cur_a_max,
                            cur_b_max,
                            cur_c_max,
                            cur_bc_tasks,
                            in_ranges,
                            out_range,
                        )
                    )
                    for key, cnt in cur_bc_tasks.items():
                        in_flight_q[key] = in_flight_q.get(key, 0) + cnt
            if open_groups:
                _drain_prefix(open_groups, in_flight_q, len(open_groups))

    rt = Runtime(sequence, [A, W, ACT, A_prods, B_prods, C_conses])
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
    p.add_argument("--mask-on", type=int, default=1)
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
            o.dev, n_cols=o.n_aie_cols if o.dev == "npu" else None
        ),
    )


if __name__ == "__main__":
    main()
