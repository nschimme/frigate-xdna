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
import sys
from pathlib import Path

import aie.iron as iron
import aie.iron.kernels as kernels
import numpy as np
from aie.helpers.npdtypes import np_ndarray_type_get_dtype, np_ndarray_type_get_shape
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
    WorkerRuntimeBarrier,
    str_to_dtype,
)
from aie.iron.controlflow import range_
from aie.iron.device import from_name
from aie.utils.hostruntime.argparse import add_compile_args
from aie.utils.hostruntime.cli import run_design_cli

# tools/xdna1 (plan.py, plan_model.py)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import plan as plan_mod  # noqa: E402
import plan_model as plan_model_mod  # noqa: E402


def _as_tap(total_elems, offset, sizes, strides):
    from aie.helpers.taplib import TensorAccessPattern

    lo, hi = plan_mod.walk_bounds(offset, sizes, strides)
    assert (
        lo >= 0 and hi < total_elems
    ), f"tap leaves buffer: [{lo}, {hi}] vs {total_elems}"
    return TensorAccessPattern._raw(
        (total_elems,), offset, tuple(sizes), tuple(strides), None
    )


EPI_SRC = Path(__file__).resolve().parent / "aie" / "mm_bias_silu_bf16.cc"


@iron.jit
def unified(
    A: In,
    W: In,
    ACT: InOut,
    *,
    layers: CompileTime[str],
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
    L = len(SP)
    n_aie_rows = 4
    fifo_depth = 2
    dtype_in = np_ndarray_type_get_dtype(A)
    dtype_out = np_ndarray_type_get_dtype(ACT)
    A_elems0 = int(np.prod(np_ndarray_type_get_shape(A)))
    W_elems = int(np.prod(np_ndarray_type_get_shape(W)))
    ACT_elems = int(np.prod(np_ndarray_type_get_shape(ACT)))
    matmul_kernel = kernels.mm(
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
    zero_kernel = kernels.zero(m * n, np.float32, use_chess=use_chess)
    from aie.iron.kernels._common import (
        _kernel_source,
        _make_extern,
        _runtime_lib_include,
    )

    _lut = _kernel_source("common/lut_kernel.cc")
    _acc_ty = np.ndarray[(m * n,), np.dtype[np.float32]]
    _b_ty = np.ndarray[(k * n,), np.dtype[dtype_in]]
    _o_ty = np.ndarray[(m * n,), np.dtype[dtype_out]]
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
    r, s, t = matmul_kernel.mac_dims
    dims = matmul_kernel.stream_dims
    assert m % r == 0 and k % s == 0 and n % t == 0
    dev = iron.get_current_device()
    assert dev is not None
    for sp in SP:
        assert sp.Cin % k == 0 and sp.N % n == 0, sp
        if sp.kind in ("t", "s"):
            assert sp.N // n <= n_aie_cols, (
                "3x3 layers need at most one n-pass per column (split at N=128)"
            )
        errs = plan_mod.check_layer(sp, m, A_elems0, W_elems, ACT_elems, n_aie_cols)
        assert not errs, (sp.to_str(), errs[:3])

    A_l2_ty = np.ndarray[(m * k * n_aie_rows,), np.dtype[dtype_in]]
    B_l2_ty = np.ndarray[(k * n,), np.dtype[dtype_in]]
    C_l2_ty = np.ndarray[(m * n * n_aie_rows,), np.dtype[dtype_out]]
    A_l1_ty = np.ndarray[(m, k), np.dtype[dtype_in]]
    B_l1_ty = np.ndarray[(k, n), np.dtype[dtype_in]]
    C_l1_ty = np.ndarray[(m, n), np.dtype[dtype_out]]
    rtp_ty = np.ndarray[(11,), np.dtype[np.int32]]

    # 4x1 per-column independent FIFOs: A[col]->split(rows), B[col], join(rows)->C[col].
    A_l3l2_fifos: list[ObjectFifo] = []
    A_l2l1_fifos: list[list[ObjectFifo]] = [[] for _ in range(n_aie_rows)]
    B_l3l2_fifos: list[ObjectFifo] = []
    B_l2l1_fifos: list[ObjectFifo] = []
    C_l1l2_fifos: list[list[ObjectFifo]] = [[] for _ in range(n_aie_rows)]
    C_l2l3_fifos: list[ObjectFifo] = []

    for col in range(n_aie_cols):
        a_l3l2 = ObjectFifo(A_l2_ty, name=f"A_L3L2_{col}", depth=fifo_depth)
        A_l3l2_fifos.append(a_l3l2)
        a_tmp_fifos = a_l3l2.cons().split(
            [m * k * i for i in range(n_aie_rows)],
            obj_types=[A_l1_ty] * n_aie_rows,
            names=[f"A_L2L1_{col}_{row}" for row in range(n_aie_rows)],
            to_stream=[dims.A] * n_aie_rows,
        )
        b_l3l2 = ObjectFifo(B_l2_ty, name=f"B_L3L2_{col}", depth=fifo_depth)
        B_l3l2_fifos.append(b_l3l2)
        B_l2l1_fifos.append(
            b_l3l2.cons().forward(
                obj_type=B_l1_ty, name=f"B_L2L1_{col}", to_stream=dims.B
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
            depths=[fifo_depth] * n_aie_rows,
        )
        for j in range(n_aie_rows):
            A_l2l1_fifos[j].append(a_tmp_fifos[j])
            C_l1l2_fifos[j].append(c_tmp_fifos[j])

    rtps = [
        [
            Buffer(rtp_ty, name=f"rtp_{row}_{col}", use_write_rtp=True)
            for col in range(n_aie_cols)
        ]
        for row in range(n_aie_rows)
    ]
    accs = [
        [
            Buffer(
                np.ndarray[(m * n,), np.dtype[np.float32]],
                name=f"acc_{row}_{col}",
            )
            for col in range(n_aie_cols)
        ]
        for row in range(n_aie_rows)
    ]
    barriers = [
        [WorkerRuntimeBarrier() for _ in range(n_aie_cols)]
        for _ in range(n_aie_rows)
    ]

    def core_fn(in_a, in_b, out_c, zero, matmul, epi, acc, rtp, barrier):
        # One layer per barrier arm; the worker body repeats forever, so the core
        # code does not depend on how many layers a dispatch covers.
        barrier.wait_for_value(1)
        k_iters = rtp[0]
        my_m_blks = rtp[1]
        rn_col = rtp[2]
        mode = rtp[3]
        r_start = rtp[4]
        r_step = rtp[5]
        wp = rtp[6]
        hwp = rtp[7]
        mk = rtp[8]
        clo = rtp[9]
        chi = rtp[10]
        barrier.release_with_value(1)
        for mb_idx in range_(my_m_blks):
            for _ in range_(rn_col):
                zero(acc)
                for _ in range_(k_iters):
                    elem_in_a = in_a.acquire(1)
                    elem_in_b = in_b.acquire(1)
                    matmul(elem_in_a, elem_in_b, acc)
                    in_a.release(1)
                    in_b.release(1)
                bias_tile = in_b.acquire(1)
                elem_out = out_c.acquire(1)
                epi(
                    acc, bias_tile, elem_out, m, mode, mb_idx,
                    r_start, r_step, wp, hwp, mk, clo, chi,
                )
                in_b.release(1)
                out_c.release(1)

    workers = Worker.grid(
        n_aie_rows,
        n_aie_cols,
        lambda row, col: Worker(
            core_fn,
            [
                A_l2l1_fifos[row][col].cons(),
                B_l2l1_fifos[col].cons(),
                C_l1l2_fifos[row][col].prod(),
                zero_kernel,
                matmul_kernel,
                epi_kernel,
                accs[row][col],
                rtps[row][col],
                barriers[row][col],
            ],
            stack_size=0xD00,
        ),
    )
    flat_workers = [w for row in workers for w in row]

    A_prods = [f.prod() for f in A_l3l2_fifos]
    B_prods = [f.prod() for f in B_l3l2_fifos]
    C_conses = [f.cons() for f in C_l2l3_fifos]

    seg0, seg1 = (int(v) for v in segment.split(":")) if segment else (0, L)

    def sequence(A, W, ACT, A_hs, B_hs, C_hs):
        for layer_idx in range(seg0, seg1):
            sp = SP[layer_idx]
            Lg = plan_mod.layer_geo(sp, m)
            g, n_groups, sched = plan_mod.col_schedule(sp, m, n, n_aie_cols)
            for row in range(n_aie_rows):
                for col in range(n_aie_cols):
                    gr, _lc, rn_col, my_m_blks = sched[col]
                    rtps[row][col][0] = sp.K // k
                    rtps[row][col][1] = my_m_blks
                    rtps[row][col][2] = rn_col
                    rtps[row][col][3] = sp.mode
                    rtps[row][col][4] = (gr * n_aie_rows + row) * m
                    rtps[row][col][5] = n_groups * n_aie_rows * m
                    rtps[row][col][6] = Lg["Wp"]
                    rtps[row][col][7] = Lg["hwp"]
                    rtps[row][col][8] = mask_on
                    rtps[row][col][9] = Lg["clo"]
                    rtps[row][col][10] = Lg["chi"]
                    barriers[row][col].set(1)
            n_steps = max((c[3] for c in sched), default=0)
            src, src_n = (A, A_elems0) if sp.in_buf == 0 else (ACT, ACT_elems)
            for step, tg in TaskGroup.pipelined(n_steps, depth=3):
                for col in range(n_aie_cols):
                    gr, lc, rn_col, my_m_blks = sched[col]
                    if step >= my_m_blks:
                        continue
                    mb = gr + step * n_groups
                    c_off, c_sizes, c_strides = plan_mod.c_walk_col(
                        sp, m, mb, lc, g, rn_col, n
                    )
                    C_hs[col].drain(
                        ACT,
                        tap=_as_tap(ACT_elems, c_off, c_sizes, c_strides),
                        wait=True,
                        group=tg,
                    )
                    for a_off, a_sizes, a_strides in plan_mod.a_walks(
                        sp, m, mb, n_aie_rows * m, rn_col
                    ):
                        A_hs[col].fill(
                            src,
                            tap=_as_tap(src_n, a_off, a_sizes, a_strides),
                            wait=True,
                            group=tg,
                        )
                    b_off, b_sizes, b_strides = plan_mod.b_walk(
                        sp, lc, g, rn_col, k, n
                    )
                    B_hs[col].fill(
                        W,
                        tap=_as_tap(W_elems, b_off, b_sizes, b_strides),
                        wait=True,
                        group=tg,
                    )

    rt = Runtime(sequence, [A, W, ACT, A_prods, B_prods, C_conses])
    return Program(dev, rt, workers=flat_workers).resolve_program()


def _make_argparser():
    p = argparse.ArgumentParser(prog="unified table-driven epilogue-core generator")
    add_compile_args(p, short_dev=None)
    p.add_argument("--layers", type=str, required=True)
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
