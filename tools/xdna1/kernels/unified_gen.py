#
# Copyright (C) 2024-2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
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

The script has three modes:

* ``--xclbin-path=... --insts-path=...`` — compile the design ahead-of-time
  for ``-M -K -N`` and write artifacts to the given paths (bypasses the JIT
  cache).  Used by ``makefile-common`` so ``test.cpp`` + ``sweep.sh`` can
  drive the design via ``make``.
* ``--dynamic MxKxN ...`` — compile once with dispatch-time shapes and run
  every listed shape on the NPU, verifying each against numpy.
* default — JIT-compile for ``-M -K -N`` + run on the attached NPU + verify
  against numpy.
"""

import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # tools/xdna1 (plan.py)
from plan import geo as plan_geo  # single source of truth for the map geometry
from pathlib import Path
from typing import NamedTuple

import aie.iron as iron
import aie.iron.kernels as kernels
import numpy as np
from aie.helpers.npdtypes import np_ndarray_type_get_dtype, np_ndarray_type_get_shape
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import (
    Buffer,
    CompileTime,
    DispatchTime,
    In,
    InOut,
    ObjectFifo,
    Out,
    Program,
    Runtime,
    TaskGroup,
    Worker,
    WorkerRuntimeBarrier,
    require,
    str_to_dtype,
)
from aie.iron.controlflow import range_
from aie.iron.device import from_name
from aie.utils.benchmark import run_iters
from aie.utils.hostruntime.argparse import add_benchmark_args, add_compile_args
from aie.utils.hostruntime.cli import run_design_cli
from aie.utils.verify import assert_close_with_benchmark


class Tilings(NamedTuple):
    """The A, B and C tilings the runtime sequence fills and drains."""

    A: TensorAccessPattern
    B: TensorAccessPattern
    C: TensorAccessPattern


def tile_matrices(M, K, N, m, k, n, n_aie_cols, b_col_maj, c_col_maj, a_shims=None) -> Tilings:
    """Tile A, B and C for the runtime sequence.

    ``A[i]`` is the i-th row of A tiles, walked ``N // n // n_aie_cols`` times;
    ``B[j]`` is the j-th column of B tiles; ``C[i, j]`` is the C tile at row
    block ``i`` and column ``j``. ``M``, ``K`` and ``N`` may be ints or
    dispatch-time scalars.
    """
    n_aie_rows = 4
    a_shims = a_shims or min(4, n_aie_cols)
    n_A_tiles_per_shim = n_aie_rows // a_shims

    A_tiles = (
        TensorAccessPattern.full((M, K))
        .tile((m * n_A_tiles_per_shim, k))
        .repeat(N // n // n_aie_cols)
        .permute((1, 0, 2, 3, 4))
    )
    if b_col_maj:
        B_tiles = TensorAccessPattern.full((N, K)).tile((n, k))
    else:
        B_tiles = TensorAccessPattern.full((K, N)).tile((k, n)).permute((1, 0, 2, 3))
    if c_col_maj:
        # A row block is n_aie_rows tiles of the transposed (N, M) layout.
        C_tiles = (
            TensorAccessPattern.full((N, M))
            .tile((n, m))
            .split(1, n_aie_rows)
            .permute((1, 0, 2, 3, 4))
        )
    else:
        C_tiles = TensorAccessPattern.full((M, N)).tile((m * n_aie_rows, n))
    return Tilings(A_tiles, B_tiles, C_tiles)


def step_transfers(tilings: Tilings, row, n_aie_cols: int, a_shims=None) -> list:
    """Return the shim transfers of row block ``row``.

    Each transfer is ``(tensor, col, tap)``: the shim column ``col`` fills
    ``"A"`` or ``"B"``, or drains ``"C"``, with the access pattern ``tap``.
    ``row`` may be a dispatch-time scalar.
    """
    n_shim_mem_A = a_shims or min(4, n_aie_cols)
    transfers = []
    for col in range(n_aie_cols):
        transfers.append(("C", col, tilings.C[row, col::n_aie_cols]))
        if col < n_shim_mem_A:
            transfers.append(("A", col, tilings.A[row * n_shim_mem_A + col]))
        transfers.append(("B", col, tilings.B[col::n_aie_cols]))
    return transfers


def _checked(total_elems, offset, sizes, strides, padding=None):
    lo = offset + sum(min(0, (sz - 1) * st) for sz, st in zip(sizes, strides))
    hi = offset + sum(max(0, (sz - 1) * st) for sz, st in zip(sizes, strides))
    assert lo >= 0 and hi < total_elems, f"tap leaves buffer: [{lo}, {hi}] vs {total_elems}"
    return TensorAccessPattern._raw((total_elems,), offset, tuple(sizes), tuple(strides), padding)


def _rebase(tap, total_elems, base):
    """Same walk shifted by ``base`` elements into a flat buffer of ``total_elems`` elements."""
    return _checked(total_elems, tap.offset + base, tap.sizes, tap.strides, getattr(tap, "_padding", None))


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
    """Per-layer table 'kind:H:Cin:N:mode:in_buf:in_base:in_P:in_c0:out_base:out_P:out_c0:w_off' joined by commas.

    kind 't' = 3x3 tap layer (K = 9*Cin), 'p' = 1x1 (K = Cin); maps are square H x H with Wp = H + 2 and the standard guards;
    in_buf 0 = buffer A, 1 = ACT. Nothing about the table reaches the core program: it only shapes the runtime sequence.
    """
    LY = []
    for spec in layers.split(","):
        f = spec.split(":")
        kind = f[0]; H_, Cin_, N_, mode_, inbuf = int(f[1]), int(f[2]), int(f[3]), int(f[4]), int(f[5])
        lay = f[14] if len(f) > 14 else "std"
        Hlev = H_ // 2 if kind == "s" else H_
        g_ = plan_geo(Hlev, lay)
        blk_rows = 4 * m
        hwp_ = Hlev * g_["Wp"]
        M_ = -(-hwp_ // blk_rows) * blk_rows
        LY.append(dict(kind=kind, H=H_, Hlev=Hlev, Cin=Cin_, N=N_, mode=mode_, inbuf=inbuf, ib=int(f[6]), iP=int(f[7]), ic=int(f[8]),
                       ob=int(f[9]), oP=int(f[10]), oc=int(f[11]), wo=int(f[12]), Nreal=(int(f[13]) if len(f) > 13 else N_),
                       ib2=(int(f[15]) if len(f) > 15 else 0), lay=lay, hwp=hwp_, M=M_, Wp_in=H_ + 2, **g_,
                       K=(9 * Cin_ if kind in ("t", "s") else Cin_)))
    L = len(LY)
    n_aie_rows = 4
    n_aie_cores = n_aie_rows * n_aie_cols
    fifo_depth = 2
    n_shim_mem_A = a_shims
    n_A_tiles_per_shim = n_aie_rows // a_shims
    dtype_in = np_ndarray_type_get_dtype(A)
    dtype_out = np_ndarray_type_get_dtype(ACT)
    A_elems0 = int(np.prod(np_ndarray_type_get_shape(A)))
    W_elems = int(np.prod(np_ndarray_type_get_shape(W)))
    ACT_elems = int(np.prod(np_ndarray_type_get_shape(ACT)))
    matmul_kernel = kernels.mm(
        dim_m=m, dim_k=k, dim_n=n, input_dtype=dtype_in, output_dtype=np.float32,
        b_col_maj=False, c_col_maj=False, use_chess=use_chess,
        emulate_bf16_mmul_with_bfp16=emulate_bf16_mmul_with_bfp16, vectorized=True,
    )
    zero_kernel = kernels.zero(m * n, np.float32, use_chess=use_chess)
    from aie.iron.kernels._common import _kernel_source, _make_extern, _runtime_lib_include
    _lut = _kernel_source("common/lut_kernel.cc")
    _acc_ty = np.ndarray[(m * n,), np.dtype[np.float32]]
    _b_ty = np.ndarray[(k * n,), np.dtype[dtype_in]]
    _o_ty = np.ndarray[(m * n,), np.dtype[dtype_out]]
    epi_kernel = _make_extern(
        "mm_bias_silu_bf16", _lut, [_acc_ty, _b_ty, _o_ty] + [np.int32] * 10,
        compile_flags=[f'-DAIE_LUT_KERNEL_SOURCE="{EPI_SRC}"', f"-I{_runtime_lib_include()}", f"-I{_lut.parent.parent}"],
    )
    r, s, t = matmul_kernel.mac_dims
    dims = matmul_kernel.stream_dims
    assert m % r == 0 and k % s == 0 and n % t == 0
    dev = iron.get_current_device()
    assert dev is not None
    for ly in LY:
        assert ly["Cin"] % k == 0 and ly["N"] % (n * n_aie_cols) == 0, ly
        if ly["kind"] in ("t", "s"):
            assert ly["N"] // (n * n_aie_cols) == 1, "3x3 tap layers need a single n-pass (split wider layers into N=128 entries)"
        if ly["kind"] == "s":
            assert ly["lay"] == "shr" and ly["H"] % 2 == 0, "stride-2 layers write a shared-border output and need an even input size"

    A_l2_ty = np.ndarray[(m * k * n_A_tiles_per_shim,), np.dtype[dtype_in]]
    B_l2_ty = np.ndarray[(k * n,), np.dtype[dtype_in]]
    C_l2_ty = np.ndarray[(m * n * n_aie_rows,), np.dtype[dtype_out]]
    A_l1_ty = np.ndarray[(m, k), np.dtype[dtype_in]]
    B_l1_ty = np.ndarray[(k, n), np.dtype[dtype_in]]
    C_l1_ty = np.ndarray[(m, n), np.dtype[dtype_out]]
    rtp_ty = np.ndarray[(9,), np.dtype[np.int32]]

    # Shim -> memtile -> core fifos: A per row, B per column, C per [row][col].
    A_l3l2_fifos: list[ObjectFifo] = []
    A_l2l1_fifos: list[ObjectFifo] = []
    B_l3l2_fifos: list[ObjectFifo] = []
    B_l2l1_fifos: list[ObjectFifo] = []
    C_l1l2_fifos: list[list[ObjectFifo]] = [[] for _ in range(n_aie_rows)]
    C_l2l3_fifos: list[ObjectFifo] = []

    for i in range(n_shim_mem_A):
        a_l3l2 = ObjectFifo(A_l2_ty, name=f"A_L3L2_{i}", depth=fifo_depth)
        A_l3l2_fifos.append(a_l3l2)
        start_row = i * n_A_tiles_per_shim
        stop_row = start_row + n_A_tiles_per_shim
        A_l2l1_fifos.extend(
            a_l3l2.cons().split(
                [m * k * j for j in range(stop_row - start_row)],
                obj_types=[A_l1_ty] * (stop_row - start_row),
                names=[f"A_L2L1_{row}" for row in range(start_row, stop_row)],
                to_stream=[dims.A] * (stop_row - start_row),
            )
        )

    for col in range(n_aie_cols):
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
            C_l1l2_fifos[j].append(c_tmp_fifos[j])

    rtps = [
        [
            Buffer(rtp_ty, name=f"rtp_{row}_{col}", use_write_rtp=True)
            for col in range(n_aie_cols)
        ]
        for row in range(n_aie_rows)
    ]
    accs = [[Buffer(np.ndarray[(m * n,), np.dtype[np.float32]], name=f"acc_{row}_{col}") for col in range(n_aie_cols)] for row in range(n_aie_rows)]
    barriers = [
        [WorkerRuntimeBarrier() for _ in range(n_aie_cols)] for _ in range(n_aie_rows)
    ]

    def make_core(core_row):
        def core_fn(in_a, in_b, out_c, zero, matmul, epi, acc, rtp, barrier):
            # One layer per barrier arm; the worker body repeats forever, so the core code does not depend on how many
            # layers a dispatch covers (segments of any length share one xclbin).
            barrier.wait_for_value(1)
            k_iters = rtp[0]
            n_tiles = rtp[1]
            mode = rtp[2]
            rn = rtp[3]
            wp = rtp[4]
            hwp = rtp[5]
            mk = rtp[6]
            clo = rtp[7]
            chi = rtp[8]
            barrier.release_with_value(1)
            for t in range_(n_tiles):
                zero(acc)
                for _ in range_(k_iters):
                    elem_in_a = in_a.acquire(1)
                    elem_in_b = in_b.acquire(1)
                    matmul(elem_in_a, elem_in_b, acc)
                    in_a.release(1)
                    in_b.release(1)
                bias_tile = in_b.acquire(1)
                elem_out = out_c.acquire(1)
                epi(acc, bias_tile, elem_out, m, mode, t, core_row, rn, wp, hwp, mk, clo, chi)
                in_b.release(1)
                out_c.release(1)

        return core_fn

    workers = Worker.grid(
        n_aie_rows,
        n_aie_cols,
        lambda row, col: Worker(
            make_core(row),
            [
                A_l2l1_fifos[row].cons(),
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

    seg0, seg1 = (int(v) for v in segment.split(":")) if segment else (0, L)

    def sequence(A, W, ACT, A_hs, B_hs, C_hs):
        for l in range(seg0, seg1):
            ly = LY[l]
            Wp_, O_, M_, Cin_, N_ = ly["Wp"], ly["O"], ly["M"], ly["Cin"], ly["N"]
            q0_ = O_ + ly["q0off"]
            R = N_ // (n * n_aie_cols)
            for row in range(n_aie_rows):
                for col in range(n_aie_cols):
                    rtps[row][col][0] = ly["K"] // k
                    rtps[row][col][1] = (M_ // m) * (N_ // n) // n_aie_cores
                    rtps[row][col][2] = ly["mode"]
                    rtps[row][col][3] = R
                    rtps[row][col][4] = Wp_
                    rtps[row][col][5] = ly["hwp"]
                    rtps[row][col][6] = mask_on
                    rtps[row][col][7] = ly["clo"]
                    rtps[row][col][8] = ly["chi"]
                    barriers[row][col].set(1)
            tA = tile_matrices(M_, ly["K"], N_, m, k, n, n_aie_cols, False, False, a_shims)
            tB = tile_matrices(M_, ly["K"] + 32, N_, m, k, n, n_aie_cols, False, False, a_shims)
            tilings = Tilings(tA.A, tB.B, tA.C)
            n_blocks = M_ // m // n_aie_rows
            for row, tg in TaskGroup.pipelined(n_blocks, depth=3):
                for tensor, col, tap in step_transfers(tilings, row, n_aie_cols, a_shims):
                    if tensor == "C":
                        # n-tile of pass j in this column covers channels [(j * cols + col) * n, +n): passes entirely past Nreal are padding
                        jr = sum(1 for j in range(R) if (j * n_aie_cols + col) * n < ly["Nreal"])
                        base_row = ly["ob"] + ly["oP"] * (q0_ + row * n_aie_rows * m) + ly["oc"] + col * n
                        if jr > 0:
                            C_hs[col].drain(ACT, tap=_checked(ACT_elems, base_row, (jr, n_aie_rows * m, n), (n * n_aie_cols, ly["oP"], 1)), wait=True, group=tg)
                        if jr < R:   # pad-only tiles go to a scratch sink so the cores never see backpressure
                            C_hs[col].drain(ACT, tap=_checked(ACT_elems, sink_base, (R - jr, n_aie_rows * m, n), (n_aie_rows * m * n, n, 1)), wait=True, group=tg)
                    elif tensor == "A":
                        blk = row * n_shim_mem_A + col
                        rows_per = m * n_A_tiles_per_shim
                        src, src_n = (A, A_elems0) if ly["inbuf"] == 0 else (ACT, ACT_elems)
                        P_a, base_a, c0_a = ly["iP"], ly["ib"], ly["ic"]
                        if ly["kind"] == "t":
                            for dy in range(3):
                                atap = _checked(src_n, base_a + P_a * (q0_ + (dy - 1) * Wp_ - 1 + blk * rows_per) + c0_a,
                                                (3, Cin_ // k, rows_per, k), (P_a, k, P_a, 1))
                                A_hs[col].fill(src, tap=atap, wait=True, group=tg)
                        elif ly["kind"] == "s":
                            # stride 2 from parity planes: dy = 0 -> O' plane at 2r, dy = 1 -> E plane at 2r, dy = 2 -> O' plane at 2r + Wp_in; 2 pixels per output row
                            for dy in range(3):
                                plane = ly["ib"] if dy == 1 else ly["ib2"]
                                atap = _checked(src_n, plane + P_a * (2 * blk * rows_per + (ly["Wp_in"] if dy == 2 else 0)) + c0_a,
                                                (3, Cin_ // k, rows_per, k), (P_a, k, 2 * P_a, 1))
                                A_hs[col].fill(src, tap=atap, wait=True, group=tg)
                        else:
                            off = base_a + P_a * (q0_ + blk * rows_per) + c0_a
                            sizes, strides = ((R, Cin_ // k, rows_per, k), (0, k, P_a, 1)) if R > 1 else ((Cin_ // k, rows_per, k), (k, P_a, 1))
                            A_hs[col].fill(src, tap=_checked(src_n, off, sizes, strides), wait=True, group=tg)
                    else:
                        B_hs[col].fill(W, tap=_rebase(tap, W_elems, ly["wo"]), wait=True, group=tg)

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
    p.add_argument("-m", type=int, default=128)
    p.add_argument("-k", type=int, default=32)
    p.add_argument("-n", type=int, default=32)
    p.add_argument("--n-aie-cols", type=int, choices=[1, 2, 4], default=4)
    return p


def _compile_kwargs(opts):
    di = str_to_dtype("bf16")
    mk = lambda shape: np.ndarray[shape, np.dtype[di]]
    return dict(A=mk((opts.a_elems,)), W=mk((opts.w_elems,)), ACT=mk((opts.act_elems,)), layers=opts.layers, segment=opts.segment,
                mask_on=opts.mask_on, sink_base=opts.sink_base, m=opts.m, k=opts.k, n=opts.n, n_aie_cols=opts.n_aie_cols)


def main():
    opts = _make_argparser().parse_args()
    run_design_cli(
        unified,
        opts,
        compile_kwargs=_compile_kwargs,
        run_and_verify=lambda o: (_ for _ in ()).throw(SystemExit("use the bench scripts")),
        device=lambda o: from_name(o.dev, n_cols=o.n_aie_cols if o.dev == "npu" else None),
    )


if __name__ == "__main__":
    main()
