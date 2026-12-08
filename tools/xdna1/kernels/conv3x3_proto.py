#
# Copyright (C) 2024-2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Modified for frigate-xdna (XDNA1 backend, tools/xdna1): derived from the mlir-aie
# programming example matrix_multiplication/whole_array. The changes (shapes, table-driven
# layers, fused epilogue, address walks, segmentation) are recorded in this
# repository's git history. Licence text: licenses/Apache-2.0-with-LLVM-exception.txt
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


def tile_matrices(M, K, N, m, k, n, n_aie_cols, b_col_maj, c_col_maj) -> Tilings:
    """Tile A, B and C for the runtime sequence.

    ``A[i]`` is the i-th row of A tiles, walked ``N // n // n_aie_cols`` times;
    ``B[j]`` is the j-th column of B tiles; ``C[i, j]`` is the C tile at row
    block ``i`` and column ``j``. ``M``, ``K`` and ``N`` may be ints or
    dispatch-time scalars.
    """
    n_aie_rows = 4
    n_A_tiles_per_shim = max(1, n_aie_rows // n_aie_cols)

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


def step_transfers(tilings: Tilings, row, n_aie_cols: int) -> list:
    """Return the shim transfers of row block ``row``.

    Each transfer is ``(tensor, col, tap)``: the shim column ``col`` fills
    ``"A"`` or ``"B"``, or drains ``"C"``, with the access pattern ``tap``.
    ``row`` may be a dispatch-time scalar.
    """
    n_shim_mem_A = min(4, n_aie_cols)
    transfers = []
    for col in range(n_aie_cols):
        transfers.append(("C", col, tilings.C[row, col::n_aie_cols]))
        if col < n_shim_mem_A:
            transfers.append(("A", col, tilings.A[row * n_shim_mem_A + col]))
        transfers.append(("B", col, tilings.B[col::n_aie_cols]))
    return transfers


def _checked(total_elems, offset, sizes, strides, padding=None):
    """Build a flat-buffer tap, refusing any walk that leaves [0, total_elems)."""
    lo = offset + sum(min(0, (sz - 1) * st) for sz, st in zip(sizes, strides))
    hi = offset + sum(max(0, (sz - 1) * st) for sz, st in zip(sizes, strides))
    assert lo >= 0 and hi < total_elems, f"tap leaves buffer: [{lo}, {hi}] vs {total_elems}"
    return TensorAccessPattern._raw((total_elems,), offset, tuple(sizes), tuple(strides), padding)


def _rebase(tap, total_elems, base):
    """Same walk shifted by ``base`` elements into a flat buffer of ``total_elems`` elements."""
    return _checked(total_elems, tap.offset + base, tap.sizes, tap.strides, getattr(tap, "_padding", None))


@iron.jit
def whole_array_table(
    A: In,
    W: In,
    ACT: InOut,
    *,
    table: CompileTime[str],
    m: CompileTime[int],
    k: CompileTime[int],
    n: CompileTime[int],
    n_aie_cols: CompileTime[int],
    wait_ab: CompileTime[int] = 1,
    emulate_bf16_mmul_with_bfp16: CompileTime[bool] = False,
    use_chess: CompileTime[bool] = False,
):
    """L chained GEMMs C_l = C_{l-1} @ W_l in ONE dispatch with a fixed buffer set (A, W, ACT).

    ``ns`` is the comma-separated list of output widths N_l (K_0 = K, K_l = N_{l-1}). W holds the
    weight matrices back to back (K_l x N_l, row-major); ACT holds the layer outputs back to back
    (M x N_l); the last layer's output is the last region of ACT.
    """
    rows_ = [tuple(int(v) for v in r.split(":")) for r in table.split(",")]
    Ms, Ks, Ns = [r[0] for r in rows_], [r[1] for r in rows_], [r[2] for r in rows_]
    taps = [(r[3], r[4], r[5]) if len(r) >= 6 else None for r in rows_]  # (H, Wp, Cin) -> 3x3 tap walk
    A_elems0 = int(rows_[0][6]) if len(rows_[0]) >= 7 else Ms[0] * Ks[0]
    L = len(Ns)
    n_aie_rows = 4
    n_aie_cores = n_aie_rows * n_aie_cols
    fifo_depth = 2
    n_shim_mem_A = min(n_aie_rows, n_aie_cols)
    n_A_tiles_per_shim = max(1, n_aie_rows // n_aie_cols)
    dtype_in = np_ndarray_type_get_dtype(A)
    dtype_out = np_ndarray_type_get_dtype(ACT)
    matmul_kernel = kernels.mm(
        dim_m=m, dim_k=k, dim_n=n, input_dtype=dtype_in, output_dtype=dtype_out,
        b_col_maj=False, c_col_maj=False, use_chess=use_chess,
        emulate_bf16_mmul_with_bfp16=emulate_bf16_mmul_with_bfp16, vectorized=True,
    )
    zero_kernel = kernels.zero(m * n, dtype_out, use_chess=use_chess)
    r, s, t = matmul_kernel.mac_dims
    dims = matmul_kernel.stream_dims
    assert m % r == 0 and k % s == 0 and n % t == 0
    dev = iron.get_current_device()
    assert dev is not None
    w_off = [sum(Ks[j] * Ns[j] for j in range(l)) for l in range(L)]
    W_elems = sum(Ks[j] * Ns[j] for j in range(L))
    A0_elems = A_elems0
    IN_elems = max(Ms[l] * Ks[l] for l in range(L))   # ACT[0:IN_elems]: input scratch for layers >= 1
    OUT_elems = max(Ms[l] * Ns[l] for l in range(L))  # ACT[IN_elems:]: every layer's output
    ACT_elems = IN_elems + OUT_elems
    for l in range(L):
        assert Ks[l] % k == 0 and Ns[l] % (n * n_aie_cols) == 0, (l, Ks[l], Ns[l])
        assert Ms[l] % (m * n_aie_rows) == 0, (l, Ms[l])

    A_l2_ty = np.ndarray[(m * k * n_A_tiles_per_shim,), np.dtype[dtype_in]]
    B_l2_ty = np.ndarray[(k * n,), np.dtype[dtype_in]]
    C_l2_ty = np.ndarray[(m * n * n_aie_rows,), np.dtype[dtype_out]]
    A_l1_ty = np.ndarray[(m, k), np.dtype[dtype_in]]
    B_l1_ty = np.ndarray[(k, n), np.dtype[dtype_in]]
    C_l1_ty = np.ndarray[(m, n), np.dtype[dtype_out]]
    rtp_ty = np.ndarray[(2,), np.dtype[np.int32]]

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
    barriers = [
        [WorkerRuntimeBarrier() for _ in range(n_aie_cols)] for _ in range(n_aie_rows)
    ]

    def core_fn(in_a, in_b, out_c, zero, matmul, rtp, barrier):
        # A real loop over layers keeps program memory independent of L: the runtime sequence
        # rewrites rtp[0:2] and re-arms the barrier before each layer.
        for _ in range_(L):
            barrier.wait_for_value(1)
            k_iters = rtp[0]
            n_tiles = rtp[1]
            barrier.release_with_value(1)
            for _ in range_(n_tiles):
                elem_out = out_c.acquire(1)
                zero(elem_out)
                for _ in range_(k_iters):
                    elem_in_a = in_a.acquire(1)
                    elem_in_b = in_b.acquire(1)
                    matmul(elem_in_a, elem_in_b, elem_out)
                    in_a.release(1)
                    in_b.release(1)
                out_c.release(1)

    workers = Worker.grid(
        n_aie_rows,
        n_aie_cols,
        lambda row, col: Worker(
            core_fn,
            [
                A_l2l1_fifos[row].cons(),
                B_l2l1_fifos[col].cons(),
                C_l1l2_fifos[row][col].prod(),
                zero_kernel,
                matmul_kernel,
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

    def sequence(A, W, ACT, A_hs, B_hs, C_hs):
        for l in range(L):
            for row in range(n_aie_rows):
                for col in range(n_aie_cols):
                    rtps[row][col][0] = Ks[l] // k
                    rtps[row][col][1] = (Ms[l] // m) * (Ns[l] // n) // n_aie_cores
                    barriers[row][col].set(1)
            tilings = tile_matrices(Ms[l], Ks[l], Ns[l], m, k, n, n_aie_cols, False, False)
            n_blocks = Ms[l] // m // n_aie_rows
            for row, tg in TaskGroup.pipelined(n_blocks, depth=(3 if (l == 0 and taps[0] is not None) else 4)):
                for tensor, col, tap in step_transfers(tilings, row, n_aie_cols):
                    if tensor == "C":
                        C_hs[col].drain(ACT, tap=_rebase(tap, ACT_elems, IN_elems), wait=True, group=tg)
                    elif tensor == "A":
                        if l == 0 and taps[0] is not None:
                            _, Wp_, Cin_ = taps[0]
                            blk = row * n_shim_mem_A + col  # row block of m output pixels
                            for dy in range(3):  # one fill per dy slab: 3*Cin contiguous elements per pixel
                                A_hs[col].fill(
                                    A,
                                    tap=_checked(A0_elems, Cin_ * (blk * m + dy * Wp_), (3 * Cin_ // k, m, k), (k, Cin_, 1)),
                                    wait=True, group=tg,
                                )
                        elif l == 0:
                            A_hs[col].fill(A, tap=tap, wait=True, group=tg)
                        else:
                            A_hs[col].fill(ACT, tap=_rebase(tap, ACT_elems, 0), wait=True, group=tg)
                    else:
                        B_hs[col].fill(W, tap=_rebase(tap, W_elems, w_off[l]), wait=True, group=tg)

    rt = Runtime(sequence, [A, W, ACT, A_prods, B_prods, C_conses])
    return Program(dev, rt, workers=flat_workers).resolve_program()


def _make_argparser():
    p = argparse.ArgumentParser(prog="table-driven chained GEMM")
    add_compile_args(p, short_dev=None)
    p.add_argument("--table", type=str, required=True, help="M:K:N,M:K:N,... per layer")
    p.add_argument("-m", type=int, default=64)
    p.add_argument("-k", type=int, default=32)
    p.add_argument("-n", type=int, default=32)
    p.add_argument("--n-aie-cols", type=int, choices=[1, 2, 4], default=4)
    return p


def _compile_kwargs(opts):
    rows_ = [tuple(int(v) for v in r.split(":")) for r in opts.table.split(",")]
    di = str_to_dtype("bf16")
    mk = lambda shape: np.ndarray[shape, np.dtype[di]]
    in_e = max(r[0] * r[1] for r in rows_)
    out_e = max(r[0] * r[2] for r in rows_)
    return dict(
        A=mk((int(rows_[0][6]),)) if len(rows_[0]) >= 7 else mk((rows_[0][0], rows_[0][1])),
        W=mk((sum(r[1] * r[2] for r in rows_),)),
        ACT=mk((in_e + out_e,)),
        table=opts.table, m=opts.m, k=opts.k, n=opts.n, n_aie_cols=opts.n_aie_cols,
    )


def main():
    opts = _make_argparser().parse_args()
    run_design_cli(
        whole_array_table,
        opts,
        compile_kwargs=_compile_kwargs,
        run_and_verify=lambda o: (_ for _ in ()).throw(SystemExit("use bench_chainN.py")),
        device=lambda o: from_name(o.dev, n_cols=o.n_aie_cols if o.dev == "npu" else None),
    )


if __name__ == "__main__":
    main()
