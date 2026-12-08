"""Strided DDR->DDR copy through a memtile: one FIFO element per row, source and destination row strides."""
import sys
import numpy as np
import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import CompileTime, In, ObjectFifo, Out, Program, Runtime
from aie.iron.device import AnyShimTile
from ml_dtypes import bfloat16


@iron.jit
def strided_copy(a_in: In, c_out: Out, *, rows: CompileTime[int], row_elems: CompileTime[int],
                 src_stride: CompileTime[int], src_off: CompileTime[int],
                 dst_stride: CompileTime[int], dst_off: CompileTime[int]):
    A_n = int(np.prod(a_in.shape)) if hasattr(a_in, "shape") else None
    row_ty = np.ndarray[(row_elems,), np.dtype[bfloat16]]
    of_in = ObjectFifo(row_ty, name="in")
    of_out = of_in.cons().forward(name="out")
    n_a = src_off + (rows - 1) * src_stride + row_elems
    n_c = dst_off + (rows - 1) * dst_stride + row_elems

    def sequence(a, c, in_h, out_h):
        in_h.fill(a, tap=TensorAccessPattern._raw((SRC_N,), src_off, (rows, row_elems), (src_stride, 1)))
        out_h.drain(c, tap=TensorAccessPattern._raw((DST_N,), dst_off, (rows, row_elems), (dst_stride, 1)), wait=True)

    rt = Runtime(sequence, [np.ndarray[(SRC_N,), np.dtype[bfloat16]], np.ndarray[(DST_N,), np.dtype[bfloat16]],
                            of_in.prod(tile=AnyShimTile), of_out.cons(tile=AnyShimTile)])
    return Program(iron.get_current_device(), rt).resolve_program()


def run(name, rows, row_elems, src_stride, src_off, dst_stride, dst_off, src_n, dst_n):
    global SRC_N, DST_N
    SRC_N, DST_N = src_n, dst_n
    import time
    iron.ensure_current_device()
    rng = np.random.default_rng(0)
    a_np = rng.standard_normal(src_n).astype(bfloat16)
    a_t = iron.zeros(src_n, dtype=bfloat16, device="npu"); a_t.numpy_view()[:] = a_np
    c_t = iron.zeros(dst_n, dtype=bfloat16, device="npu")
    kw = dict(rows=rows, row_elems=row_elems, src_stride=src_stride, src_off=src_off, dst_stride=dst_stride, dst_off=dst_off)
    strided_copy(a_t, c_t, **kw)           # compile + first run
    exp = np.zeros(dst_n, dtype=bfloat16)
    for r in range(rows):
        exp[dst_off + r * dst_stride: dst_off + r * dst_stride + row_elems] = a_np[src_off + r * src_stride: src_off + r * src_stride + row_elems]
    ok = np.array_equal(c_t.numpy().astype(np.float32), exp.astype(np.float32))
    from aie.utils.benchmark import run_iters
    bench = run_iters(strided_copy, a_t, c_t, warmup=10, iters=100, **kw)
    mb = rows * row_elems * 2 / 1e6
    print(f"{name}: {rows} rows x {row_elems} elems ({mb:.2f} MB), correct={ok}")
    print("   ", bench.dispatch, "|", bench.dispatch_overhead, "|", bench.npu)


if __name__ == "__main__":
    # (a) layer 1 input parity split: map (H=160, Wp=162, C=32), E plane = data rows 0,2,... -> 80 rows of Wp*C elements
    Wp, C, H = 162, 32, 160
    run("E-plane split (160x162x32 -> 80 rows)", H // 2, Wp * C, 2 * Wp * C, Wp * C, Wp * C, 0, (H + 2) * Wp * C, (H // 2) * Wp * C)
    # (b) layer 1 output re-layout: shared border (Wo+1) -> std (Wo+2): Ho=80 rows of Wo*C=80*64 elems
    Ho, Wo, C2 = 80, 80, 64
    run("re-layout (80x80x64, stride 81->82 px)", Ho, Wo * C2, (Wo + 1) * C2, 0, (Wo + 2) * C2, (Wo + 2 + 1) * C2, Ho * (Wo + 1) * C2, (Ho + 2) * (Wo + 2) * C2 + 4096)
