"""Strided DDR->DDR copy design (shim -> memtile -> shim) that builds to an xclbin via the standard CLI."""
import argparse
import numpy as np
import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import CompileTime, In, ObjectFifo, Out, Program, Runtime, str_to_dtype
from aie.iron.device import AnyShimTile, from_name
from aie.utils.hostruntime.argparse import add_compile_args
from aie.utils.hostruntime.cli import run_design_cli


@iron.jit
def strided_copy(a_in: In, c_out: Out, *, rows: CompileTime[int], row_elems: CompileTime[int], src_stride: CompileTime[int],
                 src_off: CompileTime[int], dst_stride: CompileTime[int], dst_off: CompileTime[int],
                 src_n: CompileTime[int], dst_n: CompileTime[int]):
    from ml_dtypes import bfloat16
    row_ty = np.ndarray[(row_elems,), np.dtype[bfloat16]]
    of_in = ObjectFifo(row_ty, name="in")
    of_out = of_in.cons().forward(name="out")

    def sequence(a, c, in_h, out_h):
        in_h.fill(a, tap=TensorAccessPattern._raw((src_n,), src_off, (rows, row_elems), (src_stride, 1)))
        out_h.drain(c, tap=TensorAccessPattern._raw((dst_n,), dst_off, (rows, row_elems), (dst_stride, 1)), wait=True)

    rt = Runtime(sequence, [np.ndarray[(src_n,), np.dtype[bfloat16]], np.ndarray[(dst_n,), np.dtype[bfloat16]],
                            of_in.prod(tile=AnyShimTile), of_out.cons(tile=AnyShimTile)])
    return Program(iron.get_current_device(), rt).resolve_program()


def _kw(o):
    from ml_dtypes import bfloat16
    src_n = o.src_off + (o.rows - 1) * o.src_stride + o.row_elems
    dst_n = o.dst_off + (o.rows - 1) * o.dst_stride + o.row_elems
    return dict(a_in=np.ndarray[(src_n,), np.dtype[bfloat16]], c_out=np.ndarray[(dst_n,), np.dtype[bfloat16]], rows=o.rows,
                row_elems=o.row_elems, src_stride=o.src_stride, src_off=o.src_off, dst_stride=o.dst_stride, dst_off=o.dst_off,
                src_n=src_n, dst_n=dst_n)


def main():
    p = argparse.ArgumentParser()
    add_compile_args(p, short_dev=None)
    for nm, d in (("rows", 80), ("row_elems", 5184), ("src_stride", 10368), ("src_off", 5184), ("dst_stride", 5184), ("dst_off", 0)):
        p.add_argument("--" + nm.replace("_", "-"), type=int, default=d)
    o = p.parse_args()
    run_design_cli(strided_copy, o, compile_kwargs=_kw, run_and_verify=lambda _: None, device=lambda o: from_name(o.dev))


if __name__ == "__main__":
    main()
