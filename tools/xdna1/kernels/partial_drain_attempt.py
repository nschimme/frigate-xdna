"""Partial-tile narrowing on the memtile MM2S side: m x 32 bf16 tiles in, first 16 columns of each row out."""
import numpy as np
import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import In, ObjectFifo, Out, Program, Runtime
from aie.iron.device import AnyShimTile
from ml_dtypes import bfloat16

m, n, keep, T = 64, 32, 16, 12     # 12 tiles of 64x32 in, 64x16 out per tile


@iron.jit
def narrow(a_in: In, c_out: Out):
    in_ty = np.ndarray[(m * n,), np.dtype[bfloat16]]
    out_ty = np.ndarray[(m * keep,), np.dtype[bfloat16]]
    of_in = ObjectFifo(in_ty, name="in")
    of_out = of_in.cons().forward(obj_type=out_ty, to_stream=TensorAccessPattern._raw((m * n,), 0, (m, keep), (n, 1)), name="out")

    def sequence(a, c, in_h, out_h):
        in_h.fill(a)
        out_h.drain(c, wait=True)

    rt = Runtime(sequence, [np.ndarray[(T * m * n,), np.dtype[bfloat16]], np.ndarray[(T * m * keep,), np.dtype[bfloat16]],
                            of_in.prod(tile=AnyShimTile), of_out.cons(tile=AnyShimTile)])
    return Program(iron.get_current_device(), rt).resolve_program()


iron.ensure_current_device()
rng = np.random.default_rng(1)
a_np = rng.standard_normal((T, m, n)).astype(bfloat16)
a_t = iron.zeros(T * m * n, dtype=bfloat16, device="npu"); a_t.numpy_view()[:] = a_np.reshape(-1)
c_t = iron.zeros(T * m * keep, dtype=bfloat16, device="npu")
narrow(a_t, c_t)
exp = a_np[:, :, :keep].reshape(-1)
got = c_t.numpy()
print("narrowed memtile drain correct:", np.array_equal(got.astype(np.float32), exp.astype(np.float32)), "| tiles", T, "| out elems", got.size)
