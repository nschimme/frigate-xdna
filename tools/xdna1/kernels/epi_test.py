"""Standalone test of the fused bias + SiLU + bf16 epilogue kernel on NPU1."""
import sys
from pathlib import Path
import numpy as np
import aie.iron as iron
from aie.iron import ObjectFifo, Program, Runtime, Worker, In, Out, CompileTime
from aie.iron.kernels._common import _make_extern, _kernel_source, _runtime_lib_include
from ml_dtypes import bfloat16

SRC = Path(__file__).resolve().parent / "aie" / "mm_bias_silu_bf16.cc"


@iron.jit
def epi(acc_in: In, b_in: In, out_c: Out, *, rows: CompileTime[int]):
    acc_ty = np.ndarray[(rows * 32,), np.dtype[np.float32]]
    b_ty = np.ndarray[(32 * 32,), np.dtype[bfloat16]]
    out_ty = np.ndarray[(rows * 32,), np.dtype[bfloat16]]
    lut = _kernel_source("common/lut_kernel.cc")
    flags = [f'-DAIE_LUT_KERNEL_SOURCE="{SRC}"', f"-I{_runtime_lib_include()}", f"-I{lut.parent.parent}"]
    fn = _make_extern("mm_bias_silu_bf16", lut, [acc_ty, b_ty, out_ty, np.int32], compile_flags=flags)
    of_a, of_b, of_o = ObjectFifo(acc_ty, name="a", depth=1), ObjectFifo(b_ty, name="b", depth=1), ObjectFifo(out_ty, name="o", depth=1)

    def core(ca, cb, co, kern):
        a = ca.acquire(1); b = cb.acquire(1); o = co.acquire(1)
        kern(a, b, o, rows)
        ca.release(1); cb.release(1); co.release(1)

    w = Worker(core, [of_a.cons(), of_b.cons(), of_o.prod(), fn])

    def seq(a, b, o, ha, hb, ho):
        ha.fill(a); hb.fill(b); ho.drain(o, wait=True)

    rt = Runtime(seq, [acc_ty, b_ty, out_ty, of_a.prod(), of_b.prod(), of_o.cons()])
    return Program(iron.get_current_device(), rt, workers=[w]).resolve_program()


def bf(a):
    a = np.ascontiguousarray(a, np.float32); u = a.view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).view(np.float32)


if __name__ == "__main__":
    rows = int(sys.argv[1])
    iron.ensure_current_device()
    d = np.load(Path(__file__).resolve().parent.parent / "silu_npu_sweep.npz")
    rng = np.random.default_rng(0)
    pick = rng.choice(d["x"].size, rows * 32, replace=False)
    acc = d["x"][pick].astype(np.float32)             # inputs whose NPU SiLU is known from the example sweep
    ysw = d["y"][pick].astype(np.float32)             # measured NPU SiLU (f32 out of the example kernel)
    btile = np.zeros(1024, np.float32)                # zero bias: the output should be bf16(sweep y)
    a_t = iron.tensor(acc, dtype=np.float32, device="npu")
    b_t = iron.tensor(btile.astype(bfloat16), dtype=bfloat16, device="npu")
    o_t = iron.zeros(rows * 32, dtype=bfloat16, device="npu")
    epi(a_t, b_t, o_t, rows=rows)
    got = o_t.numpy().astype(np.float32)
    exp = bf(ysw)
    err = np.abs(got - exp)
    ulp = np.maximum(np.abs(exp) * 2.0 ** -8, 1e-30)   # half-spacing of bf16 at the expected value
    print(f"rows={rows}, zero bias vs measured NPU SiLU rounded to bf16: max abs {err.max():.5f}; exact bf16 match {(err==0).mean():.4f}; "
          f"within 1 bf16 step {(err <= 2*ulp + 1e-30).mean():.4f}; max abs vs unrounded sweep {np.abs(got-ysw).max():.5f}")
    # now with a bias: the bias row must be applied per column in micro-tile order
    bias = (rng.standard_normal(32)).astype(np.float32)
    bt = np.zeros(1024, np.float32)
    for c in range(32):
        bt[(c // 4) * 32 + (c % 4)] = bias[c]
    p = np.arange(rows * 32); col = ((p // 16) % 8) * 4 + (p % 4)
    x2 = (acc + bf(bias)[col]).astype(np.float32)
    T = np.load(Path(__file__).resolve().parent.parent / "silu_sigtable.npy")
    cell = (bf(0.5 * x2).view(np.uint32) >> 16).astype(np.int64)
    ref2 = bf(x2 * T[cell])
    o2 = iron.zeros(rows * 32, dtype=bfloat16, device="npu")
    epi(a_t, iron.tensor(bt.astype(bfloat16), dtype=bfloat16, device="npu"), o2, rows=rows)
    g2 = o2.numpy().astype(np.float32); ok = np.abs(x2) <= 23.5; e2 = np.abs(g2 - ref2)[ok]
    ul2 = np.maximum(np.abs(ref2[ok]) * 2.0 ** -8, 1e-30)
    print(f"rows={rows}, with bias row in B-tile order vs table model: max abs {e2.max():.5f}; within 1 bf16 step {(e2 <= 2*ul2 + 1e-30).mean():.4f}")
