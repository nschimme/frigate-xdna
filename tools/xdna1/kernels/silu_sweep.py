import sys
sys.path.insert(0, "/work/mlir-aie/programming_examples/ml/mm_activation_epilogue")
import numpy as np
import aie.iron as iron
from mm_activation_epilogue import mm_activation_epilogue

iron.ensure_current_device()
SIZE = 2 * 1024 * 64   # multiple of tile_size * n_cores = 2048
# every bf16 value in [-24, 24] (as f32), plus f32 values between neighbours and a fine grid
bits = np.arange(0x0000, 0x10000, dtype=np.uint32) << 16
allbf = bits.view(np.float32)
allbf = allbf[np.isfinite(allbf) & (np.abs(allbf) <= 24.0)]
rng = np.random.default_rng(0)
between = (allbf + rng.uniform(0, 1, allbf.size).astype(np.float32) * np.abs(allbf) * 2.0 ** -8).astype(np.float32)
grid = np.linspace(-24, 24, 20001, dtype=np.float32)
x = np.unique(np.concatenate([allbf, between, grid]))
print("distinct inputs:", x.size)
pad = (-x.size) % SIZE
xs = np.concatenate([x, np.zeros(pad, np.float32)]) if pad else x
outs = []
for i in range(0, xs.size, SIZE):
    a_np = xs[i:i + SIZE].copy()
    a_t = iron.tensor(a_np, dtype=np.float32, device="npu")
    id_t, silu_t, gelu_t, relu_t = (iron.zeros_like(a_t) for _ in range(4))
    mm_activation_epilogue(a_t, id_t, silu_t, gelu_t, relu_t, size=SIZE, n_cores=2)
    outs.append(silu_t.numpy().copy())
y = np.concatenate(outs)[: x.size]
np.savez("/work/silu/silu_npu.npz", x=x, y=y)
ref = x.astype(np.float64) / (1 + np.exp(-x.astype(np.float64)))
err = np.abs(y - ref)
print(f"NPU SiLU vs exact: max abs err {err.max():.4f} at x={x[err.argmax()]:.3f}; mean {err.mean():.5f}")
for lo, hi in ((-24, -8), (-8, -2), (-2, 2), (2, 8), (8, 24)):
    m = (x >= lo) & (x < hi)
    rel = err[m] / (np.abs(ref[m]) + 1e-3)
    print(f"  x in [{lo:3d},{hi:3d}): max abs {err[m].max():.4f}  max rel(+1e-3) {rel.max():.3f}  mean abs {err[m].mean():.5f}")
