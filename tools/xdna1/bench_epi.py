import sys, time, numpy as np, pyxrt
xb, ib = sys.argv[1], sys.argv[2]; M, K = int(sys.argv[3]), int(sys.argv[4]); Ns = [int(x) for x in sys.argv[5].split(",")]
NRUN = int(sys.argv[6]) if len(sys.argv) > 6 else 50
import os
COPY = [int(v) for v in os.environ['COPY'].split(',')] if os.environ.get('COPY') else None
MODES = [int(v) for v in sys.argv[7].split(',')] if len(sys.argv) > 7 else None
L = len(Ns); Ks = [K] + Ns[:-1]
MODES = MODES or [1] * L
T = np.load(__import__("os").path.join(__import__("os").path.dirname(__file__), "silu_sigtable.npy"))
dev = pyxrt.device(0); x = pyxrt.xclbin(xb); dev.register_xclbin(x)
ctx = pyxrt.hw_context(dev, x.get_uuid()); k = pyxrt.kernel(ctx, x.get_kernels()[0].get_name())
ins = np.fromfile(ib, dtype=np.uint8); S = pyxrt.xclBOSyncDirection
bi = pyxrt.bo(dev, ins.nbytes, pyxrt.bo.cacheable, k.group_id(1)); bi.write(ins, 0); bi.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
tobf = lambda a: (np.ascontiguousarray(a, np.float32).view(np.uint32) + 0x7FFF + ((np.ascontiguousarray(a, np.float32).view(np.uint32) >> 16) & 1) >> 16).astype(np.uint16)
frombf = lambda u: (u.astype(np.uint32) << 16).view(np.float32)
bfr = lambda a: frombf(tobf(a))
rng = np.random.default_rng(0)
Ws = [rng.standard_normal((Ks[l], Ns[l])).astype(np.float32) / np.sqrt(Ks[l]) for l in range(L)]
Bs = [(rng.standard_normal(Ns[l]) * 0.5).astype(np.float32) for l in range(L)]
blob = []
for l in range(L):
    mat = np.zeros((Ks[l] + 32, Ns[l]), np.float32); mat[:Ks[l]] = Ws[l]; mat[Ks[l]] = Bs[l]   # row K = bias, rows K+1..K+31 = 0
    blob.append(tobf(mat).reshape(-1))
blob = np.concatenate(blob)
szA, szW, szC = M * K * 2, blob.size * 2, sum(M * n for n in Ns) * 2
bA = pyxrt.bo(dev, szA, pyxrt.bo.host_only, k.group_id(3)); bW = pyxrt.bo(dev, szW, pyxrt.bo.host_only, k.group_id(4)); bC = pyxrt.bo(dev, szC, pyxrt.bo.host_only, k.group_id(5))
EXTRA = []
if COPY:
    cr, ce = COPY
    Xsrc = rng.standard_normal(2 * cr * ce).astype(np.float32)
    bX = pyxrt.bo(dev, 2 * cr * ce * 2, pyxrt.bo.host_only, k.group_id(6)); bY = pyxrt.bo(dev, cr * ce * 2, pyxrt.bo.host_only, k.group_id(7))
    bX.write(tobf(Xsrc).tobytes(), 0); bX.sync(S.XCL_BO_SYNC_BO_TO_DEVICE); bY.write(bytes(cr * ce * 2), 0); bY.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
    EXTRA = [bX, bY]
bW.write(blob.tobytes(), 0); bW.sync(S.XCL_BO_SYNC_BO_TO_DEVICE); bC.write(bytes(szC), 0); bC.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
A0 = (rng.standard_normal((M, K)) * 0.7).astype(np.float32)
bA.write(tobf(A0).tobytes(), 0); bA.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
r = k(3, bi, ins.nbytes, bA, bW, bC, *EXTRA); r.wait()
bC.sync(S.XCL_BO_SYNC_BO_FROM_DEVICE); raw = np.frombuffer(bC.read(szC, 0), dtype=np.uint16)
def silu_npu(z):
    z = bfr(z) if False else z.astype(np.float32)
    cell = (bfr(0.5 * z).view(np.uint32) >> 16).astype(np.int64)
    return bfr(z * T[cell])
prev = bfr(A0); off = 0; worst = []
for l in range(L):
    dev_out = frombf(raw[off:off + M * Ns[l]]).reshape(M, Ns[l]); off += M * Ns[l]
    z = prev.astype(np.float64) @ bfr(Ws[l]).astype(np.float64) + bfr(Bs[l]).astype(np.float64)
    ref = silu_npu(z.astype(np.float32)) if MODES[l] else bfr(z.astype(np.float32))
    e = np.abs(dev_out - ref); worst.append((float(e.max() / (np.abs(ref).max() + 1e-9)), float(e.mean()), float((e <= 2 * np.maximum(np.abs(ref) * 2.0 ** -8, 1e-3)).mean())))
    prev = dev_out
if COPY:
    bY.sync(S.XCL_BO_SYNC_BO_FROM_DEVICE)
    got = np.frombuffer(bY.read(cr * ce * 2, 0), dtype=np.uint16).reshape(cr, ce)
    want = tobf(Xsrc).reshape(2 * cr, ce)[::2]
    print("in-dispatch strided copy (every other row of", 2 * cr, "rows) correct:", bool(np.array_equal(got, want)))
print("per layer: max rel err (to max |ref|) / mean abs err / frac within ~1 bf16 step (+1e-3):", " | ".join(f"{a:.1e} / {b:.1e} / {c:.3f}" for a, b, c in worst))
t = []
for _ in range(NRUN):
    a = time.perf_counter(); r = k(3, bi, ins.nbytes, bA, bW, bC, *EXTRA); r.wait(); t.append(time.perf_counter() - a)
print(f"L={L} chain with fused bias+SiLU epilogue: sync p50 {np.percentile(t,50)*1e6:.0f} us = {np.percentile(t,50)*1e6/L:.0f} us/layer; insts {ins.nbytes} B")

# repeated-run checks: bitwise determinism with fixed inputs, then changing inputs verified layer by layer
bad = 0
first = raw.copy()
for i in range(NRUN * 6):
    r = k(3, bi, ins.nbytes, bA, bW, bC, *EXTRA); r.wait()
    if i % 5 == 0:
        bC.sync(S.XCL_BO_SYNC_BO_FROM_DEVICE)
        if not np.array_equal(np.frombuffer(bC.read(szC, 0), dtype=np.uint16), first): bad += 1
print(f"determinism: {NRUN*6} runs (readback every 5th): mismatches {bad}")
worst = 0.0
for it in range(30):
    A1 = (rng.standard_normal((M, K)) * 0.7).astype(np.float32)
    bA.write(tobf(A1).tobytes(), 0); bA.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
    r = k(3, bi, ins.nbytes, bA, bW, bC, *EXTRA); r.wait(); bC.sync(S.XCL_BO_SYNC_BO_FROM_DEVICE)
    rw = np.frombuffer(bC.read(szC, 0), dtype=np.uint16); prev = bfr(A1); off = 0
    for l in range(L):
        d_out = frombf(rw[off:off + M * Ns[l]]).reshape(M, Ns[l]); off += M * Ns[l]
        z = prev.astype(np.float64) @ bfr(Ws[l]).astype(np.float64) + bfr(Bs[l]).astype(np.float64)
        ref = silu_npu(z.astype(np.float32)) if MODES[l] else bfr(z.astype(np.float32))
        worst = max(worst, float(np.abs(d_out - ref).max() / (np.abs(ref).max() + 1e-9))); prev = d_out
print(f"changing inputs: 30 runs, worst per-layer rel err {worst:.1e}")
