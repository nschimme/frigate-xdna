import sys, time, numpy as np, pyxrt
xb, ib, M, K, N, din, dout = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:6]), sys.argv[6], sys.argv[7]
isz = {"bf16": 2, "i8": 1, "i16": 2}[din]; osz = {"f32": 4, "i32": 4, "bf16": 2}[dout]
dev = pyxrt.device(0); x = pyxrt.xclbin(xb); dev.register_xclbin(x)
ctx = pyxrt.hw_context(dev, x.get_uuid()); k = pyxrt.kernel(ctx, x.get_kernels()[0].get_name())
ins = np.fromfile(ib, dtype=np.uint8)
bi = pyxrt.bo(dev, ins.nbytes, pyxrt.bo.cacheable, k.group_id(1)); bi.write(ins, 0)
S = pyxrt.xclBOSyncDirection
bi.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
rng = np.random.default_rng(0)
if din == "bf16":
    A = rng.standard_normal((M, K)).astype(np.float32); B = rng.standard_normal((K, N)).astype(np.float32)
    bf = lambda a: (a.view(np.uint32) & 0xFFFF0000).view(np.float32)  # truncate to bf16 grid for reference
    ab = (bf(A).view(np.uint32) >> 16).astype(np.uint16); bb = (bf(B).view(np.uint32) >> 16).astype(np.uint16)
    ref = bf(A) @ bf(B)
else:
    A = rng.integers(-8, 8, (M, K)).astype(np.int8); B = rng.integers(-8, 8, (K, N)).astype(np.int8)
    ab, bb = A, B; ref = A.astype(np.int32) @ B.astype(np.int32)
bA = pyxrt.bo(dev, M*K*isz, pyxrt.bo.host_only, k.group_id(3)); bB = pyxrt.bo(dev, K*N*isz, pyxrt.bo.host_only, k.group_id(4))
bC = pyxrt.bo(dev, M*N*osz, pyxrt.bo.host_only, k.group_id(5))
bA.write(ab.tobytes(), 0); bB.write(bb.tobytes(), 0); bA.sync(S.XCL_BO_SYNC_BO_TO_DEVICE); bB.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
def run():
    r = k(3, bi, ins.nbytes, bA, bB, bC); r.wait()
for _ in range(10): run()
t = []
for _ in range(100):
    a = time.perf_counter(); run(); t.append(time.perf_counter()-a)
t = np.array(t); p50 = np.percentile(t, 50)
bC.sync(S.XCL_BO_SYNC_BO_FROM_DEVICE)
raw = bC.read(M*N*osz, 0)
if dout == "bf16":
    c = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(M, N)
else:
    c = np.frombuffer(raw, dtype=np.float32 if dout == "f32" else np.int32).reshape(M, N)
err = np.abs(c - ref).max() / (np.abs(ref).max() + 1e-9)
print(f"{din}->{dout} {M}x{K}x{N}: p50={p50*1e6:8.1f} us  {2*M*K*N/p50/1e12:6.3f} TOPS (incl. dispatch)  max rel err vs ref {err:.2e}")

# queued burst: 140 back-to-back dispatches, one wait at the end (approximates per-layer cost when chained)
def burst(K):
    c0 = time.process_time(); a = time.perf_counter()
    rs = [k(3, bi, ins.nbytes, bA, bB, bC) for _ in range(K)]
    for r in rs: r.wait()
    return (time.perf_counter()-a)/K, (time.process_time()-c0)/K
bs = [burst(140) for _ in range(5)]
print(f"    queued x140: {np.median([b[0] for b in bs])*1e6:8.1f} us/run  ({2*M*K*N/np.median([b[0] for b in bs])/1e12:5.3f} TOPS), process CPU {np.median([b[1] for b in bs])*1e6:6.1f} us/run")
