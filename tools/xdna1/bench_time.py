import sys, time, numpy as np, pyxrt
xb, ib, A_E, W_E, C_E = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
dev = pyxrt.device(0); S = pyxrt.xclBOSyncDirection
x = pyxrt.xclbin(xb); dev.register_xclbin(x); ctx = pyxrt.hw_context(dev, x.get_uuid()); k = pyxrt.kernel(ctx, x.get_kernels()[0].get_name())
ins = np.fromfile(ib, dtype=np.uint8); bi = pyxrt.bo(dev, ins.nbytes, pyxrt.bo.cacheable, k.group_id(1)); bi.write(ins, 0); bi.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
rng = np.random.default_rng(0)
def bo(gid, n, fill):
    b = pyxrt.bo(dev, n, pyxrt.bo.host_only, k.group_id(gid)); b.write((rng.standard_normal(n // 2) * 0.05).astype(np.float32).view(np.uint32).__rshift__(16).astype(np.uint16).tobytes() if fill else bytes(n), 0); b.sync(S.XCL_BO_SYNC_BO_TO_DEVICE); return b
bA, bW, bC = bo(3, A_E * 2, True), bo(4, W_E * 2, True), bo(5, C_E * 2, False)
for _ in range(10): r = k(3, bi, ins.nbytes, bA, bW, bC); r.wait()
t = []
for _ in range(60):
    a = time.perf_counter(); r = k(3, bi, ins.nbytes, bA, bW, bC); r.wait(); t.append(time.perf_counter() - a)
print(f"sync p50 {np.percentile(t,50)*1e6:.0f} us (p95 {np.percentile(t,95)*1e6:.0f}), insts {ins.nbytes} B")
