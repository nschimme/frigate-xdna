import sys, time, numpy as np, pyxrt
xb, ib = sys.argv[1:3]
H, C = 40, 128; M = 2048; Wp = H + 2; PIX = (Wp + 2) + (H + 2) * Wp + 3 * Wp + M + 8; REG = PIX * C; K = 9 * C; L = 2
dev = pyxrt.device(0); S = pyxrt.xclBOSyncDirection
x = pyxrt.xclbin(xb); dev.register_xclbin(x); ctxh = pyxrt.hw_context(dev, x.get_uuid()); k = pyxrt.kernel(ctxh, x.get_kernels()[0].get_name())
ins = np.fromfile(ib, dtype=np.uint8); bi = pyxrt.bo(dev, ins.nbytes, pyxrt.bo.cacheable, k.group_id(1)); bi.write(ins, 0); bi.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
rng = np.random.default_rng(0)
def bo(gid, n, fill):
    b = pyxrt.bo(dev, n, pyxrt.bo.host_only, k.group_id(gid)); b.write(rng.integers(0, 255, n, dtype=np.uint8).tobytes() if fill else bytes(n), 0); b.sync(S.XCL_BO_SYNC_BO_TO_DEVICE); return b
bA, bW, bC = bo(3, REG * 2, True), bo(4, L * (K + 32) * C * 2, True), bo(5, L * REG * 2, False)
def G():
    r = k(3, bi, ins.nbytes, bA, bW, bC); r.wait()
# 1. cost of sync itself
for name, d in (("FROM_DEVICE", S.XCL_BO_SYNC_BO_FROM_DEVICE), ("TO_DEVICE", S.XCL_BO_SYNC_BO_TO_DEVICE)):
    for n in (64, 4096, 65536, 1_660_000):
        t = []
        for _ in range(300):
            a = time.perf_counter(); bC.sync(d, n, 0); t.append(time.perf_counter() - a)
        print(f"sync {name:11s} {n:>8d} B: median {np.median(t)*1e6:7.1f} us")
# 2. device -> host: is the mapped view stale without sync?
mp = np.frombuffer(bC.map(), dtype=np.uint16)
stale = 0; N = 60
for i in range(N):
    A_new = rng.integers(0, 255, REG * 2, dtype=np.uint8)
    bA.write(A_new.tobytes(), 0); bA.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
    _ = mp[:REG].sum()                                  # touch the mapped region so any cache lines are warm
    G()
    nosync = mp[:REG].copy()                            # read the device-written data through the map WITHOUT sync
    bC.sync(S.XCL_BO_SYNC_BO_FROM_DEVICE)
    synced = np.frombuffer(bC.read(REG * 2, 0), dtype=np.uint16)
    if not np.array_equal(nosync, synced): stale += 1
print(f"device->host without sync: {stale}/{N} runs read stale data")
# 3. host -> device: does the device see map writes without sync?
bad = 0
for i in range(N):
    A_new = rng.integers(0, 255, REG * 2, dtype=np.uint8)
    bA.write(A_new.tobytes(), 0); bA.sync(S.XCL_BO_SYNC_BO_TO_DEVICE); G(); bC.sync(S.XCL_BO_SYNC_BO_FROM_DEVICE); ref = np.frombuffer(bC.read(REG * 2, 0), dtype=np.uint16).copy()
    ma = np.frombuffer(bA.map(), dtype=np.uint8)
    ma[:] = A_new                                       # rewrite the same input through the map, no sync
    G(); bC.sync(S.XCL_BO_SYNC_BO_FROM_DEVICE); out = np.frombuffer(bC.read(REG * 2, 0), dtype=np.uint16)
    if not np.array_equal(out, ref): bad += 1
    # and a different input written only through the map (no sync) must change the output
    B_new = rng.integers(0, 255, REG * 2, dtype=np.uint8); ma[:] = B_new; G(); bC.sync(S.XCL_BO_SYNC_BO_FROM_DEVICE); out2 = np.frombuffer(bC.read(REG * 2, 0), dtype=np.uint16).copy()
    bA.write(B_new.tobytes(), 0); bA.sync(S.XCL_BO_SYNC_BO_TO_DEVICE); G(); bC.sync(S.XCL_BO_SYNC_BO_FROM_DEVICE); ref2 = np.frombuffer(bC.read(REG * 2, 0), dtype=np.uint16)
    if not np.array_equal(out2, ref2): bad += 1
print(f"host->device without sync (writes through the map only): {bad} mismatching outputs out of {2*N} checks")
