import sys, time, numpy as np, pyxrt
G_xb, G_ib = sys.argv[1:3]
H, Cc, M = 40, 128, 2048
Wp = H + 2; PIX = (Wp + 2) + (H + 2) * Wp + 3 * Wp + M + 8; REG = PIX * Cc; K = 9 * Cc; L = 2
dev = pyxrt.device(0); S = pyxrt.xclBOSyncDirection
x = pyxrt.xclbin(G_xb); dev.register_xclbin(x); c = pyxrt.hw_context(dev, x.get_uuid()); k = pyxrt.kernel(c, x.get_kernels()[0].get_name())
ins = np.fromfile(G_ib, dtype=np.uint8); bi = pyxrt.bo(dev, ins.nbytes, pyxrt.bo.cacheable, k.group_id(1)); bi.write(ins, 0); bi.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
rng = np.random.default_rng(0)
def bo(gid, nbytes, fill):
    b = pyxrt.bo(dev, nbytes, pyxrt.bo.host_only, k.group_id(gid)); b.write(rng.integers(0, 255, nbytes, dtype=np.uint8).tobytes() if fill else bytes(nbytes), 0); b.sync(S.XCL_BO_SYNC_BO_TO_DEVICE); return b
bA, bW, bC = bo(3, REG * 2, True), bo(4, 2 * (K + 32) * Cc * 2, True), bo(5, L * REG * 2, False)
def G():
    r = k(3, bi, ins.nbytes, bA, bW, bC); r.wait()
for _ in range(10): G()
mp = None
try:
    mp = np.frombuffer(bC.map(), dtype=np.uint16)
    print("bo.map() works: mapped", mp.size * 2, "bytes")
except Exception as e:
    print("bo.map() not usable:", str(e)[:120])
# strided copies equivalent to the layer-1 plane split and re-layout: 80 rows x 5184 elems (0.83 MB) from every other row, and 80 rows x 5120 with pitch 81 -> 82 pixels (x64 ch)
src = mp[: 2 * 80 * 5184 + 5184]; dst = mp[REG: REG + 80 * 5184]
srcv = src[5184: 5184 + 2 * 80 * 5184].reshape(80, 2, 5184)[:, 0, :]
dstv = dst.reshape(80, 5184)
def copy_planes():
    dstv[:] = srcv                                     # strided rows -> contiguous rows
def copy_relayout():
    a = mp[: 80 * 81 * 64].reshape(80, 81 * 64)[:, : 80 * 64]; b = mp[REG + 50000: REG + 50000 + 82 * 80 * 64].reshape(80, 82 * 64)[:, : 80 * 64]
    b[:] = a
def tm(fn, n=200):
    t = []; cp = []
    for _ in range(n):
        c0 = time.process_time(); a = time.perf_counter(); fn(); t.append(time.perf_counter() - a); cp.append(time.process_time() - c0)
    return np.median(t) * 1e3, np.median(cp) * 1e3
tp, _ = tm(copy_planes); tr, _ = tm(copy_relayout)
print(f"host strided copy of 0.83 MB through the mapped buffer: plane split {tp:.3f} ms, re-layout {tr:.3f} ms  (~{0.83/tp:.1f} GB/s)")
NSEG, NCOPY = 11, 10
def sync_range(b, off, n, d): b.sync(d, n, off)
def frame_plain():
    for _ in range(NSEG): G()
def frame_with_copies():
    for i in range(NSEG):
        G()
        if i < NCOPY:
            bC.sync(S.XCL_BO_SYNC_BO_FROM_DEVICE, 2 * 80 * 5184 * 2, 0)       # device -> host visibility for the source rows
            (copy_planes if i % 2 == 0 else copy_relayout)()
            bC.sync(S.XCL_BO_SYNC_BO_TO_DEVICE, 80 * 5184 * 2, REG * 2)        # host -> device for the written rows
tg, cg = tm(frame_plain, 30); tc, cc_ = tm(frame_with_copies, 30)
print(f"{NSEG} same-context GEMM segments back to back: {tg:.2f} ms wall, {cg * 1e3:.0f} us CPU")
print(f"{NSEG} segments with {NCOPY} host strided copies between them: {tc:.2f} ms wall, {cc_ * 1e3:.0f} us CPU => copies add {tc - tg:.2f} ms wall and {(cc_ - cg):.2f} ms CPU per frame")
