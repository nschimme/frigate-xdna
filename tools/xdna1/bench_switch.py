import sys, time, gc, numpy as np, pyxrt
G_xb, G_ib, C_xb, C_ib = sys.argv[1:5]
H, Cc, M = 40, 128, 2048
Wp = H + 2; PIX = (Wp + 2) + (H + 2) * Wp + 3 * Wp + M + 8; REG = PIX * Cc; K = 9 * Cc; L = 2
dev = pyxrt.device(0); S = pyxrt.xclBOSyncDirection
xg = pyxrt.xclbin(G_xb); xc = pyxrt.xclbin(C_xb); dev.register_xclbin(xg); dev.register_xclbin(xc)
ins_g = np.fromfile(G_ib, dtype=np.uint8); ins_c = np.fromfile(C_ib, dtype=np.uint8)
def mkctx(x, ins):
    t0 = time.perf_counter(); c = pyxrt.hw_context(dev, x.get_uuid()); k = pyxrt.kernel(c, x.get_kernels()[0].get_name()); t1 = time.perf_counter()
    bi = pyxrt.bo(dev, ins.nbytes, pyxrt.bo.cacheable, k.group_id(1)); bi.write(ins, 0); bi.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
    return c, k, bi, (t1 - t0)
rng = np.random.default_rng(0)
def bo(k, gid, nbytes, fill):
    b = pyxrt.bo(dev, nbytes, pyxrt.bo.host_only, k.group_id(gid)); b.write(rng.integers(0, 255, nbytes, dtype=np.uint8).tobytes() if fill else bytes(nbytes), 0); b.sync(S.XCL_BO_SYNC_BO_TO_DEVICE); return b
def run_g(k, bi):
    a, w, c = bo(k, 3, REG * 2, True), bo(k, 4, 2 * (K + 32) * Cc * 2, True), bo(k, 5, L * REG * 2, False)
    t0 = time.perf_counter(); r = k(3, bi, ins_g.nbytes, a, w, c); r.wait(); return time.perf_counter() - t0
def run_c(k, bi):
    s, d = bo(k, 3, (5184 * 80 * 2 + 5184) * 2, True), bo(k, 4, 80 * 5184 * 2, False)
    t0 = time.perf_counter(); r = k(3, bi, ins_c.nbytes, s, d); r.wait(); return time.perf_counter() - t0
cg = ck = None
res = {"to_C": [], "to_G": [], "g_first": [], "c_first": []}
for it in range(12):
    # switch to the copy design: drop the GEMM context first (no free columns for both)
    cg = None; gc.collect()
    c, k, bi, tcreate = mkctx(xc, ins_c); tr = run_c(k, bi); res["to_C"].append(tcreate); res["c_first"].append(tr)
    c = k = bi = None; gc.collect()
    c, k, bi, tcreate = mkctx(xg, ins_g); tr = run_g(k, bi); res["to_G"].append(tcreate); res["g_first"].append(tr); cg = (c, k, bi)
    c = k = bi = None
med = lambda v: np.median(v[2:]) * 1e3
print(f"hw_context+kernel creation after the other design was dropped: GEMM xclbin {med(res['to_G']):.1f} ms, copy xclbin {med(res['to_C']):.1f} ms")
print(f"first dispatch after a switch: GEMM {med(res['g_first']):.2f} ms, copy {med(res['c_first']):.2f} ms (steady-state GEMM segment ~1.3 ms, copy ~0.38 ms)")
print(f"=> per frame with {2*10} switches: ~{(med(res['to_G']) + med(res['to_C'])) * 10:.0f} ms of context creation alone")
