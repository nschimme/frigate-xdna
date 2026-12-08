import sys, time, numpy as np, pyxrt
G_xb, G_ib, C_xb, C_ib = sys.argv[1:5]
H, Cc, M = 40, 128, 2048                       # the 3x3 pair's geometry (buffer sizes)
Wp = H + 2; PIX = (Wp + 2) + (H + 2) * Wp + 3 * Wp + M + 8; REG = PIX * Cc; K = 9 * Cc; L = 2
dev = pyxrt.device(0); S = pyxrt.xclBOSyncDirection
def ctx(xb, ib):
    x = pyxrt.xclbin(xb); dev.register_xclbin(x); c = pyxrt.hw_context(dev, x.get_uuid()); k = pyxrt.kernel(c, x.get_kernels()[0].get_name())
    ins = np.fromfile(ib, dtype=np.uint8); bi = pyxrt.bo(dev, ins.nbytes, pyxrt.bo.cacheable, k.group_id(1)); bi.write(ins, 0); bi.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
    return c, k, bi, ins.nbytes
gc, gk, gbi, gn = ctx(G_xb, G_ib); cc, ck, cbi, cn = ctx(C_xb, C_ib)
rng = np.random.default_rng(0)
mk = lambda k_, gid, nbytes, fill=True: (lambda b: (b.write(rng.integers(0, 255, nbytes, dtype=np.uint8).tobytes(), 0) if fill else b.write(bytes(nbytes), 0), b.sync(S.XCL_BO_SYNC_BO_TO_DEVICE), b)[2])(pyxrt.bo(dev, nbytes, pyxrt.bo.host_only, k_.group_id(gid)))
gA, gW, gC = mk(gk, 3, REG * 2), mk(gk, 4, 2 * (K + 32) * Cc * 2), mk(gk, 5, L * REG * 2, False)
cs, cd = mk(ck, 3, (5184 * 80 * 2 + 5184) * 2), mk(ck, 4, 80 * 5184 * 2, False)
def G():
    r = gk(3, gbi, gn, gA, gW, gC); r.wait()
def C():
    r = ck(3, cbi, cn, cs, cd); r.wait()
for _ in range(5): G(); C()
def timed(fn, n):
    t = []; cp = []
    for _ in range(n):
        c0 = time.process_time(); a = time.perf_counter(); fn(); t.append(time.perf_counter() - a); cp.append(time.process_time() - c0)
    return np.median(t) * 1e3, np.median(cp) * 1e6
NSEG, NCOPY = 11, 10
tg, _ = timed(G, 200); tc, _ = timed(C, 200)
def sep():                       # same work, no context switches: all GEMM segments, then all copies
    for _ in range(NSEG): G()
    for _ in range(NCOPY): C()
def alt():                       # frame pattern: G C G C ... G
    for i in range(NCOPY): G(); C()
    G()
tsep, csep = timed(sep, 20); talt, calt = timed(alt, 20)
print(f"one GEMM segment (2 tap layers) {tg:.3f} ms; one copy dispatch {tc:.3f} ms")
print(f"{NSEG} GEMM + {NCOPY} copy dispatches, no context switching : {tsep:.2f} ms wall, {csep:.0f} us process CPU")
print(f"{NSEG} GEMM + {NCOPY} copy dispatches, alternating contexts : {talt:.2f} ms wall, {calt:.0f} us process CPU")
sw = 2 * NCOPY
print(f"=> context-switch cost ~ {(talt - tsep) / sw * 1e3:.0f} us per switch over {sw} switches; CPU per dispatch {calt / (NSEG + NCOPY):.0f} us; "
      f"total dispatch CPU per frame {calt / 1e3:.2f} ms ({100 * calt * 1e-6 / (talt * 1e-3):.1f}% of the frame's wall time)")
