import sys, time, numpy as np, pyxrt
xb, ib = sys.argv[1], sys.argv[2]; H, W, Cin, Cout, M = map(int, sys.argv[3:8]); NRUN = int(sys.argv[8]) if len(sys.argv) > 8 else 200
Wp = W + 2; Hp = H + 2; K = 9 * Cin
A_elems = Cin * (1 + Hp * Wp + (M - H * Wp + 2))     # lead guard 1 pixel, map, trail guard
dev = pyxrt.device(0); x = pyxrt.xclbin(xb); dev.register_xclbin(x)
ctx = pyxrt.hw_context(dev, x.get_uuid()); k = pyxrt.kernel(ctx, x.get_kernels()[0].get_name())
ins = np.fromfile(ib, dtype=np.uint8); S = pyxrt.xclBOSyncDirection
bi = pyxrt.bo(dev, ins.nbytes, pyxrt.bo.cacheable, k.group_id(1)); bi.write(ins, 0); bi.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
tobf = lambda a: (a.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
frombf = lambda u: (u.astype(np.uint32) << 16).view(np.float32)
rng = np.random.default_rng(0)
img = rng.standard_normal((H, W, Cin)).astype(np.float32) * 0.5
w = rng.standard_normal((3, 3, Cin, Cout)).astype(np.float32) * (1 / np.sqrt(9 * Cin))
P = np.zeros((Hp, Wp, Cin), np.float32); P[1:H+1, 1:W+1] = img
flat = np.zeros(A_elems, np.uint16); flat[Cin:Cin + Hp * Wp * Cin] = tobf(P).reshape(-1)
Wk = tobf(w.reshape(K, Cout))
IN_e, OUT_e = M * K, M * Cout   # table generator: ACT = max(M*K) + max(M*N) elements (output region after the input region)
szA, szW = A_elems * 2, K * Cout * 2; szC = (IN_e + OUT_e) * 4 if sys.argv[9:] == ["f32"] else (IN_e + OUT_e) * 2
osz = 4 if sys.argv[9:] == ["f32"] else 2
bA = pyxrt.bo(dev, szA, pyxrt.bo.host_only, k.group_id(3)); bW = pyxrt.bo(dev, szW, pyxrt.bo.host_only, k.group_id(4)); bC = pyxrt.bo(dev, szC, pyxrt.bo.host_only, k.group_id(5))
bA.write(flat.tobytes(), 0); bA.sync(S.XCL_BO_SYNC_BO_TO_DEVICE); bW.write(Wk.tobytes(), 0); bW.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
bC.write(bytes(szC), 0); bC.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
def run():
    r = k(3, bi, ins.nbytes, bA, bW, bC); r.wait()
run(); bC.sync(S.XCL_BO_SYNC_BO_FROM_DEVICE)
raw = bC.read(szC, 0)[IN_e * osz:]
C = (np.frombuffer(raw, dtype=np.float32) if osz == 4 else frombf(np.frombuffer(raw, dtype=np.uint16)))[:M * Cout].reshape(M, Cout)
# reference: 3x3 conv of the bf16-rounded input/weights, float64
imgq = frombf(tobf(img)).astype(np.float64); wq = frombf(tobf(w)).astype(np.float64)
Pq = np.zeros((Hp, Wp, Cin)); Pq[1:H+1, 1:W+1] = imgq
ref = np.zeros((H, W, Cout))
for dy in range(3):
    for dx in range(3):
        ref += Pq[dy:dy+H, dx:dx+W].reshape(-1, Cin).dot(wq[dy, dx]).reshape(H, W, Cout)
got = np.stack([C[y*Wp + 1: y*Wp + 1 + W] for y in range(H)])      # output pixel (y, x) is at r = y*Wp + x + 1
err = np.abs(got - ref); rel = err.max() / np.abs(ref).max()
edge = np.zeros((H, W), bool); edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
print(f"all {H*W} valid pixels: max rel err {rel:.2e}; image-edge pixels only: {err[edge].max()/np.abs(ref).max():.2e}; interior only: {err[~edge].max()/np.abs(ref).max():.2e}")
for _ in range(10): run()
t = []; c = []
for _ in range(NRUN):
    c0 = time.process_time(); a = time.perf_counter(); run(); t.append(time.perf_counter() - a); c.append(time.process_time() - c0)
t = np.array(t) * 1e6
print(f"3x3 conv {H}x{W}x{Cin}->{Cout} (K={K}, M_pad={M}): sync p50 {np.percentile(t,50):.1f} us (p95 {np.percentile(t,95):.1f}); insts {ins.nbytes} B; CPU {np.median(c)*1e6:.0f} us; {2*M*K*Cout/np.percentile(t,50)*1e-6:.3f} TOPS (padded)")
