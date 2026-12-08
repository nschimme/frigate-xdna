import sys, time, numpy as np, pyxrt
xb, ib = sys.argv[1], sys.argv[2]; NRUN = int(sys.argv[3]) if len(sys.argv) > 3 else 60
H, C = 40, 128; Ho = H // 2; Wp_in = H + 2; Wo1 = Ho + 1
PLANE_PIX = 1200
Go = Wo1 + 2; Oo = Go + Wo1; M = 512; PIXo = Oo + M + Wo1 + 8
T = np.load(__import__("os").path.join(__import__("os").path.dirname(__file__), "silu_sigtable.npy"))
tobf = lambda a: ((lambda u: (u + 0x7FFF + ((u >> 16) & 1)) >> 16)(np.ascontiguousarray(a, np.float32).view(np.uint32))).astype(np.uint16)
frombf = lambda u: (u.astype(np.uint32) << 16).view(np.float32)
bfr = lambda a: frombf(tobf(a))
def silu_npu(z):
    z = z.astype(np.float32); cell = (bfr(0.5 * z).view(np.uint32) >> 16).astype(np.int64); return bfr(z * T[cell])
dev = pyxrt.device(0); x = pyxrt.xclbin(xb); dev.register_xclbin(x)
ctx = pyxrt.hw_context(dev, x.get_uuid()); k = pyxrt.kernel(ctx, x.get_kernels()[0].get_name())
ins = np.fromfile(ib, dtype=np.uint8); S = pyxrt.xclBOSyncDirection
bi = pyxrt.bo(dev, ins.nbytes, pyxrt.bo.cacheable, k.group_id(1)); bi.write(ins, 0); bi.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
rng = np.random.default_rng(0)
w = (rng.standard_normal((3, 3, C, C)) / np.sqrt(9 * C)).astype(np.float32); b = (rng.standard_normal(C) * 0.3).astype(np.float32)
K = 9 * C; mat = np.zeros((K + 32, C), np.float32); mat[:K] = w.reshape(K, C); mat[K] = b; blob = tobf(mat).reshape(-1)
ACT_N = 2 * PLANE_PIX * C + PIXo * C
bA = pyxrt.bo(dev, 4096 * 2, pyxrt.bo.host_only, k.group_id(3)); bW = pyxrt.bo(dev, blob.size * 2, pyxrt.bo.host_only, k.group_id(4)); bC = pyxrt.bo(dev, ACT_N * 2, pyxrt.bo.host_only, k.group_id(5))
bW.write(blob.tobytes(), 0); bW.sync(S.XCL_BO_SYNC_BO_TO_DEVICE); bA.write(bytes(4096 * 2), 0); bA.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
def put_planes(img):
    P = np.zeros((H + 2, Wp_in, C), np.float32); P[1:-1, 1:-1] = img          # padded rows -1..H, cols -1..W  (row y -> P[y+1])
    E = np.zeros((PLANE_PIX, C), np.float32); Op = np.zeros((PLANE_PIX, C), np.float32)
    for kk in range(Ho):                                                       # E[k] = data row 2k
        E[kk * Wp_in:(kk + 1) * Wp_in] = P[2 * kk + 1]
    for kp in range(Ho + 1):                                                   # O'[k'] = data row 2k' - 1 (k' = 0: top border row)
        Op[kp * Wp_in:(kp + 1) * Wp_in] = P[2 * kp] if kp > 0 else 0
    bC.write(bytes(ACT_N * 2), 0)
    bC.write(tobf(E).tobytes(), 0); bC.write(tobf(Op).tobytes(), PLANE_PIX * C * 2)
    bC.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
def run():
    r = k(3, bi, ins.nbytes, bA, bW, bC); r.wait(); bC.sync(S.XCL_BO_SYNC_BO_FROM_DEVICE)
    raw = frombf(np.frombuffer(bC.read(ACT_N * 2, 0), dtype=np.uint16))
    return raw[2 * PLANE_PIX * C:].reshape(PIXo, C)
def ref_conv(img):
    Pd = np.zeros((H + 2, H + 2, C)); Pd[1:-1, 1:-1] = img; out = np.zeros((Ho, Ho, C))
    for dy in range(3):
        for dx in range(3):
            out += (Pd[dy:dy + 2 * Ho:2, dx:dx + 2 * Ho:2].reshape(-1, C) @ bfr(w[dy, dx]).astype(np.float64)).reshape(Ho, Ho, C)
    return silu_npu((out + bfr(b).astype(np.float64)).astype(np.float32))
yy, xx = np.meshgrid(np.arange(Ho), np.arange(Ho), indexing="ij"); data_pix = (Oo + yy * Wo1 + xx).reshape(-1)
nd = np.ones(PIXo, bool); nd[data_pix] = False
edge = np.zeros((Ho, Ho), bool); edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
def check(img, out):
    ref = ref_conv(bfr(img)); got = out[data_pix].reshape(Ho, Ho, C)
    e = np.abs(got - ref) / (np.abs(ref).max() + 1e-9)
    return float(e.max()), float(e[edge].max()), float(e[~edge].max()), int(np.count_nonzero(out[nd]))
img0 = (rng.standard_normal((H, H, C)) * 0.7).astype(np.float32)
put_planes(img0); out0 = run(); a, ed, it, nz = check(img0, out0)
print(f"stride-2 3x3 layer 40x40x128 -> 20x20x128 (parity planes, shared-border output): max rel err all data pixels {a:.1e} | edges {ed:.1e} | interior {it:.1e} | NON-ZERO at border/garbage/spill: {nz}")
bad = 0
for _ in range(NRUN):
    put_planes(img0)
    if not np.array_equal(run(), out0): bad += 1
print(f"determinism: {NRUN} runs, mismatches {bad}")
worst = 0.0; wnz = 0
for _ in range(20):
    im = (rng.standard_normal((H, H, C)) * 0.7).astype(np.float32); put_planes(im); r = check(im, run()); worst = max(worst, r[0]); wnz = max(wnz, r[3])
print(f"changing inputs: 20 runs, worst rel err {worst:.1e}, worst non-zero count {wnz}")
t = []
for _ in range(40):
    a_ = time.perf_counter(); r = k(3, bi, ins.nbytes, bA, bW, bC); r.wait(); t.append(time.perf_counter() - a_)
print(f"one stride-2 layer: sync p50 {np.percentile(t,50)*1e6:.0f} us")
