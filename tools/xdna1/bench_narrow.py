import sys, time, numpy as np, pyxrt
xb, ib = sys.argv[1], sys.argv[2]; NRUN = int(sys.argv[3]) if len(sys.argv) > 3 else 100
H = 40; C = 128; NR = 48; CP = 64; M = 2048; L = 2
Wp = H + 2; G = Wp + 2; O = G + Wp + 1; PIX = G + (H + 2) * Wp + 3 * Wp + M + 8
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
w0 = (rng.standard_normal((3, 3, C, NR)) / np.sqrt(9 * C)).astype(np.float32); b0 = (rng.standard_normal(NR) * 0.3).astype(np.float32)
w1 = (rng.standard_normal((3, 3, NR, C)) / np.sqrt(9 * NR)).astype(np.float32); b1 = (rng.standard_normal(C) * 0.3).astype(np.float32)
def blob_layer(w, b, cin_store, n_store):          # (9*cin_store + 32) x n_store, zero rows/cols for padded channels
    K = 9 * cin_store; mat = np.zeros((K + 32, n_store), np.float32)
    for dy in range(3):
        for dx in range(3):
            mat[(dy * 3 + dx) * cin_store:(dy * 3 + dx) * cin_store + w.shape[2], :w.shape[3]] = w[dy, dx]
    mat[K, :len(b)] = b
    return tobf(mat).reshape(-1)
blob = np.concatenate([blob_layer(w0, b0, 128, 128), blob_layer(w1, b1, CP, 128)])
R0, R1 = PIX * CP, PIX * C; SINK = R0 + R1; ACT_N = SINK + 512 * 32
bA = pyxrt.bo(dev, PIX * 128 * 2, pyxrt.bo.host_only, k.group_id(3)); bW = pyxrt.bo(dev, blob.size * 2, pyxrt.bo.host_only, k.group_id(4)); bC = pyxrt.bo(dev, ACT_N * 2, pyxrt.bo.host_only, k.group_id(5))
bW.write(blob.tobytes(), 0); bW.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
yy, xx = np.meshgrid(np.arange(H), np.arange(H), indexing="ij"); data_pix = (O + yy * Wp + xx).reshape(-1)
def put_input(img):
    m = np.zeros((PIX, 128), np.float32); m[data_pix] = img.reshape(-1, 128)
    bA.write(tobf(m).tobytes(), 0); bA.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
def run():
    bC.write(bytes(ACT_N * 2), 0); bC.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
    r = k(3, bi, ins.nbytes, bA, bW, bC); r.wait(); bC.sync(S.XCL_BO_SYNC_BO_FROM_DEVICE)
    raw = frombf(np.frombuffer(bC.read(ACT_N * 2, 0), dtype=np.uint16))
    return raw[:R0].reshape(PIX, CP), raw[R0:R0 + R1].reshape(PIX, C), raw[SINK:]
def conv3(img, w, b):
    cin = w.shape[2]; P = np.zeros((H + 2, H + 2, cin)); P[1:-1, 1:-1] = img
    out = np.zeros((H, H, w.shape[3]))
    for dy in range(3):
        for dx in range(3):
            out += (P[dy:dy + H, dx:dx + H].reshape(-1, cin) @ bfr(w[dy, dx]).astype(np.float64)).reshape(H, H, -1)
    return out + bfr(b).astype(np.float64)
edge = np.zeros((H, H), bool); edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
nd = np.ones(PIX, bool); nd[data_pix] = False
def check(img, out):
    r0, r1, sink = out
    prev = bfr(img); res = []
    ref0 = silu_npu(conv3(prev, w0, b0).astype(np.float32)); got0 = r0[data_pix][:, :NR].reshape(H, H, NR)
    e0 = np.abs(got0 - ref0) / (np.abs(ref0).max() + 1e-9)
    pad_nz = int(np.count_nonzero(r0[:, NR:])) + int(np.count_nonzero(r0[nd][:, :NR]))
    ref1 = silu_npu(conv3(got0, w1, b1).astype(np.float32)); got1 = r1[data_pix].reshape(H, H, C)
    e1 = np.abs(got1 - ref1) / (np.abs(ref1).max() + 1e-9); nz1 = int(np.count_nonzero(r1[nd]))
    return (float(e0.max()), float(e0[edge].max()), pad_nz), (float(e1.max()), float(e1[edge].max()), nz1)
img0 = (rng.standard_normal((H, H, 128)) * 0.7).astype(np.float32); put_input(img0)
out = run(); (a0, ed0, nz0), (a1, ed1, nz1) = check(img0, out)
print(f"layer 0 (N_real=48, pitch 64): max rel err {a0:.1e} (edges {ed0:.1e}); NON-ZERO in pad channels 48..63 and border/spill: {nz0}")
print(f"layer 1 (reads 64 stored channels, 3x3): max rel err {a1:.1e} (edges {ed1:.1e}); NON-ZERO at border/spill: {nz1}")
first = [o.copy() for o in out[:2]]; bad = 0
for _ in range(NRUN):
    o = run()
    if not (np.array_equal(o[0], first[0]) and np.array_equal(o[1], first[1])): bad += 1
print(f"determinism: {NRUN} runs, mismatches {bad}")
worst = 0.0; wnz = 0
for _ in range(20):
    im = (rng.standard_normal((H, H, 128)) * 0.7).astype(np.float32); put_input(im)
    (x0, _, n0), (x1, _, n1) = check(im, run()); worst = max(worst, x0, x1); wnz = max(wnz, n0, n1)
print(f"changing inputs: 20 runs, worst rel err {worst:.1e}, worst non-zero count {wnz}")
put_input(img0); t = []
for _ in range(40):
    a = time.perf_counter(); r = k(3, bi, ins.nbytes, bA, bW, bC); r.wait(); t.append(time.perf_counter() - a)
print(f"2 layers (48-channel producer + 3x3 consumer): sync p50 {np.percentile(t,50)*1e6:.0f} us")
