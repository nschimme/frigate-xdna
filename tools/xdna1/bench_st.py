"""Stride-2 layer (host-built parity planes) feeding a stride-1 3x3 layer on the SHARED-BORDER layout, one dispatch."""
import os, sys, time, numpy as np, pyxrt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan
xb, ib = sys.argv[1], sys.argv[2]; NRUN = int(sys.argv[3]) if len(sys.argv) > 3 else 60
H, C, m = 40, 128, 128; Ho = H // 2; Wp_in = H + 2
g = plan.geo(Ho, "shr"); Wo1, Oo = g["Wp"], g["O"]; PIXo = plan.pix_count(Ho, "shr", m); PP = plan.plane_pix(H, m)
T = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "silu_sigtable.npy"))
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
ws = [(rng.standard_normal((3, 3, C, C)) / np.sqrt(9 * C)).astype(np.float32) for _ in range(2)]; bs = [(rng.standard_normal(C) * 0.3).astype(np.float32) for _ in range(2)]
K = 9 * C; blobs = []
for w, b in zip(ws, bs):
    mat = np.zeros((K + 32, C), np.float32); mat[:K] = w.reshape(K, C); mat[K] = b; blobs.append(tobf(mat).reshape(-1))
blob = np.concatenate(blobs)
ACT_N = 2 * PP * C + 2 * PIXo * C
bA = pyxrt.bo(dev, 4096 * 2, pyxrt.bo.host_only, k.group_id(3)); bW = pyxrt.bo(dev, blob.size * 2, pyxrt.bo.host_only, k.group_id(4)); bC = pyxrt.bo(dev, ACT_N * 2, pyxrt.bo.host_only, k.group_id(5))
bW.write(blob.tobytes(), 0); bW.sync(S.XCL_BO_SYNC_BO_TO_DEVICE); bA.write(bytes(4096 * 2), 0); bA.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
def put_planes(img):
    P = np.zeros((H + 2, Wp_in, C), np.float32); P[1:-1, 1:-1] = img
    E = np.zeros((PP, C), np.float32); Op = np.zeros((PP, C), np.float32)
    for kk in range(Ho): E[kk * Wp_in:(kk + 1) * Wp_in] = P[2 * kk + 1]
    for kp in range(1, Ho + 1): Op[kp * Wp_in:(kp + 1) * Wp_in] = P[2 * kp]
    bC.write(bytes(ACT_N * 2), 0); bC.write(tobf(E).tobytes(), 0); bC.write(tobf(Op).tobytes(), PP * C * 2); bC.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
def run():
    r = k(3, bi, ins.nbytes, bA, bW, bC); r.wait(); bC.sync(S.XCL_BO_SYNC_BO_FROM_DEVICE)
    raw = frombf(np.frombuffer(bC.read(ACT_N * 2, 0), dtype=np.uint16))[2 * PP * C:]
    return raw[:PIXo * C].reshape(PIXo, C), raw[PIXo * C:].reshape(PIXo, C)
def conv(img, w, b, stride):
    n_ = img.shape[0]; Pd = np.zeros((n_ + 2, n_ + 2, C)); Pd[1:-1, 1:-1] = img; no = n_ // stride; out = np.zeros((no, no, C))
    for dy in range(3):
        for dx in range(3):
            out += (Pd[dy:dy + stride * no:stride, dx:dx + stride * no:stride].reshape(-1, C) @ bfr(w[dx if False else dy, dx]).astype(np.float64)).reshape(no, no, C)
    return silu_npu((out + bfr(b).astype(np.float64)).astype(np.float32))
yy, xx = np.meshgrid(np.arange(Ho), np.arange(Ho), indexing="ij"); data_pix = (Oo + yy * Wo1 + xx).reshape(-1)
nd = np.ones(PIXo, bool); nd[data_pix] = False
edge = np.zeros((Ho, Ho), bool); edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
def check(img, out):
    o0, o1 = out
    ref0 = conv(bfr(img), ws[0], bs[0], 2); got0 = o0[data_pix].reshape(Ho, Ho, C)
    ref1 = conv(got0, ws[1], bs[1], 1); got1 = o1[data_pix].reshape(Ho, Ho, C)
    e0 = np.abs(got0 - ref0) / (np.abs(ref0).max() + 1e-9); e1 = np.abs(got1 - ref1) / (np.abs(ref1).max() + 1e-9)
    return (float(e0.max()), float(e0[edge].max()), int(np.count_nonzero(o0[nd]))), (float(e1.max()), float(e1[edge].max()), int(np.count_nonzero(o1[nd])))
img0 = (rng.standard_normal((H, H, C)) * 0.7).astype(np.float32); put_planes(img0); out0 = run()
(a0, ed0, z0), (a1, ed1, z1) = check(img0, out0)
print(f"stride-2 (planes) -> shared-border map: max rel err {a0:.1e} (edges {ed0:.1e}), non-zero at border/spill {z0}")
print(f"stride-1 3x3 ON THE SHARED-BORDER LAYOUT reading it: max rel err {a1:.1e} (edges {ed1:.1e}), non-zero at border/spill {z1}")
bad = 0
for _ in range(NRUN):
    put_planes(img0); o = run()
    if not (np.array_equal(o[0], out0[0]) and np.array_equal(o[1], out0[1])): bad += 1
print(f"determinism: {NRUN} runs, mismatches {bad}")
worst = 0.0; wnz = 0
for _ in range(20):
    im = (rng.standard_normal((H, H, C)) * 0.7).astype(np.float32); put_planes(im); r0, r1 = check(im, run()); worst = max(worst, r0[0], r1[0]); wnz = max(wnz, r0[2], r1[2])
print(f"changing inputs: 20 runs, worst rel err {worst:.1e}, worst non-zero count {wnz}")
t = []
for _ in range(40):
    a_ = time.perf_counter(); r = k(3, bi, ins.nbytes, bA, bW, bC); r.wait(); t.append(time.perf_counter() - a_)
print(f"s + t(shr) in one dispatch: sync p50 {np.percentile(t,50)*1e6:.0f} us, min {np.min(t)*1e6:.0f} us")
