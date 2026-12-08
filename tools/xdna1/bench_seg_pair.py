import sys, time, numpy as np, pyxrt
xb, ib, ib1 = sys.argv[1], sys.argv[2], sys.argv[7]
H = int(sys.argv[3]); C = int(sys.argv[4]); M = int(sys.argv[5]); NRUN = int(sys.argv[6]) if len(sys.argv) > 6 else 100
L = 2; Wp = H + 2; G = Wp + 2; O = G + Wp + 1
PIX = G + (H + 2) * Wp + 3 * Wp + M + 8; REG = PIX * C; K = 9 * C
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
ins1 = np.fromfile(ib1, dtype=np.uint8); bi1 = pyxrt.bo(dev, ins1.nbytes, pyxrt.bo.cacheable, k.group_id(1)); bi1.write(ins1, 0); bi1.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
rng = np.random.default_rng(0)
ws = [(rng.standard_normal((3, 3, C, C)) / np.sqrt(9 * C)).astype(np.float32) for _ in range(L)]
bs = [(rng.standard_normal(C) * 0.3).astype(np.float32) for _ in range(L)]
blob = []
for l in range(L):
    mat = np.zeros((K + 32, C), np.float32); mat[:K] = ws[l].reshape(K, C); mat[K] = bs[l]
    blob.append(tobf(mat).reshape(-1))
blob = np.concatenate(blob)
bA = pyxrt.bo(dev, REG * 2, pyxrt.bo.host_only, k.group_id(3)); bW = pyxrt.bo(dev, blob.size * 2, pyxrt.bo.host_only, k.group_id(4)); bC = pyxrt.bo(dev, L * REG * 2, pyxrt.bo.host_only, k.group_id(5))
bW.write(blob.tobytes(), 0); bW.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
yy, xx = np.meshgrid(np.arange(H), np.arange(H), indexing="ij"); data_pix = (O + yy * Wp + xx).reshape(-1)
def put_input(img):
    m = np.zeros((PIX, C), np.float32); m[data_pix] = img.reshape(-1, C)
    bA.write(tobf(m).tobytes(), 0); bA.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
import os
ZERO_ONCE = bool(os.environ.get('ZERO_ONCE'))
_ran = [False]
def run():
    if not (ZERO_ONCE and _ran[0]):
        bC.write(bytes(L * REG * 2), 0); bC.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
    _ran[0] = True
    r = k(3, bi, ins.nbytes, bA, bW, bC); r.wait()                       # dispatch 1: layer 0 only
    off, n = 0, REG                                                        # host round trip through the mapped buffer (region 0 = layer 0's output)
    bC.sync(S.XCL_BO_SYNC_BO_FROM_DEVICE, n * 2, off * 2)
    mp = np.frombuffer(bC.map(), dtype=np.uint16); tmp = mp[off:off + n].copy(); mp[off:off + n] = tmp
    bC.sync(S.XCL_BO_SYNC_BO_TO_DEVICE, n * 2, off * 2)
    r = k(3, bi1, ins1.nbytes, bA, bW, bC); r.wait()                      # dispatch 2: layer 1 only, different instruction stream, same context
    bC.sync(S.XCL_BO_SYNC_BO_FROM_DEVICE)
    return frombf(np.frombuffer(bC.read(L * REG * 2, 0), dtype=np.uint16)).reshape(L, PIX, C)
def conv3(img, w, b):  # img (H, H, C) -> (H, H, C), zero padding, float64 accumulate
    P = np.zeros((H + 2, H + 2, C)); P[1:-1, 1:-1] = img
    out = np.zeros((H, H, C))
    for dy in range(3):
        for dx in range(3):
            out += P[dy:dy + H, dx:dx + H].reshape(-1, C) @ w[dy, dx].astype(np.float64).reshape(C, C) if False else (P[dy:dy + H, dx:dx + H].reshape(-1, C) @ bfr(w[dy, dx]).astype(np.float64)).reshape(H, H, C)
    return out + bfr(b).astype(np.float64)
edge = np.zeros((H, H), bool); edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
def check(img, arena, label):
    res = []
    prev = bfr(img)
    for l in range(L):
        got_map = arena[l]                                   # (PIX, C)
        got = got_map[data_pix].reshape(H, H, C)
        ref = silu_npu(conv3(prev, ws[l], bs[l]).astype(np.float32))
        e = np.abs(got - ref) / (np.abs(ref).max() + 1e-9)
        # everything written that is not a data pixel must be exactly zero (the mask's job)
        nd = np.ones(PIX, bool); nd[data_pix] = False
        nz_out = int(np.count_nonzero(got_map[nd]))
        res.append((float(e.max()), float(e[edge].max()), float(e[~edge].max()), nz_out))
        prev = got
    return res
img0 = (rng.standard_normal((H, H, C)) * 0.7).astype(np.float32)
put_input(img0)
arena = run()
res = check(img0, arena, "first")
for l, (a, ed, it, nz) in enumerate(res):
    print(f"layer {l}: max rel err all data pixels {a:.1e} | image-edge pixels {ed:.1e} | interior {it:.1e} | NON-ZERO values at border/garbage/spill positions: {nz}")
first = arena.copy()
bad = 0
for i in range(NRUN):
    a2 = run()
    if not np.array_equal(a2, first): bad += 1
print(f"determinism: {NRUN} runs (full arena re-read, zeroed before each run): mismatches {bad}")
worst = 0.0; worst_nz = 0
for it in range(20):
    im = (rng.standard_normal((H, H, C)) * 0.7).astype(np.float32); put_input(im)
    r = check(im, run(), "chg"); worst = max(worst, max(a for a, _, _, _ in r)); worst_nz = max(worst_nz, max(nz for *_, nz in r))
print(f"changing inputs: 20 runs, worst rel err {worst:.1e}, worst non-zero border count {worst_nz}")
put_input(img0)
def one(bi_, n_):
    a = time.perf_counter(); r = k(3, bi_, n_, bA, bW, bC); r.wait(); return time.perf_counter() - a
for _ in range(10): one(bi, ins.nbytes); one(bi1, ins1.nbytes)
same0 = [one(bi, ins.nbytes) for _ in range(40)]; same1 = [one(bi1, ins1.nbytes) for _ in range(40)]
alt0, alt1 = [], []
for _ in range(40): alt0.append(one(bi, ins.nbytes)); alt1.append(one(bi1, ins1.nbytes))
md = lambda v: np.median(v) * 1e6
print(f"layer-0 stream: repeated {md(same0):.0f} us, interleaved with the layer-1 stream {md(alt0):.0f} us; layer-1 stream: repeated {md(same1):.0f} us, interleaved {md(alt1):.0f} us (same hw context, same xclbin)")
