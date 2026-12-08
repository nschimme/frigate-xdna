import sys, time, numpy as np, pyxrt
xb, ib = sys.argv[1], sys.argv[2]
H = int(sys.argv[3]); C = int(sys.argv[4]); M = int(sys.argv[5]); NRUN = int(sys.argv[6]) if len(sys.argv) > 6 else 100
PM = int(sys.argv[7]); C0 = int(sys.argv[8])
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
rng = np.random.default_rng(0)
ws = [(rng.standard_normal((3, 3, C, C)) / np.sqrt(9 * C)).astype(np.float32) for _ in range(L)]
bs = [(rng.standard_normal(C) * 0.3).astype(np.float32) for _ in range(L)]
blob = []
for l in range(L):
    mat = np.zeros((K + 32, C), np.float32); mat[:K] = ws[l].reshape(K, C); mat[K] = bs[l]
    blob.append(tobf(mat).reshape(-1))
blob = np.concatenate(blob)
bA = pyxrt.bo(dev, REG * 2, pyxrt.bo.host_only, k.group_id(3)); bW = pyxrt.bo(dev, blob.size * 2, pyxrt.bo.host_only, k.group_id(4)); ACT_N = PIX * PM + (L - 1) * REG
bC = pyxrt.bo(dev, ACT_N * 2, pyxrt.bo.host_only, k.group_id(5))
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
        bC.write(bytes(ACT_N * 2), 0); bC.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)   # zero arena: guards / borders start at 0
    _ran[0] = True
    r = k(3, bi, ins.nbytes, bA, bW, bC); r.wait(); bC.sync(S.XCL_BO_SYNC_BO_FROM_DEVICE)
    raw = frombf(np.frombuffer(bC.read(ACT_N * 2, 0), dtype=np.uint16))
    return raw[: PIX * PM].reshape(PIX, PM), raw[PIX * PM:].reshape(PIX, C)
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
    reg0, reg1 = arena
    for l in range(L):
        got_map = reg0[:, C0:C0 + C] if l == 0 else reg1
        got = got_map[data_pix].reshape(H, H, C)
        ref = silu_npu(conv3(prev, ws[l], bs[l]).astype(np.float32))
        e = np.abs(got - ref) / (np.abs(ref).max() + 1e-9)
        nd = np.ones(PIX, bool); nd[data_pix] = False
        nz_out = int(np.count_nonzero(got_map[nd]))
        if l == 0:   # channels outside [C0, C0 + C) of the slot region must never be written
            other = np.ones(PM, bool); other[C0:C0 + C] = False
            nz_out += int(np.count_nonzero(reg0[:, other]))
        res.append((float(e.max()), float(e[edge].max()), float(e[~edge].max()), nz_out))
        prev = got
    return res
img0 = (rng.standard_normal((H, H, C)) * 0.7).astype(np.float32)
put_input(img0)
arena = run()
res = check(img0, arena, "first")
for l, (a, ed, it, nz) in enumerate(res):
    print(f"layer {l}: max rel err all data pixels {a:.1e} | image-edge pixels {ed:.1e} | interior {it:.1e} | NON-ZERO values at border/garbage/spill positions: {nz}")
first = (arena[0].copy(), arena[1].copy())
bad = 0
for i in range(NRUN):
    a2 = run()
    if not (np.array_equal(a2[0], first[0]) and np.array_equal(a2[1], first[1])): bad += 1
print(f"determinism: {NRUN} runs (full arena re-read, zeroed before each run): mismatches {bad}")
worst = 0.0; worst_nz = 0
for it in range(20):
    im = (rng.standard_normal((H, H, C)) * 0.7).astype(np.float32); put_input(im)
    r = check(im, run(), "chg"); worst = max(worst, max(a for a, _, _, _ in r)); worst_nz = max(worst_nz, max(nz for *_, nz in r))
print(f"changing inputs: 20 runs, worst rel err {worst:.1e}, worst non-zero border count {worst_nz}")
put_input(img0); t = []
for _ in range(50):
    a = time.perf_counter(); r = k(3, bi, ins.nbytes, bA, bW, bC); r.wait(); t.append(time.perf_counter() - a)
print(f"2 chained 3x3 layers {H}x{H}x{C}: sync p50 {np.percentile(t,50)*1e6:.0f} us = {np.percentile(t,50)*1e6/L:.0f} us/layer; insts {ins.nbytes} B")

if False:
    worst = 0.0; worst_nz = 0
    for it in range(300):
        im = (rng.standard_normal((H, H, C)) * 0.7).astype(np.float32); put_input(im)
        r = check(im, run(), "steady")
        worst = max(worst, max(a for a, _, _, _ in r)); worst_nz = max(worst_nz, max(nz for *_, nz in r))
    print(f"STEADY STATE (arena zeroed once, never again): 300 frames with changing inputs: worst rel err {worst:.1e}, worst non-zero border/spill count {worst_nz}")
