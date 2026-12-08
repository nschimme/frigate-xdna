import sys, time, numpy as np, pyxrt
xb, ib = sys.argv[1], sys.argv[2]; M, K = int(sys.argv[3]), int(sys.argv[4]); Ns = [int(x) for x in sys.argv[5].split(",")]
NRUN = int(sys.argv[6]) if len(sys.argv) > 6 else 1000
L = len(Ns); Ks = [K] + Ns[:-1]
dev = pyxrt.device(0); x = pyxrt.xclbin(xb); dev.register_xclbin(x)
ctx = pyxrt.hw_context(dev, x.get_uuid()); k = pyxrt.kernel(ctx, x.get_kernels()[0].get_name())
ins = np.fromfile(ib, dtype=np.uint8); S = pyxrt.xclBOSyncDirection
bi = pyxrt.bo(dev, ins.nbytes, pyxrt.bo.cacheable, k.group_id(1)); bi.write(ins, 0); bi.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
tobf = lambda a: (a.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
frombf = lambda u: (u.astype(np.uint32) << 16).view(np.float32)
rng = np.random.default_rng(0)
Ws = [rng.standard_normal((Ks[l], Ns[l])).astype(np.float32) * (1.0 / np.sqrt(Ks[l])) for l in range(L)]
Wblob = np.concatenate([tobf(w).reshape(-1) for w in Ws])
szA, szW, szC = M*K*2, Wblob.size*2, sum(M*n for n in Ns)*2
bA = pyxrt.bo(dev, szA, pyxrt.bo.host_only, k.group_id(3)); bW = pyxrt.bo(dev, szW, pyxrt.bo.host_only, k.group_id(4)); bC = pyxrt.bo(dev, szC, pyxrt.bo.host_only, k.group_id(5))
bW.write(Wblob.tobytes(), 0); bW.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
bC.write(bytes(szC), 0); bC.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
def setA(a):
    bA.write(tobf(a).tobytes(), 0); bA.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
def run():
    r = k(3, bi, ins.nbytes, bA, bW, bC); r.wait()
def readC():
    bC.sync(S.XCL_BO_SYNC_BO_FROM_DEVICE); return np.frombuffer(bC.read(szC, 0), dtype=np.uint16).copy()
def layers(raw):
    out, off = [], 0
    for n in Ns: out.append(frombf(raw[off:off+M*n]).reshape(M, n)); off += M*n
    return out
def check(Abf, raw):
    errs, prev = [], frombf(tobf(Abf))
    for l, C in enumerate(layers(raw)):
        ref = prev @ frombf(tobf(Ws[l])); errs.append(np.abs(C - ref).max() / (np.abs(ref).max() + 1e-9)); prev = C
    return errs
A0 = rng.standard_normal((M, K)).astype(np.float32); setA(A0)
run(); first = readC()
errs = check(A0, first)
print("per-layer max rel err (each layer vs reference fed with device's previous layer):", " ".join(f"{e:.1e}" for e in errs))
# determinism: fixed inputs, NRUN runs, compare full ACT bitwise
bad = 0
for i in range(NRUN):
    run()
    if i % 10 == 0 and not np.array_equal(readC(), first): bad += 1
print(f"determinism: {NRUN} runs (read back every 10th), mismatching readbacks: {bad}")
# changing inputs: verify each run
worst = 0.0
for i in range(40):
    A = rng.standard_normal((M, K)).astype(np.float32); setA(A); run()
    worst = max(worst, max(check(A, readC())))
print(f"changing inputs: 40 runs, worst per-layer rel err {worst:.1e}")
setA(A0)
for _ in range(10): run()
t, c, cs = [], [], []
for _ in range(200):
    c0 = time.process_time(); a = time.perf_counter()
    r = k(3, bi, ins.nbytes, bA, bW, bC); c1 = time.process_time(); r.wait()
    t.append(time.perf_counter()-a); c.append(time.process_time()-c0); cs.append(c1-c0)
t = np.array(t)*1e6; fl = sum(2*M*Ks[l]*Ns[l] for l in range(L))
print(f"L={L}: sync p50 {np.percentile(t,50):8.1f} us (p95 {np.percentile(t,95):8.1f})  = {np.percentile(t,50)/L:7.1f} us/layer; process CPU {np.median(c)*1e6:6.1f} us/dispatch (submit {np.median(cs)*1e6:5.1f}, wait {(np.median(c)-np.median(cs))*1e6:5.1f}; {100*np.median(c)/np.median(t)*1e6:4.1f}% of wall) ({np.median(c)*1e6/L:5.1f} us/layer); {fl/np.percentile(t,50)*1e-6:.3f} TOPS")
