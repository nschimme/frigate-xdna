import sys, time, numpy as np, pyxrt
xb, ib, tfile = sys.argv[1], sys.argv[2], sys.argv[3]; NRUN = int(sys.argv[4]) if len(sys.argv) > 4 else 50
rows = [tuple(int(v) for v in r.split(":")) for r in open(tfile).read().strip().split(",")]
L = len(rows); Ms = [r[0] for r in rows]; Ks = [r[1] for r in rows]; Ns = [r[2] for r in rows]
dev = pyxrt.device(0); x = pyxrt.xclbin(xb); dev.register_xclbin(x)
ctx = pyxrt.hw_context(dev, x.get_uuid()); k = pyxrt.kernel(ctx, x.get_kernels()[0].get_name())
ins = np.fromfile(ib, dtype=np.uint8); S = pyxrt.xclBOSyncDirection
bi = pyxrt.bo(dev, ins.nbytes, pyxrt.bo.cacheable, k.group_id(1)); bi.write(ins, 0); bi.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
in_e = max(m*kk for m, kk in zip(Ms, Ks)); out_e = max(m*n for m, n in zip(Ms, Ns))
szA, szW, szC = Ms[0]*Ks[0]*2, sum((a+32)*b for a, b in zip(Ks, Ns))*2, (in_e+out_e)*2
rng = np.random.default_rng(0)
def rnd(nbytes):  # small bf16 values so nothing overflows
    return ((rng.standard_normal(nbytes//2) * 0.02).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).tobytes()
bA = pyxrt.bo(dev, szA, pyxrt.bo.host_only, k.group_id(3)); bW = pyxrt.bo(dev, szW, pyxrt.bo.host_only, k.group_id(4)); bC = pyxrt.bo(dev, szC, pyxrt.bo.host_only, k.group_id(5))
for b, n in ((bA, szA), (bW, szW)): b.write(rnd(n), 0); b.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
bC.write(bytes(szC), 0); bC.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
fl = sum(2*m*kk*n for m, kk, n in zip(Ms, Ks, Ns))
def run():
    r = k(3, bi, ins.nbytes, bA, bW, bC); r.wait()
for _ in range(3): run()
bC.sync(S.XCL_BO_SYNC_BO_FROM_DEVICE); first = np.frombuffer(bC.read(szC, 0), dtype=np.uint16).copy()
bad = 0; t = []; c = []
for i in range(NRUN):
    c0 = time.process_time(); a = time.perf_counter(); run(); t.append(time.perf_counter()-a); c.append(time.process_time()-c0)
    if i % 10 == 0:
        bC.sync(S.XCL_BO_SYNC_BO_FROM_DEVICE)
        if not np.array_equal(np.frombuffer(bC.read(szC, 0), dtype=np.uint16), first): bad += 1
t = np.array(t)*1e3
print(f"{L} layers, insts {ins.nbytes/1e6:.2f} MB, W {szW/1e6:.1f} MB, ACT {szC/1e6:.1f} MB; output nonzero={np.count_nonzero(first)>0}, readback mismatches {bad}/{(NRUN+9)//10}")
print(f"frame (one dispatch): sync p50 {np.percentile(t,50):.2f} ms  p95 {np.percentile(t,95):.2f} ms  => {1e3/np.percentile(t,50):.1f} fps; process CPU {np.median(c)*1e6:.0f} us/dispatch ({100*np.median(c)/(np.median(t)*1e-3):.2f}% of wall); padded {fl/1e9:.1f} GFLOP -> {fl/np.percentile(t,50)*1e-9:.3f} TOPS")
