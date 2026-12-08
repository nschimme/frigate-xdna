import sys, time, numpy as np, pyxrt
dev = pyxrt.device(0)
def load(xb, ib, sizes):
    t0 = time.perf_counter()
    x = pyxrt.xclbin(xb); dev.register_xclbin(x)
    ctx = pyxrt.hw_context(dev, x.get_uuid())
    name = x.get_kernels()[0].get_name()
    k = pyxrt.kernel(ctx, name)
    ins = np.fromfile(ib, dtype=np.uint8)
    bi = pyxrt.bo(dev, ins.nbytes, pyxrt.bo.cacheable, k.group_id(1))
    bi.write(ins, 0); bi.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
    bos = [pyxrt.bo(dev, s, pyxrt.bo.host_only, k.group_id(3+i)) for i, s in enumerate(sizes)]
    for b, s in zip(bos, sizes):
        b.write(np.random.randint(1, 5, s, dtype=np.uint8), 0)
        b.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
    return dict(k=k, bi=bi, n=ins.nbytes, bos=bos, load_ms=(time.perf_counter()-t0)*1e3, name=name)
def run(d, sync=False):
    if sync:
        d["bos"][0].sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
    r = d["k"](3, d["bi"], d["n"], *d["bos"]); r.wait()
    if sync:
        d["bos"][-1].sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
def stats(t): t = np.array(t)*1e6; return f"p50={np.percentile(t,50):7.1f}us p95={np.percentile(t,95):7.1f}us min={t.min():7.1f}us"
A = load(sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3].split(",")])
B = load(sys.argv[4], sys.argv[5], [int(s) for s in sys.argv[6].split(",")])
print(f"load A {A['load_ms']:.1f} ms, load B {B['load_ms']:.1f} ms  kernels {A['name']} {B['name']}")
for _ in range(20): run(A); run(B)
def timeit(fn, n=500):
    t = []
    for _ in range(n):
        a = time.perf_counter(); fn(); t.append(time.perf_counter()-a)
    return t
print("A relaunch, no host sync :", stats(timeit(lambda: run(A))))
print("A relaunch, in+out sync  :", stats(timeit(lambda: run(A, True))))
tog = [0]
def alt():
    run(A if tog[0] == 0 else B); tog[0] ^= 1
print("A/B alternate (per run)  :", stats(timeit(alt, 1000)))

# --- async pipelining: enqueue K dependent-order runs, wait only at the end
def burst(d, K):
    t = time.perf_counter()
    rs = [d["k"](3, d["bi"], d["n"], *d["bos"]) for _ in range(K)]
    for r in rs: r.wait()
    return (time.perf_counter()-t)/K
for K in (1, 4, 16, 64, 140):
    ts = [burst(A, K) for _ in range(20)]
    print(f"A burst K={K:3d} per-run: " + stats(ts))
print("B relaunch, no host sync :", stats(timeit(lambda: run(B))))
for K in (1, 16, 140):
    ts = [burst(B, K) for _ in range(20)]
    print(f"B burst K={K:3d} per-run: " + stats(ts))
