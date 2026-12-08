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
for K in (140,):
    ts = [burst(A, K) for _ in range(20)]
    print(f"A burst K={K:3d} per-run: " + stats(ts))
print("B relaunch, no host sync :", stats(timeit(lambda: run(B))))
for K in (140,):
    ts = [burst(B, K) for _ in range(20)]
    print(f"B burst K={K:3d} per-run: " + stats(ts))

# --- CPU cost while the NPU works: process CPU time vs wall time
def cpu_wall(fn, label):
    c0, w0 = time.process_time(), time.perf_counter()
    fn()
    c1, w1 = time.process_time(), time.perf_counter()
    print(f"{label}: wall {1e3*(w1-w0):8.1f} ms, process CPU {1e3*(c1-c0):8.1f} ms  ({100*(c1-c0)/(w1-w0):5.1f}% of one core)")
cpu_wall(lambda: [run(B) for _ in range(500)], "B 500 sync relaunches ")
cpu_wall(lambda: burst(B, 500),                 "B 500 queued, wait end")
cpu_wall(lambda: [run(A) for _ in range(2000)], "A 2000 sync relaunches")
cpu_wall(lambda: burst(A, 2000),                "A 2000 queued, wait end")

# --- host CPU: this process plus kernel worker threads of the amdxdna job scheduler (lower bound:
# workqueue threads are only counted while their comm shows the amdxdna workqueue name)
import glob, os
TICK = os.sysconf("SC_CLK_TCK")
def kw_ticks():
    tot = 0
    for p in glob.glob("/proc/[0-9]*/stat"):
        try:
            d = open(p).read(); comm = d[d.index("(")+1:d.rindex(")")]
            if "amdxdna" in comm:
                f = d[d.rindex(")")+2:].split(); tot += int(f[11]) + int(f[12])
        except (OSError, ValueError):
            pass
    return tot / TICK
def host_cpu(fn, label, n):
    k0, p0, w0 = kw_ticks(), time.process_time(), time.perf_counter()
    fn()
    k1, p1, w1 = kw_ticks(), time.process_time(), time.perf_counter()
    print(f"{label}: wall {1e3*(w1-w0):7.0f} ms  python {1e3*(p1-p0):6.0f} ms CPU  amdxdna kworkers >= {1e3*(k1-k0):5.0f} ms CPU  "
          f"=> {1e6*((p1-p0)+(k1-k0))/n:5.1f} us CPU/dispatch")
host_cpu(lambda: burst(A, 20000), "A 20000 queued ", 20000)
host_cpu(lambda: [run(A) for _ in range(20000)], "A 20000 synchr.", 20000)
host_cpu(lambda: burst(B, 5000), "B  5000 queued ", 5000)
