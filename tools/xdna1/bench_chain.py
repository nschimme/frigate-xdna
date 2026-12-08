import sys, time, numpy as np, pyxrt
xb, ib = sys.argv[1], sys.argv[2]; M, K, N, N2 = map(int, sys.argv[3:7])
dev = pyxrt.device(0); x = pyxrt.xclbin(xb); dev.register_xclbin(x)
ctx = pyxrt.hw_context(dev, x.get_uuid()); k = pyxrt.kernel(ctx, x.get_kernels()[0].get_name())
ins = np.fromfile(ib, dtype=np.uint8); S = pyxrt.xclBOSyncDirection
bi = pyxrt.bo(dev, ins.nbytes, pyxrt.bo.cacheable, k.group_id(1)); bi.write(ins, 0); bi.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
rng = np.random.default_rng(0)
tobf = lambda a: (a.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
frombf = lambda u: (u.astype(np.uint32) << 16).view(np.float32)
A = rng.standard_normal((M, K)).astype(np.float32) * 0.5; B = rng.standard_normal((K, N)).astype(np.float32) * 0.1
B2 = rng.standard_normal((N, N2)).astype(np.float32) * 0.1
sizes = [M*K*2, K*N*2, M*N*2, N*N2*2, M*N2*2]
bo = [pyxrt.bo(dev, s, pyxrt.bo.host_only, k.group_id(3+i)) for i, s in enumerate(sizes)]
for b, a in zip(bo[:2], (A, B)): b.write(tobf(a).tobytes(), 0); b.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
bo[3].write(tobf(B2).tobytes(), 0); bo[3].sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
bo[2].write(bytes(sizes[2]), 0); bo[2].sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
bo[4].write(bytes(sizes[4]), 0); bo[4].sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
def run():
    r = k(3, bi, ins.nbytes, *bo); r.wait()
run()
bo[2].sync(S.XCL_BO_SYNC_BO_FROM_DEVICE); bo[4].sync(S.XCL_BO_SYNC_BO_FROM_DEVICE)
C1 = frombf(np.frombuffer(bo[2].read(sizes[2], 0), dtype=np.uint16)).reshape(M, N)
C2 = frombf(np.frombuffer(bo[4].read(sizes[4], 0), dtype=np.uint16)).reshape(M, N2)
r1 = frombf(tobf(A)) @ frombf(tobf(B)); r2 = C1 @ frombf(tobf(B2))  # layer-2 reference uses the device's C1
e1 = np.abs(C1 - r1).max() / np.abs(r1).max(); e2 = np.abs(C2 - r2).max() / np.abs(r2).max()
print(f"layer1 max rel err {e1:.2e}   layer2 (from device C1) max rel err {e2:.2e}   C2 nonzero {np.count_nonzero(C2)}/{C2.size}")
for _ in range(10): run()
t = []
for _ in range(100):
    a = time.perf_counter(); run(); t.append(time.perf_counter()-a)
c0 = time.process_time(); a = time.perf_counter()
rs = [k(3, bi, ins.nbytes, *bo) for _ in range(50)]
for r in rs: r.wait()
q = (time.perf_counter()-a)/50; cq = (time.process_time()-c0)/50
fl = 2*M*K*N + 2*M*N*N2
print(f"two layers in ONE dispatch: p50 {np.percentile(t,50)*1e6:7.1f} us; queued x50 {q*1e6:7.1f} us/dispatch, process CPU {cq*1e6:5.1f} us/dispatch; {fl/q/1e12:.3f} TOPS queued")
