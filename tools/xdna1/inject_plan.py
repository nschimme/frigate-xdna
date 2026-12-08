"""Hardware inject-mode over the whole-model plan: for each chosen layer the CPU executor supplies the arena BEFORE the layer (host passes and upstream layers already applied)
and AFTER it; the device runs only that layer's instruction stream on the BEFORE arena. Compared: exact equality everywhere outside the layer's own output channels (stray writes),
numerics inside (relative to the layer's max), exact zeros where the CPU result is zero (border / garbage / spill / pad channels).
usage: inject_plan.py XCLBIN INSTS_DIR LAYER[,LAYER...] [IMAGE]    (instruction streams INSTS_DIR/l<idx>.bin)  env MODEL"""
import os, sys, time
import numpy as np, onnx, cv2, pyxrt
from onnx import shape_inference
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan, plan_model, plan_exec

xb, insts_dir = sys.argv[1], sys.argv[2]; idxs = [int(v) for v in sys.argv[3].split(",")]
IMAGE = sys.argv[4] if len(sys.argv) > 4 else "/images/000000000139.jpg"; MODEL = os.environ.get("MODEL", "/model/yolov9-s-v22-best_320.onnx")
model = shape_inference.infer_shapes(onnx.load(MODEL)); P = plan_model.build(model, 128); assert not plan_model.check(P)
ex = plan_exec.Exec(P, model, fp32=False)
im = cv2.cvtColor(cv2.imread(IMAGE), cv2.COLOR_BGR2RGB); x = (cv2.resize(im, (320, 320)).astype(np.float32) / 255.0).transpose(2, 0, 1)[None].copy()
snaps = {}; ex.run(x[0].transpose(1, 2, 0), snap=set(idxs), snaps=snaps)
dev = pyxrt.device(0); S = pyxrt.xclBOSyncDirection
xcl = pyxrt.xclbin(xb); dev.register_xclbin(xcl); ctx = pyxrt.hw_context(dev, xcl.get_uuid()); k = pyxrt.kernel(ctx, xcl.get_kernels()[0].get_name())
blob = plan_model.weights_blob(P)
bA = pyxrt.bo(dev, P.a_elems * 2, pyxrt.bo.host_only, k.group_id(3)); bA.write(bytes(P.a_elems * 2), 0); bA.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
bW = pyxrt.bo(dev, blob.size * 2, pyxrt.bo.host_only, k.group_id(4)); bW.write(blob.tobytes(), 0); bW.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
n_arena = P.act_elems
bC = pyxrt.bo(dev, n_arena * 2, pyxrt.bo.host_only, k.group_id(5))
print(f"plan: {len(P.layers)} entries; arena {n_arena * 2 / 1e6:.1f} MB, weights {blob.size * 2 / 1e6:.1f} MB; image {os.path.basename(IMAGE)}; layers under test {idxs}")
worst_all = 0.0; fails = 0
for li in idxs:
    l = P.layers[li]; sp = l.spec
    path = os.path.join(insts_dir, f"l{li}.bin")
    a = np.fromfile(path, dtype=np.uint8); bi = pyxrt.bo(dev, a.nbytes, pyxrt.bo.cacheable, k.group_id(1)); bi.write(a, 0); bi.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
    pre, post = snaps[li]; pre_b = plan.bf16_bits(pre[:n_arena]); post_b = plan.bf16_bits(post[:n_arena])
    bC.write(pre_b.tobytes(), 0); bC.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
    ts = []
    t0 = time.perf_counter(); r = k(3, bi, a.nbytes, bA, bW, bC); r.wait(); ts.append(time.perf_counter() - t0)
    bC.sync(S.XCL_BO_SYNC_BO_FROM_DEVICE); got_b = np.frombuffer(bC.read(n_arena * 2, 0), dtype=np.uint16)
    for _ in range(8):                                                             # timing: re-run on the already-correct state
        t0 = time.perf_counter(); r = k(3, bi, a.nbytes, bA, bW, bC); r.wait(); ts.append(time.perf_counter() - t0)
    got = plan.from_bf16_bits(got_b); want = plan.from_bf16_bits(post_b); before = plan.from_bf16_bits(pre_b)
    idx = np.arange(n_arena)
    own = np.zeros(n_arena, bool)
    region = P.regions[P.slots[l.out_tensor].region]; pix = region["pix"]; Pp = sp.out_P
    v = own[sp.out_base: sp.out_base + pix * Pp].reshape(pix, Pp); v[:, sp.out_c0: sp.out_c0 + -(-sp.Nreal // 32) * 32] = True
    outside = (~own) & (idx < P.sink)
    stray = int(np.count_nonzero(got[outside] != before[outside]))
    inside = own
    scale = float(np.abs(want[inside]).max()) + 1e-9
    err = float(np.abs(got[inside] - want[inside]).max() / scale)
    zero_viol = int(np.count_nonzero((want[inside] == 0) & (got[inside] != 0)))
    ok = err < 1e-2 and stray == 0 and zero_viol == 0
    worst_all = max(worst_all, err); fails += (not ok)
    print(f"  L{li:3d} [{sp.kind}] lvl {sp.level:3d} Cin {sp.Cin:4d} N {sp.Nreal:3d}{'/R' + str(sp.N // 128) if sp.N > 128 else '   '} mode {sp.mode} {l.node.split('/')[-2][:18]:18s}: err {err:.1e} | stray {stray} | non-zero where CPU is zero {zero_viol} | p50 {np.median(ts[1:]) * 1e6:7.0f} us min {np.min(ts[1:]) * 1e6:7.0f} us  {'ok' if ok else 'FAIL'}")
print(f"RESULT: {'PASS' if not fails else str(fails) + ' FAILED'}; worst layer error {worst_all:.1e}")
