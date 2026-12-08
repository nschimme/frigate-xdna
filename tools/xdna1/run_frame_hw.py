"""The whole frame on the NPU: 7 NPU segment dispatches (one xclbin, one context, one instruction stream per segment) with the host passes (parity-plane splits with the fused
AvgPool, max-pools, resizes) and layer 0 on the CPU in between, then the head from the six head-conv outputs. Compares detections with ORT fp32 (IoU) over N frames and reports
per-segment device time and host time.   usage: run_frame_hw.py XCLBIN STREAM_DIR [N]   env MODEL, IMAGES"""
import glob, os, sys, time
import numpy as np, onnx, onnxruntime as ort, cv2, pyxrt
from onnx import shape_inference, utils
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan, plan_model, plan_exec, postproc

xb, sdir = sys.argv[1], sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 5
MODEL = os.environ.get("MODEL", "/model/yolov9-s-v22-best_320.onnx"); IMGS = sorted(glob.glob(os.path.join(os.environ.get("IMAGES", "/images"), "*.jpg")))[-N:]
model = shape_inference.infer_shapes(onnx.load(MODEL)); P = plan_model.build(model, 128); assert not plan_model.check(P)
ex = plan_exec.Exec(P, model, fp32=False)
heads = [l.out_tensor for l in P.layers if l.spec.mode == 0]; utils.extract_model(MODEL, "/tmp/head.onnx", heads, ["output"])
so = ort.SessionOptions(); so.log_severity_level = 3
head = ort.InferenceSession("/tmp/head.onnx", so, providers=["CPUExecutionProvider"]); full = ort.InferenceSession(MODEL, so, providers=["CPUExecutionProvider"])
dev = pyxrt.device(0); S = pyxrt.xclBOSyncDirection
xcl = pyxrt.xclbin(xb); dev.register_xclbin(xcl); ctx = pyxrt.hw_context(dev, xcl.get_uuid()); k = pyxrt.kernel(ctx, xcl.get_kernels()[0].get_name())
blob = plan_model.weights_blob(P)
bA = pyxrt.bo(dev, P.a_elems * 2, pyxrt.bo.host_only, k.group_id(3)); bA.write(bytes(P.a_elems * 2), 0); bA.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
bW = pyxrt.bo(dev, blob.size * 2, pyxrt.bo.host_only, k.group_id(4)); bW.write(blob.tobytes(), 0); bW.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
n_arena = P.act_elems; bC = pyxrt.bo(dev, n_arena * 2, pyxrt.bo.host_only, k.group_id(5))
streams = {}
for a, b in P.segments:
    arr = np.fromfile(os.path.join(sdir, f"seg{a}_{b}.bin"), dtype=np.uint8); bo = pyxrt.bo(dev, arr.nbytes, pyxrt.bo.cacheable, k.group_id(1)); bo.write(arr, 0); bo.sync(S.XCL_BO_SYNC_BO_TO_DEVICE); streams[(a, b)] = (bo, arr.nbytes)
def to_dev():
    bC.write(plan.bf16_bits(ex.arena[:n_arena]).tobytes(), 0); bC.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
def from_dev():
    bC.sync(S.XCL_BO_SYNC_BO_FROM_DEVICE); ex.arena[:n_arena] = plan.from_bf16_bits(np.frombuffer(bC.read(n_arena * 2, 0), dtype=np.uint16))
ious, ds, nref = [], [], 0
seg_t = {s: [] for s in P.segments}; host_t = []
for pth in IMGS:
    im = cv2.cvtColor(cv2.imread(pth), cv2.COLOR_BGR2RGB); x = (cv2.resize(im, (320, 320)).astype(np.float32) / 255.0).transpose(2, 0, 1)[None].copy()
    ex.arena[:] = 0
    th = time.perf_counter(); ex.layer0(x[0].transpose(1, 2, 0)); host = time.perf_counter() - th
    on_dev = False; seg_iter = iter(P.segments); pending = None; stale = False
    steps = P.steps; i = 0
    while i < len(steps):
        st = steps[i]
        if st[0] == "special": i += 1; continue
        if st[0] == "host":
            t0 = time.perf_counter()
            if stale: from_dev(); stale = False
            hp = st[1]; (ex.planes if hp.kind.startswith("planes") else ex.host_map)(hp)
            to_dev_needed = True; host += time.perf_counter() - t0; i += 1
            # the device must see the host pass results: write the arena before the next segment
            t0 = time.perf_counter(); to_dev(); host += time.perf_counter() - t0
            continue
        # a run of layers = one segment
        j = i
        while j < len(steps) and steps[j][0] == "layer": j += 1
        seg = (steps[i][1], steps[j - 1][1] + 1); assert seg in streams, (seg, list(streams))
        if i == 0 or steps[i - 1][0] == "special":   # first segment: the host wrote layer 0 into the arena
            t0 = time.perf_counter(); to_dev(); host += time.perf_counter() - t0
        t0 = time.perf_counter(); r = k(3, streams[seg][0], streams[seg][1], bA, bW, bC); r.wait(); seg_t[seg].append(time.perf_counter() - t0)
        stale = True; i = j
    if stale: t0 = time.perf_counter(); from_dev(); host += time.perf_counter() - t0
    host_t.append(host)
    feed = {h.name: ex.get(h.name).transpose(2, 0, 1)[None] for h in head.get_inputs()}
    out = head.run(None, feed)[0]; ref = full.run(None, {"images": x})[0]
    r = postproc.dets(ref, 0.6); i_, d_ = postproc.match_stats(r, postproc.dets(out, 0.3)); ious += i_; ds += d_; nref += len(r)
ious, ds = np.array(ious), np.array(ds)
print(f"{len(IMGS)} frames through the NPU (7 segments) + CPU host passes/layer 0; reference detections (>= 0.6): {nref}")
if nref: print(f"  matched IoU>0.5: {int((ious > 0.5).sum())}/{nref}; IoU mean {ious.mean():.3f} min {ious.min():.3f}; |score delta| mean {ds.mean():.3f} max {ds.max():.3f}")
tot = 0.0
for s in P.segments:
    v = np.median(seg_t[s]) * 1e3; tot += v; print(f"  segment {s[0]:3d}..{s[1]:3d} ({s[1]-s[0]:3d} layers): device {v:6.2f} ms (median of {len(seg_t[s])})")
print(f"NPU time per frame (sum of segment medians): {tot:.1f} ms; host work in this Python harness (layer 0, passes, full-arena transfers): {np.median(host_t) * 1e3:.0f} ms/frame (not optimized: whole 31.7 MB arena is converted and copied around every pass)")
