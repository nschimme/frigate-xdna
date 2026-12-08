"""Whole frame on the NPU with the host side done on a mapped buffer: only the regions a host pass reads/writes are converted (bf16<->fp32) and range-synced.
Same segments/streams as run_frame_hw.py. Reports detections vs ORT and a time split (layer 0, host passes, device, sync).  usage: run_frame_fast.py XCLBIN STREAM_DIR [N]"""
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
so = ort.SessionOptions(); so.log_severity_level = 3; so.intra_op_num_threads = 1; so.add_session_config_entry('session.intra_op.allow_spinning', '0')
head = ort.InferenceSession("/tmp/head.onnx", so, providers=["CPUExecutionProvider"]); full = ort.InferenceSession(MODEL, so, providers=["CPUExecutionProvider"])
dev = pyxrt.device(0); S = pyxrt.xclBOSyncDirection; TO, FROM = S.XCL_BO_SYNC_BO_TO_DEVICE, S.XCL_BO_SYNC_BO_FROM_DEVICE
xcl = pyxrt.xclbin(xb); dev.register_xclbin(xcl); ctx = pyxrt.hw_context(dev, xcl.get_uuid()); k = pyxrt.kernel(ctx, xcl.get_kernels()[0].get_name())
blob = plan_model.weights_blob(P)
bA = pyxrt.bo(dev, P.a_elems * 2, pyxrt.bo.host_only, k.group_id(3)); bA.write(bytes(P.a_elems * 2), 0); bA.sync(TO)
bW = pyxrt.bo(dev, blob.size * 2, pyxrt.bo.host_only, k.group_id(4)); bW.write(blob.tobytes(), 0); bW.sync(TO)
n_arena = P.act_elems; bC = pyxrt.bo(dev, n_arena * 2, pyxrt.bo.host_only, k.group_id(5))
mp = bC.map(); dev16 = np.frombuffer(mp, dtype=np.uint16, count=n_arena)
streams = {}
for a, b in P.segments:
    arr = np.fromfile(os.path.join(sdir, f"seg{a}_{b}.bin"), dtype=np.uint8); bo = pyxrt.bo(dev, arr.nbytes, pyxrt.bo.cacheable, k.group_id(1)); bo.write(arr, 0); bo.sync(TO); streams[(a, b)] = (bo, arr.nbytes)

def rng_region(tensor):
    s = P.slots[tensor]; r = P.regions[s.region]; return r["base"], r["pix"] * r["pitch"]
def src_ranges(hp):
    return [] if hp.kind == 'planes_img' else [rng_region(hp.src)]
def dst_ranges(hp):
    if hp.kind.startswith("planes"):
        w = len(P.slots[hp.src].li); n = hp.info["pix"] * w; return [(hp.info["E"], n), (hp.info["O"], n)]
    return [rng_region(hp.dst)]
def put_image_planes(hp, img):
    info = hp.info; H = info["level"]; Wp = H + 2; bits = plan.bf16_bits(img)
    E = dev16[info["E"]: info["E"] + info["pix"] * 32].reshape(info["pix"], 32)[:(H // 2) * Wp].reshape(H // 2, Wp, 32)
    O = dev16[info["O"]: info["O"] + info["pix"] * 32].reshape(info["pix"], 32)[:(H // 2 + 1) * Wp].reshape(H // 2 + 1, Wp, 32)
    E[:, 1:H + 1, :3] = bits[0::2]; O[1:, 1:H + 1, :3] = bits[1::2]
    for off in (info["E"], info["O"]): bC.sync(TO, info["pix"] * 64, off * 2)
def pull(rs):   # device -> host fp32 for these ranges
    for off, n in rs:
        bC.sync(FROM, n * 2, off * 2); ex.arena[off:off + n] = plan.from_bf16_bits(dev16[off:off + n])
def push(rs):
    for off, n in rs:
        dev16[off:off + n] = plan.bf16_bits(ex.arena[off:off + n]); bC.sync(TO, n * 2, off * 2)
def pull_all_heads():
    rs = [rng_region(t) for t in heads]; pull(rs)

NOCLEAR = bool(os.environ.get('NOCLEAR')); DUMP = os.environ.get('DUMP')
dev16[:] = 0; bC.sync(TO)
ious, ds, nref = [], [], 0; CPU = {'frame': [], 'wait': [], 'proc': []}; wall = []
seg_t = {s: [] for s in P.segments}; T = {"layer0": [], "host": [], "push0": [], "device": []}
for pth in IMGS:
    im = cv2.cvtColor(cv2.imread(pth), cv2.COLOR_BGR2RGB); x = (cv2.resize(im, (320, 320)).astype(np.float32) / 255.0).transpose(2, 0, 1)[None].copy()
    c_frame0 = time.thread_time(); p_frame0 = time.process_time(); w_frame0 = time.perf_counter(); cwait = 0.0
    if not NOCLEAR: dev16[:] = 0; bC.sync(TO); ex.arena[:] = 0
    img = np.ascontiguousarray(x[0].transpose(1, 2, 0)); T["layer0"].append(0.0); T["push0"].append(0.0)
    th = tdev = 0.0; steps = P.steps; i = 0
    while i < len(steps):
        st = steps[i]
        if st[0] == "special": i += 1; continue
        if st[0] == "host":
            t0 = time.perf_counter(); hp = st[1]
            if hp.kind == 'planes_img': put_image_planes(hp, img)
            else: pull(src_ranges(hp)); (ex.planes if hp.kind.startswith("planes") else ex.host_map)(hp); push(dst_ranges(hp))
            th += time.perf_counter() - t0; i += 1; continue
        j = i
        while j < len(steps) and steps[j][0] == "layer": j += 1
        seg = (steps[i][1], steps[j - 1][1] + 1)
        t0 = time.perf_counter(); c0 = time.thread_time(); r = k(3, streams[seg][0], streams[seg][1], bA, bW, bC); r.wait(); cwait += time.thread_time() - c0; d = time.perf_counter() - t0; seg_t[seg].append(d); tdev += d; i = j
    t0 = time.perf_counter(); pull_all_heads(); th += time.perf_counter() - t0
    T["host"].append(th); T["device"].append(tdev)
    feed = {h.name: ex.get(h.name).transpose(2, 0, 1)[None] for h in head.get_inputs()}
    out = head.run(None, feed)[0]
    CPU['frame'].append(time.thread_time() - c_frame0); CPU['proc'].append(time.process_time() - p_frame0); CPU['wait'].append(cwait); wall.append(time.perf_counter() - w_frame0)
    if DUMP: np.save(f"{DUMP}_{len(wall)}.npy", out)
    ref = full.run(None, {"images": x})[0]
    r = postproc.dets(ref, 0.6); i_, d_ = postproc.match_stats(r, postproc.dets(out, 0.3)); ious += i_; ds += d_; nref += len(r)
ious, ds = np.array(ious), np.array(ds)
print(f"{len(IMGS)} frames; reference detections (>= 0.6): {nref}")
if nref: print(f"  matched IoU>0.5: {int((ious > 0.5).sum())}/{nref}; IoU mean {ious.mean():.3f} min {ious.min():.3f}; |score delta| mean {ds.mean():.3f} max {ds.max():.3f}")
med = {k_: np.median(v) * 1e3 for k_, v in T.items()}
print(f"median ms/frame: device {med['device']:.1f} | host passes+syncs (numpy, incl. head readback) {med['host']:.1f} | layer 0 on CPU (numpy fp64 loop) {med['layer0']:.0f} | layer-0 push {med['push0']:.1f}")
print(f"per frame (median): wall {np.median(wall)*1e3:.1f} ms | main-thread CPU {np.median(CPU['frame'])*1e3:.1f} core-ms (whole process {np.median(CPU['proc'])*1e3:.1f}) (layer 0 + host passes + head decode + waits) | of which during the device waits {np.median(CPU['wait'])*1e3:.1f} core-ms | clear per frame: {not NOCLEAR}")
