"""System-wide CPU cost per frame (includes kernel / driver work): busy jiffies from /proc/stat (user+nice+system+irq+softirq) over a steady loop of the production path
(input -> planes -> 8 NPU segments + host passes -> head decode (ORT, 1 thread, no spinning) -> NMS), versus an idle window of equal length and ORT 1/4-thread loops. Interleaved, repeated.
Also a soak record: per-frame wall p50/p99 and per-segment device medians (first/last third).  usage: measure_system_cpu.py XCLBIN STREAM_DIR [FRAMES] [REPEATS]   env MODEL, IMAGES"""
import glob, json, os, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np, onnx, onnxruntime as ort, cv2, pyxrt
from onnx import shape_inference, utils
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan, plan_model, plan_exec, postproc, hostpass

xb, sdir = sys.argv[1], sys.argv[2]; NF = int(sys.argv[3]) if len(sys.argv) > 3 else 300; REP = int(sys.argv[4]) if len(sys.argv) > 4 else 3
MODEL = os.environ.get("MODEL", "/model/yolov9-s-v22-best_320.onnx"); IMGS = sorted(glob.glob(os.path.join(os.environ.get("IMAGES", "/images"), "*.jpg")))[:8]
model = shape_inference.infer_shapes(onnx.load(MODEL)); P = plan_model.build(model, 128); assert not plan_model.check(P)
ex = plan_exec.Exec(P, model, fp32=False)
heads = [l.out_tensor for l in P.layers if l.spec.mode == 0]; utils.extract_model(MODEL, "/tmp/head.onnx", heads, ["output"])
def sess(path, th):
    so = ort.SessionOptions(); so.log_severity_level = 3; so.intra_op_num_threads = th; so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
head = sess("/tmp/head.onnx", 1); ort1 = sess(MODEL, 1); ort4 = sess(MODEL, 4)
frames = []
for p in IMGS:
    im = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB); frames.append((cv2.resize(im, (320, 320)).astype(np.float32) / 255.0).transpose(2, 0, 1)[None].copy())
dev = pyxrt.device(0); S = pyxrt.xclBOSyncDirection; TO, FROM = S.XCL_BO_SYNC_BO_TO_DEVICE, S.XCL_BO_SYNC_BO_FROM_DEVICE
xcl = pyxrt.xclbin(xb); dev.register_xclbin(xcl); ctx = pyxrt.hw_context(dev, xcl.get_uuid()); k = pyxrt.kernel(ctx, xcl.get_kernels()[0].get_name())
blob = plan_model.weights_blob(P)
bA = pyxrt.bo(dev, P.a_elems * 2, pyxrt.bo.host_only, k.group_id(3)); bA.write(bytes(P.a_elems * 2), 0); bA.sync(TO)
bW = pyxrt.bo(dev, blob.size * 2, pyxrt.bo.host_only, k.group_id(4)); bW.write(blob.tobytes(), 0); bW.sync(TO)
n_arena = P.act_elems; bC = pyxrt.bo(dev, n_arena * 2, pyxrt.bo.host_only, k.group_id(5)); dev16 = np.frombuffer(bC.map(), dtype=np.uint16, count=n_arena)
dev16[:] = 0; bC.sync(TO)                                                  # zeroed ONCE, never per frame
streams = {}
for a, b in P.segments:
    arr = np.fromfile(os.path.join(sdir, f"seg{a}_{b}.bin"), dtype=np.uint8); bo = pyxrt.bo(dev, arr.nbytes, pyxrt.bo.cacheable, k.group_id(1)); bo.write(arr, 0); bo.sync(TO); streams[(a, b)] = (bo, arr.nbytes)
rng_region = lambda t: (P.regions[P.slots[t].region]["base"], P.regions[P.slots[t].region]["pix"] * P.regions[P.slots[t].region]["pitch"])
def pull(rs):
    for off, n in rs: bC.sync(FROM, n * 2, off * 2); ex.arena[off:off + n] = plan.from_bf16_bits(dev16[off:off + n])
def push(rs):
    for off, n in rs: dev16[off:off + n] = plan.bf16_bits(ex.arena[off:off + n]); bC.sync(TO, n * 2, off * 2)
def put_image_planes(hp, img):
    info = hp.info; H = info["level"]; Wp = H + 2; bits = plan.bf16_bits(img)
    E = dev16[info["E"]: info["E"] + info["pix"] * 32].reshape(info["pix"], 32)[:(H // 2) * Wp].reshape(H // 2, Wp, 32)
    O = dev16[info["O"]: info["O"] + info["pix"] * 32].reshape(info["pix"], 32)[:(H // 2 + 1) * Wp].reshape(H // 2 + 1, Wp, 32)
    E[:, 1:H + 1, :3] = bits[0::2]; O[1:, 1:H + 1, :3] = bits[1::2]
    for off in (info["E"], info["O"]): bC.sync(TO, info["pix"] * 64, off * 2)
seg_log = {s: [] for s in P.segments}; walls = []; last_out = [None]
def frame(x):
    img = np.ascontiguousarray(x[0].transpose(1, 2, 0)); steps = P.steps; i = 0
    while i < len(steps):
        st = steps[i]
        if st[0] == "host":
            hp = st[1]
            if hp.kind == "planes_img": put_image_planes(hp, img)
            else: pull([rng_region(hp.src)]); (ex.planes if hp.kind.startswith("planes") else ex.host_map)(hp); push([(hp.info["E"], hp.info["pix"] * len(P.slots[hp.src].li)), (hp.info["O"], hp.info["pix"] * len(P.slots[hp.src].li))] if hp.kind.startswith("planes") else [rng_region(hp.dst)])
            i += 1; continue
        j = i
        while j < len(steps) and steps[j][0] == "layer": j += 1
        seg = (steps[i][1], steps[j - 1][1] + 1); t0 = time.perf_counter(); r = k(3, streams[seg][0], streams[seg][1], bA, bW, bC); r.wait(); seg_log[seg].append(time.perf_counter() - t0); i = j
    pull([rng_region(t) for t in heads])
    out = head.run(None, {h.name: ex.get(h.name).transpose(2, 0, 1)[None] for h in head.get_inputs()})[0]
    last_out[0] = postproc.post_process_nms_yolo(out, 320, 320, 0.4)
HP = hostpass.HostPasses(P, dev16)
def dst_rngs(hp):
    if hp.kind.startswith("planes"):
        n = hp.info["pix"] * (32 if hp.kind == "planes_img" else len(P.slots[hp.src].li)); return [(hp.info["E"], n), (hp.info["O"], n)]
    return [rng_region(hp.dst)]
def frame_native(x, want_out=False):
    img = np.ascontiguousarray(x[0].transpose(1, 2, 0)); steps = P.steps; i = 0
    while i < len(steps):
        st = steps[i]
        if st[0] == "host":
            hp = st[1]
            if hp.kind != "planes_img":
                off, n = rng_region(hp.src); bC.sync(FROM, n * 2, off * 2)
            HP.run(hp, img)
            for off, n in dst_rngs(hp): bC.sync(TO, n * 2, off * 2)
            i += 1; continue
        j = i
        while j < len(steps) and steps[j][0] == "layer": j += 1
        seg = (steps[i][1], steps[j - 1][1] + 1); r = k(3, streams[seg][0], streams[seg][1], bA, bW, bC); r.wait(); i = j
    for t in heads: off, n = rng_region(t); bC.sync(FROM, n * 2, off * 2)
    out = head.run(None, {h.name: HP.unpack(h.name) for h in head.get_inputs()})[0]
    d = postproc.post_process_nms_yolo(out, 320, 320, 0.4)
    return (out, d) if want_out else None
def kt_ticks():
    """CPU ticks of all kernel threads (children of kthreadd: kworker, ksoftirqd, irq/*, ...) -- needs a shared pid namespace (podman --pid=host)"""
    tot = 0
    for d in os.listdir("/proc"):
        if not d.isdigit(): continue
        try:
            st = open(f"/proc/{d}/stat").read(); r = st.rindex(")"); f = st[r + 2:].split()
            if int(f[1]) == 2: tot += int(f[11]) + int(f[12])          # ppid == 2 (kthreadd); utime + stime
        except (OSError, ValueError, IndexError): pass
    return tot
def own():
    t = os.times(); return t.user + t.system
def snap(): return (kt_ticks() * 10.0, own() * 1000.0)                  # ms
def run(label, fn, n):
    for i in range(10): fn(frames[i % len(frames)])
    s0, t0 = snap(), time.perf_counter()
    for i in range(n): fn(frames[i % len(frames)])
    s1 = snap(); return (s1[0] - s0[0], s1[1] - s0[1]), time.perf_counter() - t0
def idle(dur):
    s0, t0 = snap(), time.perf_counter(); time.sleep(dur); s1 = snap(); return (s1[0] - s0[0]) / (time.perf_counter() - t0)
# detection check of the native path against ORT fp32
ious, ds, nref = [], [], 0
for x in frames:
    out, _ = frame_native(x, True); ref = ort1.run(None, {"images": x})[0]
    r = postproc.dets(ref, 0.6); i_, d_ = postproc.match_stats(r, postproc.dets(out, 0.3)); ious += i_; ds += d_; nref += len(r)
print(f"native path vs ORT fp32 on {len(frames)} frames: {int((np.array(ious) > 0.5).sum())}/{nref} reference detections matched, IoU mean {np.mean(ious):.3f} min {np.min(ious):.3f}, |score delta| max {np.max(ds):.3f}")
res = {"npu": [], "native": [], "ort1": [], "ort4": []}
for rep in range(REP):
    for label, fn in (("npu", lambda x: frame(x)), ("native", frame_native), ("ort1", lambda x: ort1.run(None, {"images": x})), ("ort4", lambda x: ort4.run(None, {"images": x}))):
        ir = idle(5.0)
        (kt, me), wall = run(label, fn, NF); kt_net = (kt - ir * wall) / NF; me = me / NF
        res[label].append((me, kt_net, wall / NF * 1e3)); print(f"rep {rep} {label:5s}: own process {me:6.1f} core-ms/frame | kernel threads net {kt_net:6.2f} core-ms/frame (idle kthread rate {ir:5.1f} ms/s) | wall {wall / NF * 1e3:5.1f} ms/frame", flush=True)
print("== medians over", REP, "repeats ==")
for label in ("npu", "native", "ort1", "ort4"):
    print(f"  {label:6s}: own process {np.median([a for a, _, _ in res[label]]):6.1f} core-ms + kernel threads {np.median([b for _, b, _ in res[label]]):5.2f} core-ms per frame; wall {np.median([c for _, _, c in res[label]]):5.1f} ms")
print("== soak (NPU path, all repeats) ==")
for s, v in seg_log.items():
    v = np.array(v) * 1e3; t = len(v) // 3; print(f"  segment {s[0]:3d}..{s[1]:3d}: median {np.median(v):6.2f} ms, p99 {np.percentile(v, 99):6.2f}; first third {np.median(v[:t]):6.2f} last third {np.median(v[-t:]):6.2f}")
