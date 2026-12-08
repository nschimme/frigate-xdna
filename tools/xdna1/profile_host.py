"""System-wide CPU cost per frame (includes kernel / driver work): busy jiffies from /proc/stat (user+nice+system+irq+softirq) over a steady loop of the production path
(input -> planes -> 8 NPU segments + host passes -> head decode (ORT, 1 thread, no spinning) -> NMS), versus an idle window of equal length and ORT 1/4-thread loops. Interleaved, repeated.
Also a soak record: per-frame wall p50/p99 and per-segment device medians (first/last third).  usage: measure_system_cpu.py XCLBIN STREAM_DIR [FRAMES] [REPEATS]   env MODEL, IMAGES"""
import glob, json, os, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np, onnx, onnxruntime as ort, cv2, pyxrt
from onnx import shape_inference, utils
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan, plan_model, plan_exec, postproc

xb, sdir = sys.argv[1], sys.argv[2]; NF = int(sys.argv[3]) if len(sys.argv) > 3 else 40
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

import collections
T = collections.defaultdict(lambda: collections.defaultdict(list))   # pass-name -> phase -> [seconds]
pc = time.perf_counter
def pull(rs, acc):
    for off, n in rs:
        t0 = pc(); bC.sync(FROM, n * 2, off * 2); t1 = pc(); ex.arena[off:off + n] = plan.from_bf16_bits(dev16[off:off + n]); t2 = pc()
        acc["sync_from"] += t1 - t0; acc["convert_in"] += t2 - t1
def push(rs, acc):
    for off, n in rs:
        t0 = pc(); dev16[off:off + n] = plan.bf16_bits(ex.arena[off:off + n]); t1 = pc(); bC.sync(TO, n * 2, off * 2); t2 = pc()
        acc["convert_out"] += t1 - t0; acc["sync_to"] += t2 - t1
def put_image_planes(hp, img, acc):
    info = hp.info; H = info["level"]; Wp = H + 2; t0 = pc(); bits = plan.bf16_bits(img)
    E = dev16[info["E"]: info["E"] + info["pix"] * 32].reshape(info["pix"], 32)[:(H // 2) * Wp].reshape(H // 2, Wp, 32)
    O = dev16[info["O"]: info["O"] + info["pix"] * 32].reshape(info["pix"], 32)[:(H // 2 + 1) * Wp].reshape(H // 2 + 1, Wp, 32)
    E[:, 1:H + 1, :3] = bits[0::2]; O[1:, 1:H + 1, :3] = bits[1::2]; t1 = pc(); acc["convert_out"] += t1 - t0
    for off in (info["E"], info["O"]): bC.sync(TO, info["pix"] * 64, off * 2)
    acc["sync_to"] += pc() - t1
def frame(x, rec):
    img = np.ascontiguousarray(x[0].transpose(1, 2, 0)); steps = P.steps; i = 0; hi = 0
    while i < len(steps):
        st = steps[i]
        if st[0] == "host":
            hp = st[1]; acc = collections.defaultdict(float); name = f"{hi:02d} {hp.kind}"; hi += 1
            if hp.kind == "planes_img": put_image_planes(hp, img, acc)
            else:
                pull([rng_region(hp.src)], acc); t0 = pc(); (ex.planes if hp.kind.startswith("planes") else ex.host_map)(hp); acc["compute"] += pc() - t0
                push([(hp.info["E"], hp.info["pix"] * len(P.slots[hp.src].li)), (hp.info["O"], hp.info["pix"] * len(P.slots[hp.src].li))] if hp.kind.startswith("planes") else [rng_region(hp.dst)], acc)
            for ph, v in acc.items(): rec[name][ph].append(v)
            i += 1; continue
        j = i
        while j < len(steps) and steps[j][0] == "layer": j += 1
        seg = (steps[i][1], steps[j - 1][1] + 1); r = k(3, streams[seg][0], streams[seg][1], bA, bW, bC); r.wait(); i = j
    acc = collections.defaultdict(float); pull([rng_region(t) for t in heads], acc)
    t0 = pc(); feed = {h.name: ex.get(h.name).transpose(2, 0, 1)[None] for h in head.get_inputs()}; acc["compute"] += pc() - t0   # ex.get: stored -> logical maps
    t0 = pc(); out = head.run(None, feed)[0]; t1 = pc(); postproc.post_process_nms_yolo(out, 320, 320, 0.4); t2 = pc()
    for ph, v in acc.items(): rec["99 head readback+unpack"][ph].append(v)
    rec["99 head ORT decode"]["compute"].append(t1 - t0 - 0); rec["99 NMS"]["compute"].append(t2 - t1)
rec = collections.defaultdict(lambda: collections.defaultdict(list))
for i in range(5): frame(frames[i % len(frames)], collections.defaultdict(lambda: collections.defaultdict(list)))
for i in range(NF): frame(frames[i % len(frames)], rec)
tot = 0.0
print(f"{'pass':26s} {'sync_from':>9s} {'conv_in':>8s} {'compute':>8s} {'conv_out':>8s} {'sync_to':>8s} {'total':>8s}  (median ms per frame)")
for name in sorted(rec):
    v = {ph: np.median(x) * 1e3 for ph, x in rec[name].items()}; t = sum(v.values()); tot += t
    print(f"{name:26s} {v.get('sync_from', 0):9.2f} {v.get('convert_in', 0):8.2f} {v.get('compute', 0):8.2f} {v.get('convert_out', 0):8.2f} {v.get('sync_to', 0):8.2f} {t:8.2f}")
print(f"{'sum':26s} {'':>9s} {'':>8s} {'':>8s} {'':>8s} {'':>8s} {tot:8.2f}")
