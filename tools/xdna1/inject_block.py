"""Inject-mode bring-up harness for the 80x80 block (/m/model.2) on real weights and a real frame.

inject: for every layer, the host writes the golden (ORT fp32, rounded to bf16) activations into every region the layer reads, zeroes the layer's own output channels, runs ONLY that
layer (its own instruction stream, same xclbin and context) and compares its output with a float64 reference built from the golden inputs and the bf16 weights; it also checks that nothing
outside the layer's output channels changed and that every non-data position is exactly zero.
chain: one dispatch for the whole block from the golden input X only; each layer is compared against the reference fed by the device's previous layer, and the block output against ORT.
usage: inject_block.py XCLBIN CHAIN_INSTS L0_INSTS L1_INSTS L2_INSTS L3_INSTS   (env MODEL, IMAGE)
"""
import os, sys, time
import numpy as np
import onnx, onnxruntime as ort, cv2, pyxrt
from onnx import helper, numpy_helper, TensorProto
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan, block_plan

xb, chain_ins = sys.argv[1], sys.argv[2]; seg_ins = sys.argv[3:7]
MODEL = os.environ.get("MODEL", "/model/yolov9-s-v22-best_320.onnx"); IMAGE = os.environ.get("IMAGE", "/images/000000000139.jpg")
bp = block_plan.model2_plan(); specs = bp["specs"]; m = bp["m"]; PIX = bp["pix"]
g = plan.geo(block_plan.LEVEL, block_plan.LAY); Wp, O = g["Wp"], g["O"]; H = block_plan.LEVEL
# ---- real weights and golden activations --------------------------------------------------------------------------------
mdl = onnx.load(MODEL); gr = mdl.graph; init = {i.name: numpy_helper.to_array(i) for i in gr.initializer}
convs = [n for n in gr.node if n.op_type == "Conv" and n.name.startswith("/m/model.2/")]
assert len(convs) == 4, [c.name for c in convs]
sig = {n.input[0]: n for n in gr.node if n.op_type == "Sigmoid"}
act_of = {}
for n in gr.node:
    if n.op_type == "Mul":
        for a in n.input:
            if a in sig and sig[a].output[0] in n.input: act_of[a] = n.output[0]
act_names = [act_of[c.output[0]] for c in convs]; in_name = convs[0].input[0]
W = [(init[c.input[1]].astype(np.float32), init[c.input[2]].astype(np.float32)) for c in convs]
ext = onnx.ModelProto(); ext.CopyFrom(mdl)
for t in [in_name] + act_names: ext.graph.output.append(helper.make_tensor_value_info(t, TensorProto.FLOAT, None))
so = ort.SessionOptions(); so.log_severity_level = 3
sess = ort.InferenceSession(ext.SerializeToString(), so, providers=["CPUExecutionProvider"])
im = cv2.cvtColor(cv2.imread(IMAGE), cv2.COLOR_BGR2RGB); x = (cv2.resize(im, (320, 320)).astype(np.float32) / 255.0).transpose(2, 0, 1)[None].copy()
outs = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, {"images": x})))
hwc = lambda t: plan.bf16(outs[t][0].transpose(1, 2, 0))
Xg, Yg, Ag, Bg, Og = hwc(in_name), hwc(act_names[0]), hwc(act_names[1]), hwc(act_names[2]), hwc(act_names[3])
# ---- device ----------------------------------------------------------------------------------------------------------------
dev = pyxrt.device(0); S = pyxrt.xclBOSyncDirection
xcl = pyxrt.xclbin(xb); dev.register_xclbin(xcl); ctx = pyxrt.hw_context(dev, xcl.get_uuid()); k = pyxrt.kernel(ctx, xcl.get_kernels()[0].get_name())
def stream(path):
    a = np.fromfile(path, dtype=np.uint8); b = pyxrt.bo(dev, a.nbytes, pyxrt.bo.cacheable, k.group_id(1)); b.write(a, 0); b.sync(S.XCL_BO_SYNC_BO_TO_DEVICE); return b, a.nbytes
chain, segs = stream(chain_ins), [stream(p) for p in seg_ins]
blob = np.concatenate([plan.pack_weights(sp.kind, w, b, sp.Cin, sp.N) for sp, (w, b) in zip(specs, W)])
assert blob.size == bp["w_elems"], (blob.size, bp["w_elems"])
bA = pyxrt.bo(dev, bp["a_elems"] * 2, pyxrt.bo.host_only, k.group_id(3)); bA.write(bytes(bp["a_elems"] * 2), 0); bA.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
bW = pyxrt.bo(dev, blob.size * 2, pyxrt.bo.host_only, k.group_id(4)); bW.write(blob.tobytes(), 0); bW.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
bC = pyxrt.bo(dev, bp["act_elems"] * 2, pyxrt.bo.host_only, k.group_id(5))
yy, xx = np.meshgrid(np.arange(H), np.arange(H), indexing="ij"); data_pix = (O + yy * Wp + xx).reshape(-1)
nd = np.ones(PIX, bool); nd[data_pix] = False
def put(img, arr, base, P, c0, level_map):
    """write a (H, H, C) map into the host image of ACT: pixel (y, x) channel c at base + (O + y*Wp + x) * P + c0 + c"""
    c = level_map.shape[2]
    view = img[base: base + PIX * P].reshape(PIX, P); view[data_pix, c0:c0 + c] = plan.bf16_bits(level_map).reshape(-1, c)
def get(arr, base, P, c0, c):
    return plan.from_bf16_bits(arr[base: base + PIX * P].reshape(PIX, P)[:, c0:c0 + c])
def run(stream_bo):
    r = k(3, stream_bo[0], stream_bo[1], bA, bW, bC); r.wait(); bC.sync(S.XCL_BO_SYNC_BO_FROM_DEVICE)
    return np.frombuffer(bC.read(bp["act_elems"] * 2, 0), dtype=np.uint16).copy()
IN, CAT, OUT = bp["IN"], bp["CAT"], bp["OUT"]
def golden_image(zero_layer=None, upstream_only=False):
    img = np.zeros(bp["act_elems"], np.uint16)
    put(img, None, IN, 64, 0, Xg)
    if not upstream_only:
        put(img, None, CAT, 128, 0, Yg); put(img, None, CAT, 128, 64, Ag); put(img, None, CAT, 128, 96, Bg)
    return img
def clear_channels(img, sp):
    P, c0, base, nreal = sp.out_P, sp.out_c0, sp.out_base, sp.Nreal
    v = img[base: base + PIX * P].reshape(PIX, P); v[:, c0:c0 + nreal] = 0
refs_in = [Xg, Yg[:, :, 32:64], Ag, np.concatenate([Yg, Ag, Bg], axis=2)]
golden_out = [Yg, Ag, Bg, Og]
print(f"real weights, real frame ({os.path.basename(IMAGE)}): level {H}x{H}, shared-border layout, Wp {Wp}, {PIX} pixels per map, m = {m}")
ok = True
for l, sp in enumerate(specs):
    w, b = W[l]
    ref = plan.golden_layer(sp.kind, refs_in[l], w, b, 1)                      # float64 reference from the GOLDEN inputs
    img = golden_image(); clear_channels(img, sp)
    bC.write(img.tobytes(), 0); bC.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
    after = run(segs[l])
    got = get(after, sp.out_base, sp.out_P, sp.out_c0, sp.Nreal)[data_pix].reshape(H, H, sp.Nreal)
    e = np.abs(got - ref) / (np.abs(ref).max() + 1e-9)
    # nothing outside this layer's output channels may change, and its non-data positions / pad channels must be zero
    changed = after != img
    own = np.zeros(bp["act_elems"], bool); v = own[sp.out_base: sp.out_base + PIX * sp.out_P].reshape(PIX, sp.out_P); v[:, sp.out_c0:sp.out_c0 + sp.Nreal] = True
    stray = int(np.count_nonzero(changed & ~own & (np.arange(bp["act_elems"]) < bp["SINK"])))
    own_nd = get(after, sp.out_base, sp.out_P, sp.out_c0, sp.Nreal)[nd]; nz = int(np.count_nonzero(own_nd))
    vs_ort = np.abs(got - golden_out[l]).max() / (np.abs(golden_out[l]).max() + 1e-9)
    print(f"inject L{l} {sp.kind} Cin {sp.Cin:3d} -> {sp.Nreal:2d}: max rel err vs reference {e.max():.1e} | vs ORT fp32 {vs_ort:.1e} | stray writes {stray} | non-zero at border/spill {nz}")
    ok &= bool(e.max() < 1e-2 and stray == 0 and nz == 0)
# ---- chain: one dispatch from X only -------------------------------------------------------------------------------------------
img = golden_image(upstream_only=True); bC.write(img.tobytes(), 0); bC.sync(S.XCL_BO_SYNC_BO_TO_DEVICE)
after = run(chain)
dY = get(after, CAT, 128, 0, 64)[data_pix].reshape(H, H, 64); dA = get(after, CAT, 128, 64, 32)[data_pix].reshape(H, H, 32)
dB = get(after, CAT, 128, 96, 32)[data_pix].reshape(H, H, 32); dO = get(after, OUT, 64, 0, 64)[data_pix].reshape(H, H, 64)
chain_in = [Xg, dY[:, :, 32:64], dA, np.concatenate([dY, dA, dB], axis=2)]; dev_out = [dY, dA, dB, dO]
msgs = []
for l, sp in enumerate(specs):
    ref = plan.golden_layer(sp.kind, chain_in[l], W[l][0], W[l][1], 1)
    msgs.append(f"L{l} {np.abs(dev_out[l] - ref).max() / (np.abs(ref).max() + 1e-9):.1e}")
print("chain (device outputs feed forward), per-layer rel err vs reference fed by the device's previous layer:", " | ".join(msgs))
print(f"chain block output vs ORT fp32: {np.abs(dO - Og).max() / np.abs(Og).max():.1e} (cumulative bf16 drift)")
nz_all = int(np.count_nonzero(get(after, OUT, 64, 0, 64)[nd])) + int(np.count_nonzero(get(after, CAT, 128, 0, 128)[nd]))
print(f"chain: non-zero values at border/garbage/spill positions of the concat and output maps: {nz_all}")
good = [np.array_equal(run(chain), after) for _ in range(20)]
print(f"chain determinism: {sum(good)}/20 identical re-runs (arena not re-zeroed between runs)")
t = []
for _ in range(40):
    a = time.perf_counter(); r = k(3, chain[0], chain[1], bA, bW, bC); r.wait(); t.append(time.perf_counter() - a)
print(f"block (4 layers, 80x80) in one dispatch: sync p50 {np.percentile(t,50)*1e6:.0f} us, min {np.min(t)*1e6:.0f} us")
print("RESULT:", "PASS" if ok else "FAIL (inject mode)")
