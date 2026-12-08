"""Native host passes vs the numpy executor: random bf16 sources, zeroed destinations, every host pass and head unpack of the real plan must match bit for bit
(whole destination ranges are compared, so stray writes show up too).  env MODEL"""
import os, sys
import numpy as np, onnx
from onnx import shape_inference
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan, plan_model, plan_exec, hostpass

MODEL = os.environ.get("MODEL", "/model/yolov9-s-v22-best_320.onnx")
model = shape_inference.infer_shapes(onnx.load(MODEL)); P = plan_model.build(model, 128)
rng = np.random.default_rng(1); bad = 0
def region(t): s = P.slots[t]; r = P.regions[s.region]; return r["base"], r["pix"] * r["pitch"]
def dst_ranges(hp):
    if hp.kind.startswith("planes"):
        n = hp.info["pix"] * (32 if hp.kind == "planes_img" else len(P.slots[hp.src].li)); return [(hp.info["E"], n), (hp.info["O"], n)]
    return [region(hp.dst)]
for hp in [st[1] for st in P.steps if st[0] == "host"]:
    img = rng.standard_normal((320, 320, 3)).astype(np.float32)
    n_src = 0 if hp.kind == "planes_img" else region(hp.src)[1]
    src = plan.bf16(rng.standard_normal(n_src).astype(np.float32) * 3) if n_src else None
    ex = plan_exec.Exec(P, model, fp32=False); ex.arena[:] = 0; a16 = np.zeros(P.act_elems + 8192, np.uint16)
    if src is not None:
        off, n = region(hp.src); ex.arena[off:off + n] = src; a16[off:off + n] = plan.bf16_bits(src)
    if hp.kind == "planes_img": ex.img = img; ex.planes_img(hp)
    else: (ex.planes if hp.kind.startswith("planes") else ex.host_map)(hp)
    hostpass.HostPasses(P, a16).run(hp, img)
    ok = True; mask = np.ones(len(a16), bool)
    for off, n in dst_ranges(hp):
        mask[off:off + n] = False
        got = plan.from_bf16_bits(a16[off:off + n]); w = ex.arena[off:off + n]
        if not np.array_equal(got, w): ok = False; print("   mismatch", hp.kind, off, n, int((got != w).sum()), "of", n)
    if src is not None: mask[region(hp.src)[0]: region(hp.src)[0] + n_src] = False
    if a16[mask].any(): ok = False; print("   stray writes", hp.kind)
    bad += not ok; print(f"{hp.kind:11s} {hp.src[-30:]:30s} -> {'ok' if ok else 'MISMATCH'}")
# head unpack
ex = plan_exec.Exec(P, model, fp32=False); a16 = np.zeros(P.act_elems + 8192, np.uint16); hpx = hostpass.HostPasses(P, a16)
for t in [l.out_tensor for l in P.layers if l.spec.mode == 0]:
    off, n = region(t); v = plan.bf16(rng.standard_normal(n).astype(np.float32)); a16[off:off + n] = plan.bf16_bits(v); ex.arena[off:off + n] = v
    ok = np.array_equal(hpx.unpack(t), ex.get(t).transpose(2, 0, 1)[None]); bad += not ok; print("unpack", t[-34:], "ok" if ok else "MISMATCH")
print("RESULT:", "PASS" if not bad else f"{bad} FAILED")
