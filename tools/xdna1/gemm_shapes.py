import sys, collections, numpy as np, onnx
from onnx import shape_inference
m = shape_inference.infer_shapes(onnx.load(sys.argv[1])); g = m.graph
sh = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(g.value_info)+list(g.output)+list(g.input)}
init = {i.name: i for i in g.initializer}
rows = []
for n in g.node:
    if n.op_type != "Conv": continue
    w = list(init[n.input[1]].dims); a = {x.name: x for x in n.attribute}
    grp = a["group"].i if "group" in a else 1
    o = sh[n.output[0]]
    M_ = o[2]*o[3]; K_ = (w[1]*w[2]*w[3]); N_ = w[0]
    rows.append((M_, K_, N_, grp, tuple(w[2:])))
tot = sum(2*M_*K_*N_ for M_, K_, N_, g_, k in rows)
print(f"convs {len(rows)}  total GEMM GFLOP/frame {tot/1e9:.2f}")
byM = collections.Counter(); fl = collections.Counter()
for M_, K_, N_, g_, k in rows:
    byM[M_] += 1; fl[M_] += 2*M_*K_*N_
print("GEMM rows M=H*W : count, GFLOP")
for M_ in sorted(byM, reverse=True): print(f"  M={M_:6d}: {byM[M_]:3d} convs, {fl[M_]/1e9:5.2f} GFLOP")
print("grouped/depthwise convs:", [(M_, K_, N_, g_) for M_, K_, N_, g_, k in rows if g_ > 1])
small = [r for r in rows if r[0]*r[2] < 64*64]
print("convs whose output (M*N) < 4096 elements:", len(small))
for eff in (0.25, 0.5, 0.75):
    print(f"est compute at {eff:.0%} of 1.28 TOPS: {tot/(1.28e12*eff)*1e3:.1f} ms")
