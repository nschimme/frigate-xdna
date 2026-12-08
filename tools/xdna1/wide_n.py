import sys, collections, onnx
from onnx import shape_inference
m = shape_inference.infer_shapes(onnx.load(sys.argv[1])); g = m.graph
init = {i.name: i for i in g.initializer}
rows = collections.Counter(); tot = collections.Counter()
for n in g.node:
    if n.op_type != "Conv": continue
    w = list(init[n.input[1]].dims); a = {x.name: x for x in n.attribute}
    if w[0] == 1 and w[1] == 16: continue
    kk = f"{w[2]}x{w[3]}" + (" s2" if "strides" in a and list(a["strides"].ints) == [2, 2] else "")
    N = w[0]; Np = -(-N // 128) * 128; R = Np // 128
    tot[kk] += 1
    if R > 1: rows[(kk, N, Np, R)] += 1
print("layers by kind:", dict(tot))
print("layers needing >1 n-pass (N_pad > 128):")
for (kk, N, Np, R), c in sorted(rows.items()): print(f"  {kk:7s} N={N:4d} -> N_pad={Np:4d} (R={R}): {c} layers")
print("3x3 (any stride) layers with R > 1:", sum(c for (kk, N, Np, R), c in rows.items() if kk.startswith("3x3")))
print("1x1 layers with R > 1:", sum(c for (kk, N, Np, R), c in rows.items() if kk.startswith("1x1")))
