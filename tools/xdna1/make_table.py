import sys, onnx
from onnx import shape_inference
m = shape_inference.infer_shapes(onnx.load(sys.argv[1])); g = m.graph
TM = int(sys.argv[2]); BLK = int(sys.argv[3])  # M rounding (m*4), N rounding handled below
sh = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(g.value_info)+list(g.output)+list(g.input)}
init = {i.name: i for i in g.initializer}
up = lambda x, q: -(-x // q) * q
rows = []
for nd in g.node:
    if nd.op_type != "Conv": continue
    w = list(init[nd.input[1]].dims); a = {x.name: x for x in nd.attribute}
    if w[0] == 1 and w[1] == 16: continue
    grp = a["group"].i if "group" in a else 1
    o = sh[nd.output[0]]; Ho, Wo = o[2], o[3]
    M = up(Ho * (Wo + 2), BLK)                       # padded-width layout: H rows x (W+2) columns
    K = up(w[1] * grp * w[2] * w[3], 32)             # dense (grouped convs as block-diagonal)
    N = up(w[0], 128)
    rows.append((M, K, N))
print(",".join(f"{M}:{K}:{N}" for M, K, N in rows))
print(len(rows), "layers", file=sys.stderr)
