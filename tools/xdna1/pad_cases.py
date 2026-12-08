import sys, collections, onnx
from onnx import shape_inference
m = shape_inference.infer_shapes(onnx.load(sys.argv[1])); g = m.graph
init = {i.name: i for i in g.initializer}
cases = collections.Counter(); partial = collections.Counter(); tiles = {"real": 0, "pad": 0}
for n in g.node:
    if n.op_type != "Conv": continue
    w = list(init[n.input[1]].dims)
    if w[0] == 1 and w[1] == 16: continue
    N = w[0]; Np = -(-N // 128) * 128
    real = -(-N // 32); total = Np // 32
    tiles["real"] += real; tiles["pad"] += total - real
    cases["N%32==0, pad-only tiles to skip" if N % 32 == 0 and total > real else ("N%32==0, no pad" if N % 32 == 0 else "N%32!=0 (partial tile + pad tiles)")] += 1
    if N % 32: partial[N] += 1
print(dict(cases)); print("N values with a partial tile:", dict(partial)); print("drain tiles per row block: real", tiles["real"], "pad-only", tiles["pad"])
