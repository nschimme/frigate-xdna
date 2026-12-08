import sys, collections, math, onnx
from onnx import shape_inference
m = shape_inference.infer_shapes(onnx.load(sys.argv[1])); g = m.graph
sh = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(g.value_info)+list(g.output)+list(g.input)}
init = {i.name: i for i in g.initializer}
cnt = collections.Counter(); 
for n in g.node:
    if n.op_type != "Conv": continue
    w = list(init[n.input[1]].dims); a = {x.name: x for x in n.attribute}; grp = a["group"].i if "group" in a else 1
    o = sh[n.output[0]]
    if w[0] == 1 and w[1] == 16: continue
    cnt[(o[2]*o[3], w[1]*w[2]*w[3], w[0], grp)] += 1
up = lambda x, q: -(-x // q) * q
tot = pad = 0
print(" count    M     K     N  grp |  padded MxKxN (M%128,K%32,N%128)  waste")
rows = sorted(cnt.items(), key=lambda kv: -kv[1]*2*kv[0][0]*kv[0][1]*kv[0][2])
for (M_, K_, N_, g_), c in rows:
    Mp, Kp, Np = up(M_, 128), up(K_, 32), up(N_, 128)
    f = 2*M_*K_*N_*c; fp = 2*Mp*Kp*Np*c; tot += f; pad += fp
    if rows.index(((M_, K_, N_, g_), c)) < 14:
        print(f"{c:6d} {M_:5d} {K_:5d} {N_:5d} {g_:3d} | {Mp:5d}x{Kp:5d}x{Np:5d}  {fp/f:4.2f}x")
print(f"total {tot/1e9:.2f} GFLOP useful, {pad/1e9:.2f} GFLOP after padding to whole_array tiles (m=n=k=32, 4 cols): {pad/tot:.2f}x")
