import sys, onnx
from onnx import shape_inference
m = shape_inference.infer_shapes(onnx.load(sys.argv[1])); g = m.graph
sh = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(g.value_info)+list(g.output)+list(g.input)}
init = {i.name: i for i in g.initializer}
up = lambda x, q: -(-x // q) * q
# measured (chained, m=64,k=32,n=32, 4 cols, awaited fills): per layer  t = 26us + 0.13us * M_pad(256) * f(K*N)
#   M=256..1792 at K=N=128: 59, 85, 151, 258 us;  K/N 9x larger (alternating 128<->1152): 354 us (1.37x) at M=1792
tot = 0.0; n = 0; byM = {}
for nd in g.node:
    if nd.op_type != "Conv": continue
    w = list(init[nd.input[1]].dims)
    if w[0] == 1 and w[1] == 16: continue
    o = sh[nd.output[0]]
    M_, K_, N_ = o[2]*o[3], w[1]*w[2]*w[3], w[0]
    Mp, Kp, Np = up(M_, 256), up(K_, 32), up(N_, 128)
    f = 1.0 + 0.045 * max(0.0, Kp*Np/16384 - 1)
    t = 26 + 0.13 * Mp * f
    tot += t; n += 1; byM[Mp] = byM.get(Mp, 0) + t
print(f"{n} convs: estimated chained NPU time {tot/1e3:.1f} ms/frame  (~{1e6/tot:.0f} fps), before SiLU epilogue, 3x3 tap overhead and non-conv ops")
for Mp in sorted(byM, reverse=True): print(f"  M_pad={Mp:6d}: {byM[Mp]/1e3:5.1f} ms")
