import sys, collections, numpy as np, onnx
from onnx import shape_inference
m = shape_inference.infer_shapes(onnx.load(sys.argv[1])); g = m.graph
sh = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(g.value_info)+list(g.output)+list(g.input)}
init = {i.name: i for i in g.initializer}
up = lambda x, q: -(-x // q) * q
# measured queued us per padded row at N=128 (tiles 32x32x32, 4 cols): K -> us/row
meas = {288: 1000/6400, 448: 127.8/512, 864: 152.5/512, 1152: 440.2/1664}
meas_k = {288: np.mean([1000/6400, 301.9/1664]), 448: 127.8/512, 864: 152.5/512, 1152: 440.2/1664}
Ks = sorted(meas_k); Rs = [meas_k[k] for k in Ks]
tot_us = 0; n = 0; flops_pad = 0
for nd in g.node:
    if nd.op_type != "Conv": continue
    w = list(init[nd.input[1]].dims)
    if w[0] == 1 and w[1] == 16: continue
    o = sh[nd.output[0]]
    M_, K_, N_ = o[2]*o[3], w[1]*w[2]*w[3], w[0]
    Mp, Kp, Np = up(M_, 128), up(K_, 32), up(N_, 128)
    r = np.interp(Kp, Ks, Rs) if Kp <= Ks[-1] else Rs[-1] * Kp / Ks[-1]
    tot_us += Mp * r * (Np / 128); n += 1; flops_pad += 2*Mp*Kp*Np
print(f"{n} convs, padded {flops_pad/1e9:.2f} GFLOP; estimated queued NPU time/frame ≈ {tot_us/1e3:.1f} ms  (~{1e6/tot_us:.0f} fps) plus SiLU/layout/other ops")
print("frame with 140 host submissions: process CPU ~ 140 x ~45 us = %.1f ms/frame (python submitter)" % (140*45/1e3))
