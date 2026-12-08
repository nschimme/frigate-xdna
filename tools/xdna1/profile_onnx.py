import sys, collections, onnx
from onnx import shape_inference, numpy_helper
m = shape_inference.infer_shapes(onnx.load(sys.argv[1]))
g = m.graph
print("opset", [(o.domain, o.version) for o in m.opset_import])
print("inputs", [(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim], i.type.tensor_type.elem_type) for i in g.input])
print("outputs", [(o.name, [d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim]) for o in g.output])
ops = collections.Counter(n.op_type for n in g.node)
print("nodes", len(g.node)); print(ops.most_common())
shapes = {}
for v in list(g.value_info)+list(g.output)+list(g.input):
    shapes[v.name] = [d.dim_value for d in v.type.tensor_type.shape.dim]
init = {i.name: i for i in g.initializer}
macs = 0; kinds = collections.Counter(); 
for n in g.node:
    if n.op_type != "Conv": continue
    w = [d for d in init[n.input[1]].dims]
    a = {x.name: x for x in n.attribute}
    grp = a["group"].i if "group" in a else 1
    k = tuple(a["kernel_shape"].ints) if "kernel_shape" in a else tuple(w[2:])
    s = tuple(a["strides"].ints) if "strides" in a else (1,1)
    out = shapes.get(n.output[0], [])
    if len(out) == 4:
        macs += out[1]*out[2]*out[3]*(w[1]*k[0]*k[1])
    kinds[(k, s, grp>1)] += 1
print("conv kinds (kernel, stride, grouped):", kinds.most_common())
print("conv GMACs ~", round(macs/1e9, 3), " params MB(fp32 init)", round(sum(numpy_helper.to_array(i).nbytes for i in init.values())/1e6,1))
