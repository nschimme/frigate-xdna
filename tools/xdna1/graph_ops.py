import sys, collections, onnx
from onnx import shape_inference
m = shape_inference.infer_shapes(onnx.load(sys.argv[1])); g = m.graph
sh = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(g.value_info)+list(g.output)+list(g.input)}
init = {i.name: i for i in g.initializer}
print("conv node input counts (3 = has bias):", collections.Counter(len(n.input) for n in g.node if n.op_type == "Conv"))
def attrs(n):
    out = {}
    for a in n.attribute:
        out[a.name] = list(a.ints) if a.ints else (a.i if a.type == onnx.AttributeProto.INT else (a.s.decode() if a.s else a.f))
    return out
print("\n-- non-trivial ops (type, attrs, input shapes -> output shape)")
for n in g.node:
    if n.op_type in ("Conv",):
        a = attrs(n)
        if a.get("strides", [1, 1]) != [1, 1] or a.get("group", 1) != 1:
            print("Conv", {k: a[k] for k in ("kernel_shape", "strides", "group", "pads") if k in a}, [sh.get(i) or list(init[i].dims) for i in n.input[:2]], "->", sh[n.output[0]])
    elif n.op_type in ("AveragePool", "MaxPool", "Resize", "Split", "Slice"):
        print(n.op_type, {k: v for k, v in attrs(n).items() if k in ("kernel_shape", "strides", "pads", "mode", "axis", "split", "nearest_mode", "coordinate_transformation_mode")}, [sh.get(i) for i in n.input[:1]], "->", [sh.get(o) for o in n.output])
print("\n-- tail of graph (CPU head candidates)")
for n in list(g.node)[-60:]:
    if n.op_type not in ("Conv", "Sigmoid", "Mul", "Add", "Concat"):
        print(n.op_type, n.name, [sh.get(i) for i in n.input[:2]], "->", [sh.get(o) for o in n.output])
