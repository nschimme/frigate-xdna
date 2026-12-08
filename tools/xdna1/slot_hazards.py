import sys, collections, onnx
from onnx import shape_inference
m = shape_inference.infer_shapes(onnx.load(sys.argv[1])); g = m.graph
sh = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(g.value_info)+list(g.output)+list(g.input)}
init = {i.name: i for i in g.initializer}
cons = collections.defaultdict(list)
for n in g.node:
    for i in n.input: cons[i].append(n)
prod = {o: n for n in g.node for o in n.output}
# tensors that live in a channel slot: Concat inputs (producer drains into a wider map) and Slice/Split outputs read from a wider map
def kind(n):
    if n.op_type == "Conv":
        w = init[n.input[1]].dims; return f"conv{w[2]}x{w[3]}" + ("g" if any(a.name == "group" and a.i > 1 for a in n.attribute) else "")
    return n.op_type
slot_in, slot_out = collections.Counter(), collections.Counter()
bad = []
for n in g.node:
    if n.op_type == "Concat" and "/model.29/" not in n.name:
        for t in n.input:
            for c in cons[t]:
                k = kind(c)
                if c is n: continue
                slot_in[k] += 1
                if k in ("conv3x3", "conv3x3g", "MaxPool", "AveragePool"): bad.append((t, k, sh.get(t), n.name))
for n in g.node:
    if n.op_type in ("Slice", "Split"):
        for o in n.output:
            for c in cons[o]: slot_out[kind(c)] += 1
print("other consumers of Concat-input tensors (producer writes a channel slot):", dict(slot_in))
print("consumers of Slice/Split outputs (reader takes a channel range):", dict(slot_out))
print(f"3x3 conv / pool readers of a Concat-input tensor (strided pixels -> 9 fills): {len(bad)}")
for b in bad[:10]: print("  ", b)
