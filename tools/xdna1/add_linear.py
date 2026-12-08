import sys, collections, onnx
from onnx import shape_inference
m = shape_inference.infer_shapes(onnx.load(sys.argv[1])); g = m.graph
sh = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(g.value_info)+list(g.output)+list(g.input)}
init = {i.name: i for i in g.initializer}
cons = collections.defaultdict(list)
for n in g.node:
    for i in n.input: cons[i].append(n)
def kind(n):
    if n.op_type == "Conv":
        w = init[n.input[1]].dims; return f"conv{w[2]}x{w[3]}"
    return n.op_type
LINEAR_PASS = ("Concat", "Slice", "Split", "Resize", "AveragePool", "Add")   # linear ops that keep the sum "unrealized" until a conv
adds = [n for n in g.node if n.op_type == "Add" and "/model.29/" not in n.name]
print("Add nodes outside the detect head:", len(adds))
bad = []; terminal = collections.Counter(); chain = collections.Counter()
def terminals(t, depth=0, seen=None):
    """Follow linear ops from tensor t; return the kinds of the nodes where the sum is finally consumed."""
    out = []
    for c in cons[t]:
        k = kind(c)
        if k.startswith("conv"): out.append(k)
        elif c.op_type in LINEAR_PASS:
            for o in c.output: out += terminals(o, depth + 1)
        else: out.append("NONLINEAR:" + c.op_type)
    return out
for a in adds:
    ks = terminals(a.output[0]); 
    for k in ks: terminal[k] += 1
    if any(k.startswith("NONLINEAR") for k in ks): bad.append((a.name, ks))
print("where the sums are finally consumed:", dict(terminal))
print("Adds with a non-linear consumer:", len(bad))
for b in bad[:8]: print("  ", b)
# K inflation: a conv fed by an Add(x, y) reads [x | y] with duplicated weight rows: Cin doubles per Add term (chained Adds add terms)
def n_terms(t):
    p = [n for n in g.node if t in n.output]
    if p and p[0].op_type == "Add" and "/model.29/" not in p[0].name:
        return sum(n_terms(i) for i in p[0].input)
    return 1
infl_m = 0.0; tot_m = 0.0; cnt = 0; maxterms = 1
for n in g.node:
    if n.op_type != "Conv": continue
    w = list(init[n.input[1]].dims)
    if w[0] == 1 and w[1] == 16: continue
    o = sh[n.output[0]]; macs = o[2] * o[3] * w[0] * w[1] * w[2] * w[3]
    # input possibly through Concat/Slice of Add outputs: count terms of the direct producer chain only (lower bound)
    p = [q for q in g.node if n.input[0] in q.output]
    t = 1
    if p and p[0].op_type == "Add": t = n_terms(n.input[0])
    elif p and p[0].op_type == "Concat":
        t = sum(n_terms(i) for i in p[0].input) / len(p[0].input)
    maxterms = max(maxterms, t); tot_m += macs; infl_m += macs * (t - 1); cnt += t > 1
print(f"convs whose direct input is (a concat of) Add sums: {cnt}; max terms {maxterms}; extra MACs from duplicated weight rows ≈ {100 * infl_m / tot_m:.1f}% of total conv MACs")
