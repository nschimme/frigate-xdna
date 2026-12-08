import sys, collections, onnx
from onnx import shape_inference
m = shape_inference.infer_shapes(onnx.load(sys.argv[1])); g = m.graph
sh = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(g.value_info)+list(g.output)+list(g.input)}
init = {i.name: i for i in g.initializer}
prod = {o: n for n in g.node for o in n.output}
sig = {n.output[0]: n for n in g.node if n.op_type == "Mul"}
def src_kind(t):
    n = prod.get(t)
    return n.op_type if n is not None else "input"
sl3 = []; sl1 = 0; c3 = 0; rows_s2 = 0; rows_resize = 0
for n in g.node:
    if n.op_type == "Conv":
        w = list(init[n.input[1]].dims); a = {x.name: x for x in n.attribute}
        if w[0] == 1 and w[1] == 16: continue
        k = w[2]; s2 = ("strides" in a and list(a["strides"].ints) == [2, 2])
        inp = sh.get(n.input[0]) or []
        k_in = src_kind(n.input[0])
        if k_in in ("Slice", "Split"):
            if k == 3: sl3.append((tuple(inp), w[0], w[1]*(a["group"].i if "group" in a else 1)))
            else: sl1 += 1
        if k == 3: c3 += 1
        if s2 and len(inp) == 4:
            H = inp[2]; rows_s2 += (H + 2) + H // 2   # plane build rows (E/O) + relayout rows of output
    if n.op_type == "Resize":
        rows_resize += sh[n.input[0]][2]
print(f"3x3 convs: {c3}; reading a Slice/Split channel range: {len(sl3)}; 1x1 convs reading slices: {sl1}")
for x in sl3[:8]: print("  3x3 over slice:", x)
print(f"per-row DDR->DDR passes per frame: stride-2 planes+relayout ~{rows_s2} rows, resize ~{rows_resize} rows")
inc = collections.Counter(src_kind(n.input[0]) for n in g.node if n.op_type == "Conv")
print("3x3/1x1 conv input producers:", dict(inc))
