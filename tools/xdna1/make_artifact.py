"""Pack a compiled XDNA1 model into a model.rai artifact (see plan_io).  usage: make_artifact.py MODEL.onnx XCLBIN STREAM_DIR OUT.rai
The instruction streams and the xclbin come from unified_gen.py (build_segments.sh); this step is pure packing and runs without the AIE toolchain."""
import hashlib
import os
import sys
import tempfile

import onnx
from onnx import shape_inference, utils

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan_io
import plan_model


def build_artifact(model_path, xclbin, stream_dir, out, m=128):
    model_bytes = open(model_path, "rb").read()
    model = shape_inference.infer_shapes(onnx.load_from_string(model_bytes))
    P = plan_model.build(model, m)
    errs = plan_model.check(P)
    if errs:
        raise ValueError(f"plan static check failed: {errs[:3]}")
    heads = [e.out_tensor for e in P.layers if e.spec.mode == 0]
    with tempfile.TemporaryDirectory() as d:
        hp = os.path.join(d, "head.onnx"); utils.extract_model(model_path, hp, heads, ["output"]); head = open(hp, "rb").read()
    streams = {(a, b): open(os.path.join(stream_dir, f"seg{a}_{b}.bin"), "rb").read() for a, b in P.segments}
    manifest = {"source_sha256": hashlib.sha256(model_bytes).hexdigest(), "plan": plan_io.runtime_plan(P, heads), "layers": len(P.layers),
                "sizes": {"weights_elems": int(P.w_elems), "arena_elems": int(P.act_elems)}}
    plan_io.pack(out, manifest, open(xclbin, "rb").read(), streams, plan_model.weights_blob(P), head)
    return manifest


if __name__ == "__main__":
    mf = build_artifact(*sys.argv[1:5])
    print(f"wrote {sys.argv[4]}: {os.path.getsize(sys.argv[4]) / 1e6:.1f} MB, {mf['layers']} layers, {len(mf['plan']['segments'])} segments")
