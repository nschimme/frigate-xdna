#!/usr/bin/env bash
# A model that passes the manager's inspection but that the XDNA1 planner cannot plan must fail `prepare` with a readable reason and leave the NPU untouched.
set -u
REPO=${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}
TOOLS=$REPO/tools/xdna1
VENV=${VENV:-/work/venv}; WORK=${WORK:-/work}; MODELS=${MODELS:-/models}; IMAGES=${IMAGES:-/images}
MODEL_NAME=${MODEL_NAME:-yolov9-s-v22-best_320}
. "$VENV/bin/activate"
mkdir -p "$WORK/run"
mkdir -p $WORK/run/unsup-models
OUT=$WORK/run/unsup-models/unsup.onnx
python3 - <<PY
import numpy as np, onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh
w = nh.from_array(np.random.randn(84, 3, 8, 8).astype(np.float32) * 0.05, "w")
shp = nh.from_array(np.array([1, 84, 1600], np.int64), "shp")
g = h.make_graph([h.make_node("Conv", ["images", "w"], ["c"], strides=[8, 8], kernel_shape=[8, 8]), h.make_node("Reshape", ["c", "shp"], ["output0"])], "unsup",
                 [h.make_tensor_value_info("images", T.FLOAT, [1, 3, 320, 320])], [h.make_tensor_value_info("output0", T.FLOAT, [1, 84, 1600])], [w, shp])
m = h.make_model(g, opset_imports=[h.make_opsetid("", 17)]); m.ir_version = 9; onnx.save(m, "$OUT")
PY
export PYTHONPATH=$REPO/src FXDNA_BACKEND=xdna1 FXDNA_DATA_DIR=$WORK/run/unsup-data FXDNA_MODEL_DIR=$WORK/run/unsup-models FXDNA_ENDPOINT=tcp://127.0.0.1:5556 FXDNA_XDNA1_PYTHON=$VENV/bin/python FXDNA_XDNA1_TOOLS=$TOOLS FXDNA_OFFLINE=true
rm -rf "$FXDNA_DATA_DIR"; mkdir -p "$FXDNA_DATA_DIR"
python3 -m frigate_xdna serve > $WORK/run/unsup-serve.log 2>&1 &
SERVE=$!; trap 'kill -TERM $SERVE 2>/dev/null; wait $SERVE 2>/dev/null' EXIT
for i in $(seq 1 30); do python3 -m frigate_xdna health >/dev/null 2>&1 && break; sleep 1; done
timeout 300 python3 -m frigate_xdna prepare local://unsup --wait 2>&1 | tail -8; echo "prepare exit code: ${PIPESTATUS[0]}"
echo "-- status"; python3 -m frigate_xdna status local://unsup 2>&1 | head -12
echo "-- serve log"; grep -i -E "fail|error|plan|unsupported" $WORK/run/unsup-serve.log | tail -4 | cut -c1-220
