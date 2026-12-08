#!/usr/bin/env bash
# usage (inside the dev container): build_segments.sh   -> streams/seg<a>_<b>.bin for every NPU segment of the whole-model plan, one shared xclbin streams/xseg.xclbin
REPO=${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}
FORK=$REPO/tools/xdna1
VENV=${VENV:-/work/venv}; WORK=${WORK:-/work}; MODELS=${MODELS:-/models}; MODEL_NAME=${MODEL_NAME:-yolov9-s-v22-best_320}
MODEL_FILE=$MODELS/$MODEL_NAME.onnx
. "$VENV/bin/activate"
mkdir -p "$WORK/run" && cd "$WORK/run"
export FORK MODEL_FILE
[ -f plan_args.txt ] || python3 $FORK/plan_model.py $MODEL_FILE > plan_args.txt
read -r LAYERS AE WE CE SINK < plan_args.txt
SEGS=$(python3 - <<PY
import sys, onnx
sys.path.insert(0, "$FORK")
import plan_model
from onnx import shape_inference
P = plan_model.build(shape_inference.infer_shapes(onnx.load(os.environ["MODEL_FILE"])), 128)
print(" ".join(f"{a}:{b}" for a, b in P.segments))
PY
)
mkdir -p streams
for s in $SEGS; do
  a=${s%:*}; b=${s#*:}
  timeout 2400 python3 $FORK/kernels/unified_gen.py --dev npu --layers "$LAYERS" --a-elems $AE --w-elems $WE --act-elems $CE --sink-base $SINK -m 128 --segment $s \
     --xclbin-path=streams/xseg.xclbin --insts-path=streams/seg${a}_${b}.bin > streams/bseg${a}_${b}.log 2>&1 \
     && echo "segment $s built ($(stat -c%s streams/seg${a}_${b}.bin) B, warnings $(grep -c warning streams/bseg${a}_${b}.log))" || { echo "segment $s BUILD FAILED"; grep -m2 -E "Error|error|assert" streams/bseg${a}_${b}.log | cut -c1-200; }
done
