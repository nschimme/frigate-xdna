#!/usr/bin/env bash
# usage: build_layers.sh "i,j,k"   (inside the container)
REPO=${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}
FORK=$REPO/tools/xdna1
VENV=${VENV:-/work/venv}; WORK=${WORK:-/work}; MODELS=${MODELS:-/models}; MODEL_NAME=${MODEL_NAME:-yolov9-s-v22-best_320}
MODEL_FILE=$MODELS/$MODEL_NAME.onnx
. "$VENV/bin/activate"
mkdir -p "$WORK/run" && cd "$WORK/run"
export FORK MODEL_FILE
[ -f plan_args.txt ] || python3 $FORK/plan_model.py $MODEL_FILE > plan_args.txt
mkdir -p streams
build() {
  i=$1; read -r LAYERS AE WE CE SINK < plan_args.txt
  timeout 2400 python3 $FORK/kernels/unified_gen.py --dev npu --layers "$LAYERS" --a-elems $AE --w-elems $WE --act-elems $CE --sink-base $SINK -m 128 \
     --segment $i:$((i+1)) --xclbin-path=streams/x$i.xclbin --insts-path=streams/l$i.bin > streams/b$i.log 2>&1 \
     && echo "L$i built ($(stat -c%s streams/l$i.bin) B, warnings $(grep -c warning streams/b$i.log))" || { echo "L$i BUILD FAILED"; grep -m2 -E "Error|error|assert" streams/b$i.log | cut -c1-200; }
}
export -f build
echo "$1" | tr ',' '\n' | xargs -P 6 -I{} bash -c 'build {}'
