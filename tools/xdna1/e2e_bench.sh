#!/usr/bin/env bash
# Cold-compile + benchmark of the XDNA1 sidecar in the dev container, in the protocol of docs/YOLOV9-320-SCALING.md (fresh data dir, ZMQ handshake, sequential fixed-tensor benchmark).
set -u
REPO=${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}
TOOLS=$REPO/tools/xdna1
VENV=${VENV:-/work/venv}; WORK=${WORK:-/work}; MODELS=${MODELS:-/models}; IMAGES=${IMAGES:-/images}
MODEL_NAME=${MODEL_NAME:-yolov9-s-v22-best_320}
. "$VENV/bin/activate"
mkdir -p "$WORK/run"
export PYTHONPATH=$REPO/src FXDNA_BACKEND=xdna1 FXDNA_DATA_DIR=$WORK/run/bench-data FXDNA_MODEL_DIR=$MODELS FXDNA_ENDPOINT=tcp://127.0.0.1:5555 FXDNA_XDNA1_PYTHON=$VENV/bin/python FXDNA_XDNA1_TOOLS=$TOOLS HOSTPASS_BUILD=/tmp FXDNA_OFFLINE=true
rm -rf "$FXDNA_DATA_DIR"; mkdir -p "$FXDNA_DATA_DIR"
REF="local://$MODEL_NAME"
python3 -m frigate_xdna serve > $WORK/run/bench-serve.log 2>&1 &
SERVE=$!; trap 'kill -TERM $SERVE 2>/dev/null; wait $SERVE 2>/dev/null' EXIT
for i in $(seq 1 30); do python3 -m frigate_xdna health >/dev/null 2>&1 && break; sleep 1; done
python3 $TOOLS/rss_peak.py $SERVE 300 $WORK/run/rss.txt > /dev/null &
RSS=$!
t0=$(date +%s.%N); timeout 600 python3 -m frigate_xdna prepare "$REF" --wait >/dev/null 2>&1; t1=$(date +%s.%N)
echo "cold prepare (inspect + plan + 8 stream builds + pack): $(python3 -c "print(round($t1-$t0,1))") s"
python3 - <<PY
import json, os
a = "$FXDNA_DATA_DIR/artifacts"
for k in os.listdir(a): print("artifact model.rai:", round(os.path.getsize(os.path.join(a, k, "model.rai")) / 1e6, 1), "MB")
PY
kill $RSS 2>/dev/null; echo "compile process tree (manager + compiler + stream builds): $(cat $WORK/run/rss.txt)"
timeout 120 python3 -m frigate_xdna activate "$REF" --wait --timeout 90 >/dev/null 2>&1
python3 -m frigate_xdna health --ready; echo "health --ready exit code: $?"
timeout 900 python3 $TOOLS/bench_sidecar.py tcp://127.0.0.1:5555 $MODELS/$MODEL_NAME.onnx $IMAGES/${BENCH_IMAGE:-000000002685.jpg} 300 20
