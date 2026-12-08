#!/usr/bin/env bash
# Cold-compile + benchmark of the XDNA1 sidecar in the dev container, in the protocol of docs/YOLOV9-320-SCALING.md (fresh data dir, ZMQ handshake, sequential fixed-tensor benchmark).
set -u
. /work/venv/bin/activate
export PYTHONPATH=/fork/src FXDNA_BACKEND=xdna1 FXDNA_DATA_DIR=/work/forkbuild/bench-data FXDNA_MODEL_DIR=/model FXDNA_ENDPOINT=tcp://127.0.0.1:5555 FXDNA_XDNA1_PYTHON=/work/venv/bin/python FXDNA_XDNA1_TOOLS=/fork/tools/xdna1 HOSTPASS_BUILD=/tmp FXDNA_OFFLINE=true
rm -rf "$FXDNA_DATA_DIR"; mkdir -p "$FXDNA_DATA_DIR"
REF="local://yolov9-s-v22-best_320"
python3 -m frigate_xdna serve > /work/forkbuild/bench-serve.log 2>&1 &
SERVE=$!; trap 'kill -TERM $SERVE 2>/dev/null; wait $SERVE 2>/dev/null' EXIT
for i in $(seq 1 30); do python3 -m frigate_xdna health >/dev/null 2>&1 && break; sleep 1; done
python3 /fork/tools/xdna1/rss_peak.py $SERVE 300 /work/forkbuild/rss.txt > /dev/null &
RSS=$!
t0=$(date +%s.%N); timeout 600 python3 -m frigate_xdna prepare "$REF" --wait >/dev/null 2>&1; t1=$(date +%s.%N)
echo "cold prepare (inspect + plan + 8 stream builds + pack): $(python3 -c "print(round($t1-$t0,1))") s"
python3 - <<PY
import json, os
a = "$FXDNA_DATA_DIR/artifacts"
for k in os.listdir(a): print("artifact model.rai:", round(os.path.getsize(os.path.join(a, k, "model.rai")) / 1e6, 1), "MB")
PY
kill $RSS 2>/dev/null; echo "compile process tree (manager + compiler + stream builds): $(cat /work/forkbuild/rss.txt)"
timeout 120 python3 -m frigate_xdna activate "$REF" --wait --timeout 90 >/dev/null 2>&1
python3 -m frigate_xdna health --ready; echo "health --ready exit code: $?"
timeout 900 python3 /fork/tools/xdna1/bench_sidecar.py tcp://127.0.0.1:5555 /model/yolov9-s-v22-best_320.onnx /images/000000002685.jpg 300 20
