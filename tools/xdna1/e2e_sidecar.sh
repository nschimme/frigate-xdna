#!/usr/bin/env bash
# End-to-end test of the XDNA1 sidecar inside the dev container: serve (xdna1 backend) -> prepare (compiles) -> activate (spawns the worker, one NPU context) -> Frigate-style zmq client.
# env: MODEL_FILE (basename in /model), N (frames)
set -u
. /work/venv/bin/activate
export PYTHONPATH=/fork/src FXDNA_BACKEND=xdna1 FXDNA_DATA_DIR=/work/forkbuild/e2e-data FXDNA_MODEL_DIR=/model FXDNA_ENDPOINT=tcp://127.0.0.1:5555 FXDNA_XDNA1_PYTHON=/work/venv/bin/python FXDNA_XDNA1_TOOLS=/fork/tools/xdna1 HOSTPASS_BUILD=/tmp FXDNA_OFFLINE=true
rm -rf "$FXDNA_DATA_DIR"; mkdir -p "$FXDNA_DATA_DIR"
REF="local://${MODEL_FILE:-yolov9-s-v22-best_320}"
python3 -m frigate_xdna serve > /work/forkbuild/e2e-serve.log 2>&1 &
SERVE=$!
trap 'kill -TERM $SERVE 2>/dev/null; wait $SERVE 2>/dev/null' EXIT
for i in $(seq 1 30); do python3 -m frigate_xdna health >/dev/null 2>&1 && break; sleep 1; done
echo "== prepare"; t0=$(date +%s); timeout 600 python3 -m frigate_xdna prepare "$REF" --wait 2>&1 | tail -4; echo "prepare took $(( $(date +%s) - t0 )) s"
echo "== activate"; timeout 120 python3 -m frigate_xdna activate "$REF" --wait --timeout 90 2>&1 | tail -3
echo "== status"; python3 -m frigate_xdna status --json 2>&1 | python3 -c "import json,sys; d=json.load(sys.stdin); print({k: d.get(k) for k in ('ready','reason','worker')})"
echo "== frigate-style client"; timeout 600 python3 /fork/tools/xdna1/frigate_client.py tcp://127.0.0.1:5555 /model/yolov9-s-v22-best_320.onnx "${N:-40}" 2>&1 | tail -6
echo "== serve log tail"; tail -5 /work/forkbuild/e2e-serve.log | cut -c1-200
