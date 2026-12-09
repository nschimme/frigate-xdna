#!/usr/bin/env bash
# Start the XDNA1 development container with the layout the scripts in this directory and docs/XDNA1.md expect:
#   /src      this repository (read-write: the interpreter path file is written there)
#   /work     scratch: the Python venv (/work/venv), data directories, logs
#   /models   your ONNX files (read-only)       /images   sample images for the checks (read-only, optional)
# usage: dev-container.sh [--pid-host] [command ...]      (no command: an interactive shell)
#   --pid-host   share the host PID namespace (only needed for the kernel-thread CPU measurement in measure_system_cpu.py)
# env: IMAGE (default xdna-dev), WORK_DIR (default ~/.cache/frigate-xdna/work), MODELS_DIR (required), IMAGES_DIR (optional)
set -eu
REPO=$(cd "$(dirname "$0")/../.." && pwd)
IMAGE=${IMAGE:-xdna-dev}
WORK_DIR=${WORK_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/frigate-xdna/work}
: "${MODELS_DIR:?set MODELS_DIR to the directory with your ONNX files}"
mkdir -p "$WORK_DIR"
PIDARG=()
if [ "${1:-}" = "--pid-host" ]; then PIDARG=(--pid=host); shift; fi
MOUNTS=(-v "$REPO":/src -v "$WORK_DIR":/work -v "$MODELS_DIR":/models:ro)
[ -n "${IMAGES_DIR:-}" ] && MOUNTS+=(-v "$IMAGES_DIR":/images:ro)
[ $# -eq 0 ] && set -- bash
TTY=(-i); [ -t 0 ] && TTY=(-it)
exec podman run --rm "${TTY[@]}" "${PIDARG[@]}" --device /dev/accel/accel0 --group-add keep-groups --ulimit memlock=-1 \
  "${MOUNTS[@]}" -w /src "$IMAGE" "$@"
