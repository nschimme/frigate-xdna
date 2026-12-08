#!/usr/bin/env bash
S=/tmp/claude-1000/s/096322271429/scratchpad
exec podman run --rm --pid=host --device /dev/accel/accel0 --group-add keep-groups --ulimit memlock=-1 \
  -v $S/aie:/work -v /home/nschimme/gitprojects/frigate-xdna:/fork -v $S/model-yolov9s:/model:ro -v $S/images:/images:ro -w /work/forkbuild xdna-dev "$@"
