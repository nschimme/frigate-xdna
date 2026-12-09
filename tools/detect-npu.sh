#!/usr/bin/env bash
# Print which frigate-xdna platform this host's NPU needs. Read-only: lists PCI IDs only.
# usage: tools/detect-npu.sh        exit 0 = known NPU, 1 = none found / unknown
set -u
ids=$(lspci -n 2>/dev/null | awk '{print $3}')
case " $(echo $ids) " in
  *" 1022:17f0 "*) echo "xdna2   (Strix / Krackan, 1022:17f0)"
    echo "run:     docker compose -f examples/compose.yaml [-f examples/compose.local.yaml] up -d xdna"; exit 0 ;;
  *" 1022:1502 "*) echo "xdna1   (Phoenix / Hawk Point, 1022:1502)"
    echo "build:   podman build -f packaging/xdna1/Dockerfile -t xdna-appliance ."
    echo "run:     docker compose -f examples/compose.yaml -f examples/compose.local.yaml -f examples/compose.xdna1.yaml up -d xdna"; exit 0 ;;
esac
echo "no supported AMD NPU found (looked for 1022:17f0 and 1022:1502)" >&2
exit 1
