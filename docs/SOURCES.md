# Source and evidence register

Retrieved 2026-09-18. Tag-specific files are the compatibility baseline; current documentation is explanatory and must not silently override the code contract. URLs are recorded as source identifiers, not executable shell instructions.

2026-09-22: every pinned blob below returns the identical SHA at upstream tag `v0.18.0`; the compatibility anchor is `v0.18.0` with `v0.18.0-rc2` retained as fetch provenance.

## S1 — Stock ZMQ plugin

Repository/tag: `blakeblackshear/frigate`, `v0.18.0-rc2`
Path: `frigate/detectors/plugins/zmq_ipc.py`
Git blob: `cc9a538c81160562184901395dafd3988559c4f1`

```
https://github.com/blakeblackshear/frigate/blob/v0.18.0-rc2/frigate/detectors/plugins/zmq_ipc.py
```

Establishes basename-only model handshake, missing per-inference model identity, 30-second model timeout, default 200-ms inference timeout, `yologeneric` enum-name header and initial-not-ready behaviour.

## S2 — Frigate tensor transformation/scheduling boundary

Path: `frigate/object_detection/base.py`, same tag.
Git blob: `bc7910e4d09a13c66fe07e67f20ff87774da1a41`

```
https://github.com/blakeblackshear/frigate/blob/v0.18.0-rc2/frigate/object_detection/base.py
```

Establishes transpose/float normalization before the detector, `[20,6]` shared result and sorted confidence handling. Do not normalize again.

## S3 — Frigate+ client

Path: `frigate/plus.py`, same tag.
Git blob: `d528aa1757f26bfdd4c285fdd0da8b3d6fe9ec84`

```
https://github.com/blakeblackshear/frigate/blob/v0.18.0-rc2/frigate/plus.py
```

Establishes API-key/token flow and read-only model metadata/download/list methods. Reimplement narrowly or preserve MIT attribution when reusing source; do not import unrelated image-upload functionality into the sidecar.

## S4 — Model configuration and Plus metadata

Path: `frigate/detectors/detector_config.py`, same tag.
Git blob: `52d75ff8f728f205e76cb556223e6efb8803c3e2`

```
https://github.com/blakeblackshear/frigate/blob/v0.18.0-rc2/frigate/detectors/detector_config.py
```

Establishes `supportedDetectors`, input metadata, `labelMap`, attributes and the separate Frigate MD5 model hash.

## S5 — Official Frigate detector documentation

```
https://docs.frigate.video/configuration/object_detectors/
https://docs.frigate.video/integrations/plus/
```

Explains region-based detection, model sizes, Plus and Apple ZMQ use. Current docs may describe features newer than the compatibility tag.

## S6 — ZeroMQ socket contract

```
https://libzmq.readthedocs.io/en/latest/zmq_socket.html
```

REQ/ROUTER compatibility, routing envelopes, send/receive semantics and socket thread-safety. Does not grant application authentication or model identity.

## S7 — Docker Compose service configuration

```
https://docs.docker.com/reference/compose-file/services/
```

Device mappings, supplementary groups, secrets, resource controls, healthchecks and network exposure. Validate platform/LXC-specific behaviour rather than assuming it.

## S8 — Frigate source licence

Path: `LICENSE`, `v0.18.0-rc2`
Git blob: `924cb4148cda90ee9d7f7953dcbd9fea31a05874`

```
https://github.com/blakeblackshear/frigate/blob/v0.18.0-rc2/LICENSE
```

MIT licence for copied Frigate source/tests; not a licence for AMD components or private model weights.

## S9 — mlir-aie (XDNA1 kernels and toolchain)

Repository: `Xilinx/mlir-aie`. Wheel `mlir_aie 1.4.6.dev116+g0b57a9b` from
`https://github.com/Xilinx/mlir-aie/releases/expanded_assets/latest-wheels-5`
(nightly index; builds move).

Establishes the IRON Python API, the `matrix_multiplication/whole_array`
example and the `aie_kernels` sources that `src/frigate_xdna/backends/xdna1/kernels` derives from,
and the AIE API headers (MIT). Licence: Apache-2.0 WITH LLVM-exception (the
wheel ships the text; copied to `licenses/`). Files derived from it are listed in
`THIRD_PARTY_NOTICES.md`.

## S10 — llvm-aie / Peano (XDNA1 compiler)

Repository: `Xilinx/llvm-aie`, wheel `llvm-aie 22.0.0.2026120415+f09f544d`
from `https://github.com/Xilinx/llvm-aie/releases/expanded_assets/nightly`.

The AIE2 LLVM compiler used by `aiecc` to build the core programs. The wheel
carries no licence file or metadata; the licence (Apache License v2.0 with LLVM
Exceptions) was read from the source repository at commit `f09f544d`
(`llvm/LICENSE.TXT`).

## S11 — XDNA1 target model

`dbro/frigate-detector-edgetpu-yolo9`, file `yolov9-s-v22-best_320.onnx`,
SHA-256 `50a97658a7522187260f4f9f8ab71b0db2eecea23f6111127492b62b524b3bd7`.

The only model measured on XDNA1 (`docs/YOLOV9-320-XDNA1.md`). Repository MIT;
the weights derive from WongKinYiu/yolov9 (GPL-3.0). Supplied by the user at
run time, not stored in this repository.

## S12 — XDNA1 device and driver behaviour

Observed, not documented by a vendor source: the 5 s runtime autosuspend and
its resume cost, the single hardware-context limit, shim DMA buffer-descriptor
limits and the memlock requirement are measurements on the O-005 host and are
recorded with their evidence in `docs/XDNA1-FEASIBILITY.md`.

## Local experimental evidence (supplied by the user)

These paths are on the user's worker/host-backed data, not files inspected in this spec-writing environment. Task 01 must import the underlying exact manifests/reports before claiming reproduction:

```
/mnt/downloads/xdna-phase5/20260916/
/mnt/downloads/xdna-phase5-license/20260916/
/mnt/downloads/xdna-phase7/20260916/
/mnt/downloads/xdna-phase7-soak/20260917/REPORT.md
/mnt/downloads/xdna-compiler-audit/20260918/COMPILER-AUDIT.md
/root/xdna/UNWIND.md
```

Do not use this spec as an independent legal opinion. The exact EULA/TPN PDF texts and binary hashes are in the user's completed audit. This design adopts that audit for the specific incorporated-unmodified-appliance scope and requires its conditions to be reproduced in release packaging.
