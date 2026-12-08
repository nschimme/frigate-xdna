# Third-party notices

This file records the governing terms of incorporated third-party material.
It is not legal advice. The project source licence (`LICENSE`, MIT) covers
original project code only.

## Frigate (contract-test sources)

Files under `tests/upstream/` that are byte-identical copies of Frigate
sources at tag `v0.18.0` are MIT-licensed, copyright their respective
authors. See `tests/upstream/NOTICES.md` for the full text pointer and the
pinned blob hashes in `tests/upstream/upstream.lock.json`.

Upstream: https://github.com/blakeblackshear/frigate (tag `v0.18.0`;
licence file blob `924cb4148cda90ee9d7f7953dcbd9fea31a05874`,
verified identical to the `v0.18.0-rc2` pin).

## AMD Ryzen AI (appliance-incorporated binaries)

The release appliance incorporates unmodified AMD vendor binaries from the
Ryzen AI 1.8 Linux toolchain (XRT userspace, VitisAI EP, VAIML/xcompiler
backend, peano runtime) as audited in the user's Phase-7.7 compiler-appliance
audit. Those files are governed by:

* AMD End-User License Agreement (`amd-end-user-license-agreement.pdf`), and
* Ryzen AI Third-Party Notices (`ryzen-ai-1.7.1-linux-tpn-license.pdf`,
  `ryzen-ai-1-8-0-linux-tpn-license.pdf`).

The audit's engineering reading: distribution is via the AMD EULA §2.3
"Derivative Works to customers" path with at-least-as-restrictive flow-down
terms; standalone redistribution of the vendor payload and re-licensing under
a Free Software licence are prohibited (§3.2/§3.6). The release packaging
task must reproduce the per-file licence mapping
(`packaging/legal/component-map.json`) and ship the applicable notices with
the image. Nothing in this repository re-licences those binaries, and no
vendor tarball, licence PDF, or private model is committed here.

## AMD XDNA1 backend (`xdna1-bf16-v1`, `tools/xdna1`, `src/frigate_xdna/compiler/xdna1.py`)

This backend does not use the AMD vendor payload above. It runs on the host's
in-kernel `amdxdna` driver, the distribution's XRT userspace packages and the
open AIE toolchain. What it contains and uses:

**Files derived from mlir-aie (Apache-2.0 WITH LLVM-exception).** These files
keep AMD's original copyright and SPDX header, carry a "Modified for
frigate-xdna" notice, and are redistributed under the same terms (Apache-2.0
section 4). The licence text is `licenses/Apache-2.0-with-LLVM-exception.txt`
(verbatim from the `mlir_aie` wheel). They are not covered by the project MIT
licence.

* `tools/xdna1/kernels/unified_gen.py`, `whole_array_table.py`,
  `whole_array_table_epi.py`, `whole_array_epi.py`, `whole_array_epi_a2.py`,
  `whole_array_epi_a2c.py`, `whole_array_chain.py`, `whole_array_chainN.py`,
  `conv3x3_proto.py`, `conv3x3_pair.py`, `conv3x3_pitch.py`, `conv3x3_seg.py`:
  adapted from the mlir-aie programming example
  `matrix_multiplication/whole_array` (Copyright (C) 2024-2026 Advanced Micro
  Devices, Inc.).
* `tools/xdna1/kernels/aie/mm_bias_silu_bf16.cc`: adapted from mlir-aie
  `aie_kernels/transformer/mm_activation_epilogue.cc` (Copyright (C) 2026
  Advanced Micro Devices, Inc.).

Every other file under `tools/xdna1` (the planner, host passes, worker,
benchmarks, emulators and the remaining design scripts) is original project
code under the project licence. They call the mlir-aie / IRON Python API and
include the AIE API headers (`aie_api/*`, MIT, Copyright Xilinx, Inc. and
Advanced Micro Devices, Inc.) from the installed `mlir_aie` wheel at compile
time; neither is copied into this repository.

**Toolchain installed at image build time, not stored in this repository.**
(Apache-2.0 section 4(d) check: neither `Xilinx/mlir-aie` at `0b57a9b` nor
`Xilinx/llvm-aie` at `f09f544d` has a NOTICE file; the mlir-aie repository
`LICENSE` is byte-identical to `licenses/Apache-2.0-with-LLVM-exception.txt`.)

* `mlir_aie` (Xilinx/mlir-aie), Apache-2.0 WITH LLVM-exception. The wheel also
  bundles `eudsl_python_extras`, which carries its own LICENSE inside the wheel.
* `llvm-aie` (Xilinx/llvm-aie, the "Peano" AIE LLVM fork), Apache-2.0 WITH
  LLVM-exception (the LLVM Project licence, verified at the source commit the
  wheel is built from, `f09f544d`). The wheel itself ships no licence file or
  licence metadata; the licence is taken from its source repository.
* The compiled instruction streams, xclbin and `model.rai` artifacts that the
  compiler writes into the user's data volume are outputs of that toolchain
  from the user's own model; they contain object code compiled from mlir-aie
  kernel sources (the matmul, zero and lookup-table kernels from the wheel and
  the derived fused-epilogue kernel above), all Apache-2.0 WITH LLVM-exception.

**Runtime packages (installed from the distribution / PyPI, not stored here).**

* XRT and the XDNA shim (`libxrt-npu2`, `libxrt-utils-npu`, `python3-xrt`,
  Ubuntu 26.04, version `1:2.21.75+dfsg-4`): Apache-2.0 (with the per-file
  exceptions listed in the package's `/usr/share/doc/*/copyright`). Not AMD's
  proprietary XRT plugin, and no DKMS module.
* ONNX Runtime (MIT), `onnx` (Apache-2.0), NumPy (BSD-3-Clause and bundled
  permissively licensed components), pyzmq (BSD-3-Clause with bundled libzmq,
  libsodium, tornado notices). Their licence files are installed with the
  packages and must be kept in any image that contains them.

**Not included, for the record.**

* The Linux `amdxdna` driver (GPL-2.0, in the host kernel) and the NPU firmware
  (AMD's redistributable `linux-firmware` licence) are host components that
  this project neither ships nor modifies.
* Hardware-behaviour knowledge from public research was consulted while
  bringing the device up: open-xdna (AGPL-3.0) and the OGX / `ogxdec` work
  (MIT). No source code from either was copied into this repository.
* Model weights. `yolov9-s-v22-best_320.onnx` (dbro/frigate-detector-edgetpu-yolo9
  release, SHA-256 `50a97658a7522187260f4f9f8ab71b0db2eecea23f6111127492b62b524b3bd7`)
  was used for every measurement. It is supplied by the user at run time and is
  not stored here. Its repository is MIT; the weights derive from
  WongKinYiu/yolov9 (GPL-3.0), so a model is a user-supplied input whose
  licence the user must check, exactly as for the models in the README.
* Sample images used for the accuracy and latency checks are COCO validation
  images (CC BY 4.0 annotations; Flickr licences on the images) and are not
  stored here.

## Test-only shims

`tests/upstream/frigate_shims/` contains minimal test-harness modules for
Frigate-internal imports that are NOT part of the pinned compatibility
surface (`const`, `plus.PlusApi`, `util.builtin`, `detection_api`). They are
original test code under the project licence, clearly marked, and must never
be mistaken for upstream Frigate behaviour. Only `zmq_ipc.py` and
`detector_config.py` in `tests/upstream/` are byte-identical pinned sources.
