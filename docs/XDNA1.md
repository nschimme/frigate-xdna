# AMD XDNA1 NPU (experimental)

Status: **experimental, run from source.** Two models are verified end to end on one
host (Ryzen 9 7940HS): YOLOv9-S 320 (cold prepare ~10 s, ~37 ms per request,
~26 requests/s, ~4.6-4.9 core-ms CPU/req) and YOLOv9-T 320 (cold prepare ~9 s,
~25.5 ms per request, ~38 requests/s, ~4.1 core-ms CPU/req). There is **no
published image yet** and it has **not been run with stock Frigate**, only with a
client that speaks Frigate's ZMQ wire contract. Numbers, method and caveats:
[YOLOV9-320-XDNA1.md](YOLOV9-320-XDNA1.md); every engineering decision and
measurement: [XDNA1-FEASIBILITY.md](XDNA1-FEASIBILITY.md).

XDNA1 is about 4.1x slower on S-320 than XDNA2. Its case is a free NPU that
takes detection off the CPU and GPU at moderate rates, not peak speed. Frigate
already supports Radeon GPUs natively; this work is about the NPU only.

Target hardware: XDNA1 / `RyzenAI-npu1` (Phoenix and Hawk Point, PCI `1022:1502`), for
example Ryzen 7 7840HS, 7940HS and 8845HS. Only the 7940HS is tested.

## Approach: no kernel module, no AMD vendor payload

- The host uses its **in-kernel `amdxdna` driver** (mainline since Linux 6.14). Nothing is
  installed on the host except two small config files (step 2).
- XRT and its NPU shim come from **distro-signed packages inside a Podman container**.
  Do **not** install AMD's `xrt_plugin*-amdxdna.deb`: it builds a DKMS kernel module and
  installs firmware on the host.
- The model is compiled by this repository's own planner and kernels
  (`src/frigate_xdna/backends/xdna1`) with the open **mlir-aie** and **llvm-aie (Peano)** toolchain.
  The AMD Ryzen AI / FlexMLRT payload used by the XDNA2 path is not involved.
- Tested on: Debian 13 host (Proxmox kernel `7.0.14-30-pve`), firmware `1.5.5.391`,
  Podman 5.4 rootless, Ubuntu 26.04 container (XRT 2.21.75). Debian trixie-backports
  (XRT 2.25.0) also detects the NPU but has no Python bindings.

## What it can run

- **Verified on hardware:** `yolov9-s-v22-best_320.onnx` and `yolov9-t-v22-best_320.onnx`
  from [dbro/frigate-detector-edgetpu-yolo9](https://github.com/dbro/frigate-detector-edgetpu-yolo9)
  (18 classes, `[1,3,320,320]` float32 in, `[1,22,2100]` out).
- **Planner / CPU coverage vs untested on hardware:** The planner supports NCHW float32
  square inputs `[1,3,H,H]` (`64 <= H <= 1024`, `H % 32 == 0`), arbitrary class counts,
  structural YOLOv9 DFL detect-head splitting (no fixed layer-name prefix), and
  Conv, SiLU (`Sigmoid+Mul`), Add, Sum, Concat, Slice/Split (including unaligned
  32-aligned channel views), AvgPool (`planes_avg` or standalone), MaxPool (`3x3`/`5x5`),
  and nearest-neighbour Resize (`x2`/`x4`/`x8`). Graphs covering M/C/E operators and
  `640x640` are verified in the planner and CPU executor (`plan_exec.Exec`) + `hostpass.c`
  on synthetic graphs only, **not yet run on NPU hardware**. Graphs outside this set make
  `prepare` end as `UNSUPPORTED_CONTRACT` (exit code 5) before anything is built.
- bf16 weights and activations with fp32 accumulation and a table SiLU
  (int8 post-training quantization lost the detections on S-320). Accuracy against ONNX
  Runtime fp32 on 50 frames: 46/46 reference detections matched on S-320, 28/28 matched
  on T-320.
- **Work that stays on the CPU, by design.** The image-to-plane split (with fused NaN/Inf
  check), parity-plane splits between NPU segments, max-pools and resizes (native C,
  `src/frigate_xdna/backends/xdna1/hostpass.c`), threshold-before-decode DFL head + NMS (`hp_decode_dfl_heads`
  when the standard 3-scale DFL contract is present, or 1-thread ORT fallback). No NPU
  layer falls back to the CPU.

## 1. Check the host

```bash
packaging/xdna1/check_env.sh
```

You need: PCI device `1022:1502`, `amdxdna` loaded, `/dev/accel/accel0` readable by you
(add yourself to the `render` group, then log in again), and firmware present under
`/lib/firmware/amdnpu/1502_00/`. A kernel older than 6.14 has no `amdxdna` driver.

## 2. Raise the locked-memory limit (required)

The NPU pins buffers. With the default 8 MiB limit XRT fails with
`mmap(...) failed (err=-11): Resource temporarily unavailable`, and
`podman run --ulimit memlock=-1` cannot exceed the host's hard limit when rootless.
On a GNOME/systemd desktop, `limits.d` alone is **not enough**, because your terminals
inherit limits from `systemd --user`. Set both:

```bash
# PAM logins (console, SSH)
printf '* soft memlock unlimited\n* hard memlock unlimited\n' \
  | sudo tee /etc/security/limits.d/99-amdxdna.conf

# systemd system and user managers (GNOME terminals, Podman)
sudo mkdir -p /etc/systemd/system.conf.d /etc/systemd/user.conf.d
printf '[Manager]\nDefaultLimitMEMLOCK=infinity\n' \
  | sudo tee /etc/systemd/system.conf.d/99-amdxdna.conf /etc/systemd/user.conf.d/99-amdxdna.conf
```

Reboot (or fully log out of the desktop and back in). Verify in a **new** terminal:
`ulimit -Hl` prints `unlimited`.

## 3. Check the NPU from a container

```bash
podman build -t xdna-detector -f packaging/xdna1/Containerfile .

podman run --rm -it \
  --device /dev/accel/accel0 \
  --group-add keep-groups \
  --ulimit memlock=-1 \
  xdna-detector xrt-smi examine
```

Expected output includes `RyzenAI-npu1 aie2 6x5` and your NPU firmware version.

- `--group-add keep-groups` keeps your `render` group so the container can open the device
  (needs the `crun` OCI runtime, the Podman default on current Debian/Ubuntu).
- A server inside the container must bind `tcp://0.0.0.0:5555`, and you publish it
  with `-p 5555:5555`. The default `127.0.0.1` is the container's own loopback.

## 4. Run the sidecar from source (development container)

There is no release image yet. This is the setup the measurements were taken in,
executed exactly as written below on a clean image, a clean venv and an empty work
directory.

```bash
# the development image: distro XRT + python3-xrt + build tools
podman build -t xdna-dev -f packaging/xdna1/Containerfile.dev .

# a shell in it with the layout the scripts expect (see the header of the script):
#   /src = this repository, /work = scratch, /models = your ONNX files, /images = sample images
MODELS_DIR=/path/to/onnx-files IMAGES_DIR=/path/to/sample-images tools/xdna1/dev-container.sh
```

Inside the container (the NPU device, `--group-add keep-groups` and the memlock limit
are set by the launcher):

```bash
python3 -m venv --system-site-packages /work/venv        # system site-packages gives pyxrt
. /work/venv/bin/activate
pip install "mlir_aie==1.4.6.dev116+g0b57a9b" "llvm-aie==22.0.0.2026120415+f09f544d" \
    -f https://github.com/Xilinx/mlir-aie/releases/expanded_assets/latest-wheels-5 \
    -f https://github.com/Xilinx/llvm-aie/releases/expanded_assets/nightly
pip install onnx onnxruntime numpy pyzmq requests
pip install opencv-python-headless        # only the check and benchmark scripts need it
echo /work/venv/bin/python > src/frigate_xdna/backends/xdna1/python.path   # the worker starts with a minimal environment
# tools/xdna1/python.path is still read as a fallback
```

Those two wheel indexes publish nightlies; the pinned builds were still available on
the day of the last run (2026-12-08). If they disappear, use the closest builds and
re-run step 5. The toolchain is only needed to compile (`prepare`); the wheels are
installed, never copied into this repository. Other versions tested with:
`onnx 1.23.2`, `onnxruntime 1.32.0`, `numpy 2.5.5`, `pyzmq 27.3.0`, Python 3.14.4.

Run the daemon (`/models` holds `yolov9-s-v22-best_320.onnx`):

```bash
export PYTHONPATH=/src/src FXDNA_BACKEND=xdna1 \
       FXDNA_XDNA1_PYTHON=/work/venv/bin/python \
       FXDNA_DATA_DIR=/work/data FXDNA_MODEL_DIR=/models \
       FXDNA_ENDPOINT=tcp://0.0.0.0:5555 FXDNA_OFFLINE=true
python3 -m frigate_xdna serve &
python3 -m frigate_xdna prepare local://yolov9-s-v22-best_320 --wait     # ~10 s, CPU only
python3 -m frigate_xdna activate local://yolov9-s-v22-best_320 --wait
python3 -m frigate_xdna health --ready                                  # exit 0 when serving
```

| Variable | Default | Purpose |
|---|---|---|
| `FXDNA_BACKEND` | unset (vendor backend) | `xdna1` selects this backend |
| `FXDNA_XDNA1_PYTHON` | the running interpreter | interpreter that has mlir-aie, llvm-aie, onnx (compile only) |
| `FXDNA_XDNA1_TOOLS` | `src/frigate_xdna/backends/xdna1` (package) | directory holding the worker launcher; a dir with its own compile_model.py overrides the compiler entry |
| `HOSTPASS_LIB`, `HOSTPASS_BUILD` | packaged `libhostpass.so` | Dev/test only: they apply to in-process use (tests, `eval_native_hw.py`), **not** to the worker, whose environment is minimal (no `HOME`, no `HOSTPASS_*`) and which only finds the packaged library (`make build-hostpass`, shipped beside the module by the image; not in the wheel) or, failing that, builds under the passwd home's `~/.cache/frigate-xdna`. The library, and its directory, must be owned by the user or root and not group/world-writable. No gcc is needed at runtime once `make build-hostpass` has run; neither the image nor the e2e scripts run it yet. |
| `FXDNA_XDNA1_JOBS` | 4 | parallel instruction-stream builds |
| `FXDNA_XDNA1_LIBS`, `FXDNA_XDNA1_XRT_ROOT` | `/usr/lib/x86_64-linux-gnu`, `/usr` | XRT locations for the worker child |

`fxdna status` is a read-only offline view and always reports `ready: false`; the
readiness gate is `fxdna health --ready`.

Frigate (same `model` block as the XDNA2 path in the README; the same ONNX file
must be visible to Frigate):

```yaml
detectors:
  xdna:
    type: zmq
    endpoint: tcp://<host>:5555
model:
  path: /config/models/yolov9-s-v22-best_320.onnx
  model_type: yolo-generic
  width: 320
  height: 320
  input_tensor: nchw
  input_dtype: float
  labelmap_path: <the label map of the model you exported>
```

## 5. Verify it

Inside the container, from `/src`:

```bash
tools/xdna1/e2e_sidecar.sh     # serve, prepare, activate, readiness gate, two Frigate-style client
                               # connections (detections vs ONNX Runtime fp32, zero-frame and counter
                               # checks): expect "RESULT: PASS" twice, success == frames, exit code 0
tools/xdna1/e2e_bench.sh       # cold compile + the 300-request benchmark of YOLOV9-320-XDNA1.md
tools/xdna1/e2e_unsupported.sh # a model the planner cannot plan must be refused (exit 5)
```

The scripts read `MODELS` (`/models`), `IMAGES` (`/images`), `WORK` (`/work`), `VENV`
(`/work/venv`) and `MODEL_NAME` (`yolov9-s-v22-best_320`) from the environment. The check
images are any COCO-style `*.jpg`; `e2e_bench.sh` also needs a frame with a person
(`BENCH_IMAGE`). Hardware-free tests run on the host with `make test`.

## Appliance image (`packaging/xdna1/Containerfile.appliance`)

The whole XDNA1 service in one image, structured like the vendor image (`packaging/Dockerfile`):
non-root user `10001`, `fxdna` as entrypoint with `serve` as the default command, `/data` volume,
licence notices under `/opt/fxdna/legal/` (`THIRD_PARTY_NOTICES.md` and `licenses/`: the image
redistributes the mlir-aie-derived kernels and the `mlir_aie` / `llvm-aie` wheels).

* Builder stage: compiles `libhostpass.so`, builds the wheel and **fails unless the wheel contains the
  C source, sigtables, kernel source and an executable launcher, and no `.so`** (the `.so` is
  x86-64-v3 specific, so it is installed beside the module by the runtime stage, root-owned `0755`).
* Runtime stage: no C compiler; two separate venvs, both installed with `-c` constraints files
  (`constraints-serve.txt`, `constraints-compile.txt`, the versions of the reviewed build):
  `/opt/fxdna/venv` (serving: numpy, onnxruntime, pyzmq; `--system-site-packages` for pyxrt from
  `python3-xrt`; `python.path` beside the launcher) and `/opt/fxdna/compile-venv` (`mlir_aie`,
  `llvm-aie`, onnx, numpy; no onnxruntime). `FXDNA_XDNA1_PYTHON` points at the compile venv.

```bash
# build (repository root); builds locally, publishes nothing
podman build -f packaging/xdna1/Containerfile.appliance -t xdna-appliance .

# run with the NPU; the port is published on loopback only (use -p 5555:5555 to expose it to Frigate
# on another host; there is no authentication on the endpoint). FXDNA_OFFLINE=true is needed for
# local:// refs (no Frigate+ download).
podman run -d --name fxdna --device /dev/accel/accel0 --group-add keep-groups --ulimit memlock=-1 \
  -e FXDNA_OFFLINE=true -v <data>:/data:U -v <models>:/models:ro -p 127.0.0.1:5555:5555 xdna-appliance
# (:U lets the image's non-root user 10001 write the data volume under rootless podman)

# prepare (compiles inside the image), activate (the worker LOAD), readiness gate
podman exec fxdna fxdna prepare local://<model> --wait
podman exec fxdna fxdna activate local://<model> --wait --timeout 90
podman exec fxdna fxdna health --ready          # exit 0 only while serving

podman stop -t 60 fxdna                         # graceful; do not kill -9 a worker that holds the NPU
```

Tested on an XDNA1 (Phoenix) host on 2026-12-08, as a smoke test: the flow above, as the non-root user,
with an 18-class 320x320 YOLOv9 model: `prepare` (about 10 s), `activate`, `health --ready` = 0, then
20 open-licence real images through the Frigate-style test client (`tools/xdna1/frigate_client.py`, not stock Frigate): 6/6 detections matched ONNX Runtime
(the other 14 frames are zero in both), counters accepted 20 / success 20 / rejected 0 / timeouts 0,
round trip p50 about 38 ms. An earlier run with synthetic images matched 18/18. This is not an
accuracy, soak or benchmark result, not the production Plus model contract, and no kernel-log diff
was available.

Frigate can also upload the model over ZMQ (the handshake), which prepares and loads it without
`prepare`/`activate`. Without the device node `serve` refuses to start (no fake readiness).

### Known gaps of the appliance image

* Stock Frigate v0.18.0 has not been run against the XDNA1 appliance (`make test-frigate-e2e` is not
  implemented); the checks above use the Frigate-style test client.
* The build installs `mlir_aie` and `llvm-aie` from upstream nightly wheel indexes. The versions are
  pinned, but those indexes can drop old builds, so a later rebuild may fail to resolve them.
* The kernel log was not readable to the account that ran the tests. The host's owner checked it
  afterwards (`journalctl -k -b --since "2026-12-08 18:00"`, covering all three NPU runs) and found no
  amdxdna, IOMMU or MCE messages; that check was by hand, not captured as evidence.

## Decode semantics across backends

Both backends return Frigate's `[20, 6]` rows `[class_id, score, y1, x1, y2, x2]`, descending score,
class-aware NMS (SPEC 7.1). They differ in three edge cases. **No change is pending**: the vendor
side is the soak-tested worker and changing it needs renewed binary review; the xdna1 side is pinned
by `tests/contract/test_decode_semantics.py`.

| | xdna1 (`hp_decode_dfl_heads`, `decode_yolo_raw`) | vendor (`native/src/postprocess_yolo.cpp`) |
|---|---|---|
| Score at exactly the threshold | rejected (`>`) | kept (`>=`) |
| Boxes outside the image | not clamped | clamped to [0, 1] |
| NaN/Inf in the model output | `ValueError`, request fails | rejected earlier in `main.cpp` (`DEVICE_FAULT`), so the decode's zero-out is unreachable |

`postproc.py` (`infer()`, class-agnostic, 0.4/0.4) is only used by `eval_native_hw.py` and the
benchmarks; the serving worker calls `infer_detections()` only.

## Behaviour to know

- **Idle wake-up:** the NPU autosuspends after 5 s idle; the first request after
  that takes ~150-185 ms instead of 25-37 ms (Frigate's zmq timeout defaults to 200 ms).
  Keeping it awake is the operator's trade (idle power vs first-frame latency), for
  example `echo on` into the NPU's `power/control` on the host.
- **One NPU context at a time:** switching models retires the worker first. There is
  no hot swap, and no second model alongside the first.
- **A hung NPU is a fault, not a retry:** every dispatch waits with a 5 s timeout; on
  expiry the worker reports `DEVICE_FAULT` and exits, the manager inhibits, and the
  operator recovers (`fxdna recover`; a module reload needs root).
- Late replies are never delivered to a later request (replies are matched by request id).
- `fxdna host-info` with `FXDNA_BACKEND=xdna1` reports the distribution's XRT
  version and the `xdna1-bf16-v1` recipe.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `mmap ... err=-11` | Memlock limit too low: redo step 2 and log in again. |
| `xrt-smi` shows 0 devices | Shim missing or device not passed: check `--device` and `libxrt-npu2`. |
| `Permission denied` on `/dev/accel/accel0` | Add yourself to `render`, log in again, keep `--group-add keep-groups`. |
| `ERT_CMD_STATE_ABORT`, mailbox `-22`, "Command bo size too large" | Firmware mismatch. [open-xdna](https://github.com/Scottcjn/open-xdna) pins `1.5.5.391`. |
| `QUERY_TELEMETRY ... not supported`, `GET_ARRAY -EINVAL` | Driver older than the shim. Seen on kernels ≤ 6.17 with a recent shim. Use an older XRT package. |
| `hw_context` creation fails (`ENODEV`) | Another process holds the NPU context (a previous worker, a benchmark). Only one exists at a time. |
| `prepare` ends `UNSUPPORTED_CONTRACT` (exit 5) | The model uses an operator, attribute or shape the XDNA1 planner does not support; the daemon log line `Preparation failed ... reason=UNSUPPORTED_MODEL: ...` names it. |
| `WORKER_ENV` on activate | The worker's interpreter lacks numpy / onnxruntime / pyxrt: set `backends/xdna1/python.path`. |
| ~180 ms first request | NPU runtime autosuspend (see above). |

## Credits and licensing

The bring-up learnings come from public hardware research:
[open-xdna](https://github.com/Scottcjn/open-xdna) (AGPL-3.0) and the OGX work (MIT).
No source from either is copied here. Some files under `src/frigate_xdna/backends/xdna1/kernels` are
adapted from [mlir-aie](https://github.com/Xilinx/mlir-aie) examples (Apache-2.0
WITH LLVM-exception, Copyright AMD) and keep their notices; the licence text is in
`licenses/`, and [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) lists exactly
which files, which components are installed at build time and which are not
shipped. The rest of this repository is MIT.
