# AMD XDNA1 NPU (experimental)

Status: **bring-up only.** The container below can see the NPU through XRT. There is no
inference backend yet, and the NPU may turn out slower than the CPU for these models.
Frigate already supports Radeon GPUs natively; this work is about the NPU only.

Target hardware: XDNA1 / `RyzenAI-npu1` (Phoenix and Hawk Point, PCI `1022:1502`), for
example Ryzen 7 7840HS, 7940HS and 8845HS.

## Approach: no kernel module, no source build

- The host uses its **in-kernel `amdxdna` driver** (mainline since Linux 6.14). Nothing is
  installed on the host except two small config files (step 2).
- XRT and its NPU shim come from **distro-signed packages inside a Podman container**.
  Do **not** install AMD's `xrt_plugin*-amdxdna.deb`: it builds a DKMS kernel module and
  installs firmware on the host.
- Tested on: Debian 13 host, kernel `7.0.14`, firmware `1.5.5.391`, Podman 5.4 rootless.
  Ubuntu 26.04 (XRT 2.21.75) and Debian trixie-backports (XRT 2.25.0) both detect the NPU.

## 1. Check the host

```bash
scripts/xdna/check_env.sh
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

## 3. Build and run the container

```bash
podman build -t xdna-detector -f docker/xdna/Containerfile .

podman run --rm -it \
  --device /dev/accel/accel0 \
  --group-add keep-groups \
  --ulimit memlock=-1 \
  xdna-detector xrt-smi examine
```

Expected output includes `RyzenAI-npu1 aie2 6x5` and your NPU firmware version.

- `--group-add keep-groups` keeps your `render` group so the container can open the device
  (needs the `crun` OCI runtime, the Podman default on current Debian/Ubuntu).
- A server inside the container must bind `--endpoint tcp://*:5555`, and you publish it
  with `-p 5555:5555`. The default `127.0.0.1` is the container's own loopback.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `mmap ... err=-11` | Memlock limit too low: redo step 2 and log in again. |
| `xrt-smi` shows 0 devices | Shim missing or device not passed: check `--device` and `libxrt-npu2`. |
| `Permission denied` on `/dev/accel/accel0` | Add yourself to `render`, log in again, keep `--group-add keep-groups`. |
| `ERT_CMD_STATE_ABORT`, mailbox `-22`, "Command bo size too large" | Firmware mismatch. [open-xdna](https://github.com/Scottcjn/open-xdna) pins `1.5.5.391`. |
| `QUERY_TELEMETRY ... not supported`, `GET_ARRAY -EINVAL` | Driver older than the shim. Seen on kernels ≤ 6.17 with a recent shim. Use an older XRT package. |

## Not covered yet

- The AIE compiler toolchain (`mlir_aie`, `llvm-aie`/Peano, IRON) is not in distro
  packages. It comes from upstream Python wheels and is only needed for writing kernels.
- No ONNX Runtime provider exists for XDNA1 on Linux. AMD's Vitis AI provider is documented
  for Windows only.

## Credits and licensing

The bring-up learnings come from [open-xdna](https://github.com/Scottcjn/open-xdna)
(AGPL-3.0). This repo is MIT, so nothing is copied from it. Steps are reimplemented from
its documentation.
