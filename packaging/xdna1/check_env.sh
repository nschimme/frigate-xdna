#!/usr/bin/env bash
# Read-only environment check for AMD XDNA1 (Phoenix / Hawk Point) NPU bring-up.
# Makes no changes to the system.

ok=0
warn() { printf '  [!!] %s\n' "$1"; ok=1; }
pass() { printf '  [ok] %s\n' "$1"; }

echo "== XDNA1 environment check =="
echo "kernel: $(uname -r)"

# PCI device (XDNA1 = 1022:1502; XDNA2 = 1022:17f0, experimental)
if command -v lspci >/dev/null 2>&1 && lspci -d 1022:1502 | grep -q .; then
  pass "PCI device 1022:1502 present"
elif command -v lspci >/dev/null 2>&1 && lspci -d 1022:17f0 | grep -q .; then
  warn "XDNA2 (1022:17f0): experimental and never run on hardware; set FXDNA_XDNA1_TARGET=npu2"
else
  warn "no 1022:1502 or 1022:17f0 PCI device found (is this an AMD NPU part?)"
fi

# Kernel driver
if lsmod | grep -q '^amdxdna'; then
  pass "amdxdna module loaded"
else
  warn "amdxdna module not loaded"
fi

# Device node and access
if [ -c /dev/accel/accel0 ]; then
  if [ -r /dev/accel/accel0 ] && [ -w /dev/accel/accel0 ]; then
    pass "/dev/accel/accel0 accessible"
  else
    warn "/dev/accel/accel0 not accessible (join the 'render' group and re-login)"
  fi
else
  warn "/dev/accel/accel0 missing"
fi

# Firmware
fw_dir=/lib/firmware/amdnpu/1502_00
if [ -e "$fw_dir/npu.sbin" ]; then
  pass "firmware files in $fw_dir (symlink npu.sbin -> $(readlink -f "$fw_dir/npu.sbin"))"
  ls "$fw_dir" | sed 's/^/       /'
  # The file the driver actually loaded may differ from the symlink (e.g. npu_7.sbin).
  loaded=$(journalctl -k -b 2>/dev/null | grep -i -E 'amdxdna.*(firmware|fw)' | tail -1)
  if [ -n "$loaded" ]; then
    echo "       kernel log: $loaded"
  else
    echo "       (loaded firmware unknown: kernel log not readable without privileges)"
  fi
elif command -v xrt-smi >/dev/null 2>&1 && xrt-smi examine 2>&1 | grep -q 'NPU Firmware Version'; then
  # Inside a container the host firmware directory is not visible; ask XRT instead.
  pass "$(xrt-smi examine 2>&1 | grep 'NPU Firmware Version' | sed 's/^ *//')"
else
  warn "firmware $fw_dir/npu.sbin missing"
fi

# XRT
xrt_smi=$(command -v xrt-smi || ls /opt/xilinx/xrt/bin/xrt-smi 2>/dev/null)
if [ -n "$xrt_smi" ]; then
  if "$xrt_smi" examine 2>&1 | grep -qi 'NPU\|RyzenAI'; then
    pass "xrt-smi sees an NPU device"
  else
    warn "xrt-smi found but reports no NPU (is libxrt_driver_xdna.so installed?)"
  fi
else
  warn "XRT not installed (/opt/xilinx/xrt)"
fi

# AIE toolchain
if command -v llvm-objcopy >/dev/null 2>&1; then
  pass "llvm-objcopy on PATH"
else
  echo "  [--] llvm-objcopy not on PATH (only needed to compile AIE kernels)"
fi

# Locked-memory limit: the NPU pins buffers; a low hard limit breaks BO allocation.
hl=$(ulimit -Hl)
if [ "$hl" = "unlimited" ]; then
  pass "memlock hard limit unlimited"
else
  warn "memlock hard limit is ${hl} KB (needs 'unlimited' for NPU buffers)"
fi

echo "python: $(python3 --version 2>&1)"
exit $ok
