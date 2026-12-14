# XDNA1 appliance image: the installed frigate_xdna service, a worker venv
# (serving, pyxrt) and a separate compile venv (mlir_aie / llvm-aie, versions
# audited in THIRD_PARTY_NOTICES.md). The two environments stay separate
# (AGENTS.md); the prebuilt libhostpass.so means no C compiler at runtime.
# Run with the NPU: podman run --device /dev/accel/accel0 --group-add keep-groups
#   --ulimit memlock=-1 -e FXDNA_OFFLINE=true -p 127.0.0.1:5555:5555
#   -v <data>:/data -v <models>:/models:ro xdna-appliance
# Build from the repository root:
#   podman build -f packaging/xdna1/Dockerfile -t xdna-appliance .
FROM docker.io/library/ubuntu:26.04 AS build
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      gcc libc6-dev make python3 python3-venv python3-pip \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /build
COPY pyproject.toml README.md Makefile ./
COPY src src
RUN python3 -m venv /build/venv && /build/venv/bin/pip install --no-cache-dir numpy build setuptools wheel
RUN make build-hostpass PY=/build/venv/bin/python \
 && /build/venv/bin/python -m build --wheel --no-isolation --outdir /wheels . \
 && cp src/frigate_xdna/backends/xdna1/libhostpass.so /wheels/libhostpass.so.prebuilt
# The build fails unless the wheel carries everything the worker needs (the
# platform-specific libhostpass.so is deliberately NOT in it), with the
# launcher executable (without the exec bit spawn fails with WORKER_MISSING).
RUN /build/venv/bin/python - <<'PY'
import glob, zipfile
whl = glob.glob("/wheels/*.whl")
assert len(whl) == 1, whl
z = zipfile.ZipFile(whl[0])
names = z.namelist()
P = "frigate_xdna/backends/xdna1/"
assert not [n for n in names if n.endswith(".so")], \
    "wheel is py3-none-any: the x86-64-v3 libhostpass.so must not be in it"
assert "frigate_xdna/npu_profiles.py" in names
for want in ("hostpass.c", "silu_sigtable.npy",
             "silu_sigtable_have.npy", "kernels/aie/mm_bias_silu_bf16.cc",
             "kernels/aie/mm_dx_bf16.cc", "kernels/aie/copy_hdr_i32.cc",
             "fxdna-worker-xdna1", "fxdna_worker_xdna1.py"):
    assert P + want in names, f"wheel is missing {want}"
mode = (z.getinfo(P + "fxdna-worker-xdna1").external_attr >> 16) & 0o777
assert mode & 0o111, f"launcher not executable: {oct(mode)}"
print("wheel ok:", whl[0], oct(mode))
PY

FROM docker.io/library/ubuntu:26.04
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      libxrt-npu2 libxrt-utils-npu python3-xrt python3 python3-venv python3-pip \
      pciutils kmod \
 && rm -rf /var/lib/apt/lists/*
# --system-site-packages: pyxrt comes from python3-xrt.
RUN python3 -m venv --system-site-packages /opt/fxdna/venv
COPY --from=build /wheels /tmp/wheels
COPY packaging/xdna1/requirements-serve.txt packaging/xdna1/requirements-compile.txt /tmp/
# Both venvs install only artifacts whose sha256 is pinned in the requirements files
# (--require-hashes): a re-uploaded nightly wheel or a changed PyPI file fails the
# build instead of silently changing what is shipped. pip's own build tooling for the
# venv itself is not covered.
# Compile venv: toolchain only; frigate_xdna is installed (no deps) because the
# compile child runs `python -m frigate_xdna.backends.xdna1.compile_model`.
RUN python3 -m venv /opt/fxdna/compile-venv \
 && /opt/fxdna/compile-venv/bin/pip install --no-cache-dir --require-hashes \
      -r /tmp/requirements-compile.txt \
      -f https://github.com/Xilinx/mlir-aie/releases/expanded_assets/latest-wheels-5 \
      -f https://github.com/Xilinx/llvm-aie/releases/expanded_assets/nightly \
 && /opt/fxdna/compile-venv/bin/pip install --no-cache-dir --no-deps /tmp/wheels/*.whl
RUN /opt/fxdna/venv/bin/pip install --no-cache-dir --require-hashes \
      -r /tmp/requirements-serve.txt \
 && /opt/fxdna/venv/bin/pip install --no-cache-dir --no-deps /tmp/wheels/*.whl \
 && D=$(/opt/fxdna/venv/bin/python -c "import frigate_xdna.backends.xdna1 as m, os; print(os.path.dirname(m.__file__))") \
 && install -m 0755 -o root -g root /tmp/wheels/libhostpass.so.prebuilt "$D/libhostpass.so" \
 && echo /opt/fxdna/venv/bin/python > "$D/python.path" \
 && chmod 644 "$D/python.path" \
 && rm -rf /tmp/wheels /tmp/requirements-*.txt
# Smoke test (no device): the worker module imports, the packaged library is
# found and trusted, and the launcher is executable.
RUN /opt/fxdna/venv/bin/python - <<'PY'
import os
import frigate_xdna.backends.xdna1.fxdna_worker_xdna1 as w
from frigate_xdna.backends.xdna1 import hostpass
assert w._IMPORT_ERROR is None, w._IMPORT_ERROR
so = hostpass._resolve_so()
assert so.endswith("libhostpass.so") and os.path.dirname(so) == hostpass._here, so
launcher = os.path.join(hostpass._here, "fxdna-worker-xdna1")
assert os.access(launcher, os.X_OK), launcher
print("worker image smoke ok:", so)
PY
# The compile venv resolves the planner without the worker's packages.
RUN /opt/fxdna/compile-venv/bin/python -c "import aie, onnx, frigate_xdna.backends.xdna1.compile_model" \
 && ! /opt/fxdna/compile-venv/bin/python -c "import onnxruntime" 2>/dev/null
# Licence notices for the redistributed Apache-2.0 WITH LLVM-exception components
# (mlir-aie-derived kernels, the mlir_aie and llvm-aie wheels): same place as the
# vendor image (packaging/Dockerfile).
COPY THIRD_PARTY_NOTICES.md /opt/fxdna/legal/THIRD_PARTY_NOTICES.md
COPY licenses /opt/fxdna/legal/licenses
RUN useradd -u 10001 -m -d /home/fxdna -s /usr/sbin/nologin fxdna \
 && mkdir -p /data /models && chown 10001:10001 /data
ENV FXDNA_BACKEND=xdna1 FXDNA_XDNA1_PYTHON=/opt/fxdna/compile-venv/bin/python \
    FXDNA_DATA_DIR=/data FXDNA_MODEL_DIR=/models FXDNA_ENDPOINT=tcp://0.0.0.0:5555 \
    HOME=/home/fxdna PATH=/opt/fxdna/venv/bin:$PATH
WORKDIR /opt/detector
COPY packaging/xdna1/check_env.sh packaging/xdna1/check_env.sh
USER 10001:10001
VOLUME /data
# Readiness gate for orchestration: `fxdna health --ready`. One-off device check:
# `podman run ... --entrypoint packaging/xdna1/check_env.sh xdna-appliance`.
ENTRYPOINT ["fxdna"]
CMD ["serve"]
