"""Pinned embedded runtime versions (appliance, not host).

The appliance carries its own XRT/XDNA-shim/FlexMLRT payload and
never uses arbitrary host XRT libraries (docs/COMPATIBILITY.md:
"Appliance runtime vs host tooling"). These constants are the
single source the running build reports via `fxdna host-info`;
unit tests pin them against the vendor lockfile and the Dockerfile
sonames so a payload bump cannot silently desync the report.
"""
from __future__ import annotations

EMBEDDED_XRT = "2.25.37"
EMBEDDED_XDNA_SHIM = "2.25.260102.56"
EMBEDDED_FLEXMLRT = "1.8.0"
# Compile recipe reported alongside (supervisor.RECIPE_ID).
RECIPE_ID = "bf16-vaiml-v1"


def _distro_xrt_version() -> str:
    """Version of the distro XRT userspace package (XDNA1 backend), or
    "unknown". Passive: reads the package database, opens no device."""
    import subprocess
    try:
        out = subprocess.run(
            ["dpkg-query", "-W", "-f=${Version}", "libxrt-npu2"],
            capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip() or "unknown" if out.returncode == 0 \
        else "unknown"


def embedded_runtime(backend: str | None = None) -> dict:
    """Embedded (appliance) runtime versions as a JSON-ready dict.

    The XDNA1 backend runs on the distro's XRT userspace and the AIE
    toolchain wheels instead of the vendor payload; it reports that.
    """
    if backend == "xdna1":
        version = _distro_xrt_version()
        return {"schema_version": 1,
                "xrt": version,
                "xdna_shim": version,
                "flexmlrt": "n/a",
                "recipe": "xdna1-bf16-v1"}
    return {"schema_version": 1,
            "xrt": EMBEDDED_XRT,
            "xdna_shim": EMBEDDED_XDNA_SHIM,
            "flexmlrt": EMBEDDED_FLEXMLRT,
            "recipe": RECIPE_ID}
