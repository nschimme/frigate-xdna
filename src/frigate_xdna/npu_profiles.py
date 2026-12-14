"""What differs, or may differ, between the NPU generations this backend targets.

Plain data, imported by both the service and the compile environment. A field
belongs here only when the code that depends on it reads it from here. Outside
backends/xdna1 because the vendor image strips that directory.
"""
from dataclasses import dataclass

# (r, s, t) bf16 micro-tile the AIE kernels are written for. The DMA reorders that
# feed them must use this, not mlir-aie's default for the device (4x8x8 on AIE2P).
MMUL = (4, 8, 4)


@dataclass(frozen=True)
class DeviceProfile:
    dev: str  # mlir-aie device name
    target_profile: str  # hashed into the compile key
    compat_id: str  # bound to each artifact; bump when the layout changes
    cols: int = 4  # AIE columns a design spans
    mmul: tuple[int, int, int] = MMUL
    max_inflight_bds: int = 14  # live shim buffer descriptors per column
    max_bc_queued: int = 3  # B and C tasks left queued across steps, per column
    queue_depth: int = 4  # shim DMA task queue


PROFILES = {
    p.dev: p
    for p in (
        DeviceProfile(
            "npu", "xdna1-aie2-phoenix-npu1-4col", "xdna1-artifact-v2"
        ),
        DeviceProfile("npu2", "xdna2-aie2p-npu2-4col", "xdna2-artifact-v2"),
    )
}


def check_supported(p: DeviceProfile) -> DeviceProfile:
    """Refuse a profile the code cannot follow yet, instead of building from it."""
    if p.cols != 4:
        raise ValueError(
            f"{p.dev}: {p.cols} columns are not supported yet. pair_schedule, the "
            "2x2 A broadcast and pack_weights_grouped assume 4"
        )
    if p.mmul != MMUL:
        raise ValueError(
            f"{p.dev}: a {p.mmul} matmul tile is not supported yet. The AIE "
            f"kernels are written for {MMUL}"
        )
    return p


def profile(dev: str) -> DeviceProfile:
    if dev not in PROFILES:
        raise ValueError(f"unknown NPU device {dev!r}; known: {sorted(PROFILES)}")
    return check_supported(PROFILES[dev])
