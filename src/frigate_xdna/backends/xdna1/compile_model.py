"""ONNX -> model.rai for the XDNA1 backend.

Plan, compile one instruction stream per NPU segment (`kernels/unified_gen.py`, needs
the mlir-aie / Peano toolchain of the running interpreter), pack. Never touches the NPU.
Streams are built `jobs` at a time into private work dirs; every build must emit the
identical xclbin (the design depends only on the plan), otherwise the compile fails.

usage: python -m frigate_xdna.backends.xdna1.compile_model
       SOURCE.onnx WORKDIR OUT.rai [JOBS [DEVICE]]
DEVICE is npu (XDNA1, the default) or npu2 (XDNA2, experimental: it compiles but has
never run on hardware).
Prints one JSON line per phase to stdout (the job manager reads them).
"""

import concurrent.futures as cf
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import onnx

from ... import npu_profiles
from . import make_artifact, plan_model

# Builds of one plan differ only in xclbin build metadata (timestamps / UUIDs,
# ~60 bytes measured); anything beyond this many bytes is a different design.
MAX_XCLBIN_METADATA_DIFF = 128
UNSUPPORTED_MARKER = "UNSUPPORTED_MODEL:"  # mapped to UNSUPPORTED_CONTRACT
HERE = os.path.dirname(os.path.abspath(__file__))

def identity():
    """Cache key inputs: planner/generator/kernel sources and toolchain versions."""
    from importlib import metadata

    h = hashlib.sha256()
    files = [
        "plan.py",
        "plan_model.py",
        "plan_io.py",
        "make_artifact.py",
        "compile_model.py",
        "../../npu_profiles.py",
        "kernels/unified_gen.py",
    ]
    kdir = os.path.join(HERE, "kernels", "aie")
    files += [os.path.join("kernels", "aie", f) for f in sorted(os.listdir(kdir))]
    for f in sorted(files):
        h.update(f.encode())
        with open(os.path.join(HERE, f), "rb") as fp:
            h.update(fp.read())
    tool = "|".join(f"{n}={metadata.version(n)}" for n in ("mlir-aie", "llvm-aie"))
    return {
        "recipe_config_sha256": h.hexdigest(),
        "payload_sha256": hashlib.sha256(tool.encode()).hexdigest(),
        "toolchain": tool,
    }


def say(phase, **kw):
    print(json.dumps(dict(phase=phase, t=round(time.time(), 1), **kw)), flush=True)


def build_stream(args, seg, workdir, m=plan_model.DEFAULT_TILE_M, dev="npu"):
    a, b = seg
    d = os.path.join(workdir, f"seg{a}_{b}")
    os.makedirs(d, exist_ok=True)
    xb, ib = os.path.join(d, "design.xclbin"), os.path.join(d, "insts.bin")
    cmd = [
        sys.executable,
        "-m",
        "frigate_xdna.backends.xdna1.kernels.unified_gen",
        "--dev",
        dev,
        "--n-aie-cols",
        str(npu_profiles.profile(dev).cols),
        "--layers",
        args["layers"],
        "--a-elems",
        str(args["a_elems"]),
        "--w-elems",
        str(args["w_elems"]),
        "--act-elems",
        str(args["act_elems"]),
        "--sink-base",
        str(args["sink"]),
        "-m",
        str(m),
        "--segments",
        args["segments"],
        "--segment",
        f"{a}:{b}",
        f"--xclbin-path={xb}",
        f"--insts-path={ib}",
    ]
    r = subprocess.run(
        cmd,
        cwd=d,
        capture_output=True,
        text=True,
        env=dict(os.environ, PYTHONHASHSEED="0"),  # inherits PYTHONPATH
    )
    with open(os.path.join(d, "build.log"), "w") as fp:
        fp.write(r.stdout + r.stderr)
    for line in r.stderr.splitlines():
        if line.startswith(UNSUPPORTED_MARKER):
            raise SystemExit(line)
    if r.returncode != 0 or not os.path.exists(ib) or not os.path.exists(xb):
        tail = (r.stderr or r.stdout)[-400:]
        raise RuntimeError(f"stream build {a}:{b} failed (rc {r.returncode}): {tail}")
    return seg, xb, ib


def main(src, workdir, out, jobs=4, dev="npu"):
    try:
        npu_profiles.profile(dev)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    os.makedirs(workdir, exist_ok=True)
    t0 = time.time()
    m = plan_model.DEFAULT_TILE_M
    model = plan_model.normalize(onnx.load(src))
    say("PLANNING")
    try:
        P = plan_model.build(model, m)
        errs = plan_model.check(P)
    except plan_model.PlanError as e:
        raise SystemExit(f"{UNSUPPORTED_MARKER} {e}") from e
    except Exception as e:  # noqa: BLE001
        raise SystemExit(
            f"{UNSUPPORTED_MARKER} the planner could not plan this graph "
            f"({type(e).__name__}: {e})"
        ) from e
    if errs:
        raise SystemExit(f"{UNSUPPORTED_MARKER} plan static check failed: {errs[:3]}")
    args = plan_model.generator_args(P)
    say("PLANNED", layers=len(P.layers), segments=len(P.segments))
    streams, xclbins = {}, {}
    with cf.ThreadPoolExecutor(max_workers=max(1, int(jobs))) as ex:
        for seg, xb, ib in ex.map(
            lambda s: build_stream(args, s, workdir, m, dev), P.segments
        ):
            streams[seg], xclbins[seg] = ib, xb
            say("STREAM", segment=list(seg))
    first = xclbins[P.segments[0]]
    ref = np.fromfile(first, dtype=np.uint8)
    worst = 0
    for seg, x in xclbins.items():
        other = np.fromfile(x, dtype=np.uint8)
        if other.size != ref.size:
            raise SystemExit(
                f"segment {seg}: xclbin size differs ({other.size} vs {ref.size})"
            )
        worst = max(worst, int(np.count_nonzero(other != ref)))
    if worst > MAX_XCLBIN_METADATA_DIFF:
        raise SystemExit(
            f"segment builds produced different designs ({worst} differing xclbin "
            "bytes; only build metadata / UUIDs may differ)"
        )
    digest = hashlib.sha256(ref.tobytes()).hexdigest()
    sdir = os.path.join(workdir, "streams")
    os.makedirs(sdir, exist_ok=True)
    for (a, b), ib in streams.items():
        os.replace(ib, os.path.join(sdir, f"seg{a}_{b}.bin"))
    say("PACKING")
    mf = make_artifact.build_artifact(src, first, sdir, out, m=m)
    say(
        "DONE",
        wall_s=round(time.time() - t0, 1),
        source_sha256=mf["source_sha256"],
        xclbin_sha256=digest,
        xclbin_metadata_diff_bytes=worst,
        artifact_bytes=os.path.getsize(out),
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--identity"]:
        print(json.dumps(identity()))
        raise SystemExit(0)
    main(
        sys.argv[1],
        sys.argv[2],
        sys.argv[3],
        int(sys.argv[4]) if len(sys.argv) > 4 else 4,
        *sys.argv[5:6],
    )
