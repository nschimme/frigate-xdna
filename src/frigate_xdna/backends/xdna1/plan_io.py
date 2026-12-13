"""Serialization of the runtime half of a plan and the artifact container.

A `model.rai` artifact of the XDNA1 backend is an uncompressed tar with fixed names:
  manifest.json   format, source hash, runtime plan, sizes
  model.xclbin    the AIE design (one per model plan, shared by all segments)
  seg<a>_<b>.bin  NPU instruction stream of the layers [a, b)
  weights.bf16    packed weights, little-endian bf16 bit patterns
  head.onnx       the six head-conv outputs -> [1, 4 + classes, anchors], CPU decode
"""

import io
import json
import os
import re
import tarfile
from types import SimpleNamespace

import numpy as np

FORMAT = "xdna1-bf16-v2"  # v2: NC32HW arena, grouped weights
MAX_MEMBER_BYTES = 512 * 1024 * 1024
MAX_MEMBERS = 512  # manifest + xclbin + weights + head + one stream per segment
MAX_TOTAL_BYTES = 2 * 1024 * 1024 * 1024
_SEG = re.compile(r"^seg(\d+)_(\d+)\.bin$")


def runtime_plan(P, heads):
    steps = [
        ["layer", st[1]]
        if st[0] == "layer"
        else [
            "host",
            {
                "kind": st[1].kind,
                "src": st[1].src,
                "dst": st[1].dst,
                "info": st[1].info,
            },
        ]
        for st in P.steps
        if st[0] != "special"
    ]
    regions = {
        n: {"base": r["base"], "pitch": r["pitch"], "pix": r["pix"]}
        for n, r in P.regions.items()
        if "base" in r
    }
    # Slots without storage (AveragePool outputs folded into plane passes) are omitted.
    slots = {
        n: {
            "level": s.level,
            "C": s.C,
            "li": list(s.li),
            "region": s.region,
            "c0": s.c0,
        }
        for n, s in P.slots.items()
        if s.region in regions
    }
    return {
        "m": P.m,
        "input_size": int(getattr(P, "input_size", 320)),
        "segments": [list(s) for s in P.segments],
        "steps": steps,
        "slots": slots,
        "regions": regions,
        "act_elems": int(P.act_elems),
        "a_elems": int(P.a_elems),
        "w_elems": int(P.w_elems),
        "heads": list(heads),
    }


def load_runtime_plan(d):
    """JSON dict -> runtime plan object with structural validation."""
    segs = [tuple(int(v) for v in s) for s in d["segments"]]
    steps = [
        ("layer", int(x[1]))
        if x[0] == "layer"
        else (
            "host",
            SimpleNamespace(
                kind=x[1]["kind"],
                src=x[1]["src"],
                dst=x[1]["dst"],
                info=x[1]["info"],
            ),
        )
        for x in d["steps"]
    ]
    slots = {
        n: SimpleNamespace(
            level=int(s["level"]),
            C=int(s["C"]),
            li=[int(v) for v in s["li"]],
            region=s["region"],
            c0=int(s["c0"]),
        )
        for n, s in d["slots"].items()
    }
    regions = {
        n: {
            "base": int(r["base"]),
            "pitch": int(r["pitch"]),
            "pix": int(r["pix"]),
        }
        for n, r in d["regions"].items()
    }
    P = SimpleNamespace(
        m=int(d["m"]),
        input_size=int(d.get("input_size", 320)),
        segments=segs,
        steps=steps,
        slots=slots,
        regions=regions,
        act_elems=int(d["act_elems"]),
        a_elems=int(d["a_elems"]),
        w_elems=int(d["w_elems"]),
        heads=list(d["heads"]),
    )
    for h in P.heads:
        if h not in slots:
            raise ValueError(f"head tensor {h} not in the plan")
    for n, r in regions.items():
        # the native passes address the arena with these: they must stay inside it
        if (
            r["base"] < 0
            or r["pitch"] <= 0
            or r["pix"] < 0
            or r["base"] + r["pix"] * r["pitch"] > P.act_elems
        ):
            raise ValueError(f"region {n} lies outside the activation arena")
    for s in slots.values():
        if s.region not in regions:
            raise ValueError("slot region missing from the plan")
        r = regions[s.region]
        if s.c0 < 0 or s.c0 + len(s.li) > r["pitch"]:
            raise ValueError("slot exceeds its region pitch")
    if P.act_elems <= 0 or P.act_elems > 1 << 29:
        raise ValueError("implausible arena size")
    return P


def pack(path, manifest, xclbin, streams, weights_u16, head_onnx):
    """Write model.rai tar atomically (temp file + rename)."""
    manifest_bytes = json.dumps(dict(manifest, format=FORMAT), sort_keys=True).encode()
    members = [
        ("manifest.json", manifest_bytes),
        ("model.xclbin", xclbin),
    ]
    members += [(f"seg{a}_{b}.bin", data) for (a, b), data in sorted(streams.items())]
    members += [
        ("weights.bf16", np.ascontiguousarray(weights_u16, dtype="<u2").tobytes()),
        ("head.onnx", head_onnx),
    ]
    tmp = path + ".tmp"
    with tarfile.open(tmp, "w", format=tarfile.PAX_FORMAT) as tf:
        for name, data in members:
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            ti.mtime = 0
            ti.mode = 0o600
            ti.uid = ti.gid = 0
            ti.uname = ti.gname = ""
            tf.addfile(ti, io.BytesIO(data))
    os.replace(tmp, path)


def read(path):
    """Read model.rai -> (manifest, {member name: bytes}); rejects bad members."""
    out = {}
    total = 0
    with tarfile.open(path, "r") as tf:
        for ti in tf:
            name = ti.name
            total += max(ti.size, 0)
            if len(out) >= MAX_MEMBERS or total > MAX_TOTAL_BYTES:
                raise ValueError("artifact has too many or too large members")
            ok = name in (
                "manifest.json",
                "model.xclbin",
                "weights.bf16",
                "head.onnx",
            ) or _SEG.match(name)
            if not (ok and ti.isfile()) or ti.size > MAX_MEMBER_BYTES or name in out:
                raise ValueError(f"unexpected artifact member {name!r}")
            out[name] = tf.extractfile(ti).read()
    for need in ("manifest.json", "model.xclbin", "weights.bf16", "head.onnx"):
        if need not in out:
            raise ValueError(f"artifact lacks {need}")
    manifest = json.loads(out["manifest.json"])
    if manifest.get("format") != FORMAT:
        raise ValueError(f"unsupported artifact format {manifest.get('format')!r}")
    return manifest, out
