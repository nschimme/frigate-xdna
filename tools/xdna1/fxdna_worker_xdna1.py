#!/usr/bin/env python3
"""fxdna-worker for the XDNA1 backend (xdna1-bf16-v1 artifacts).

Speaks the private supervisor IPC (frigate_xdna.runtime.ipc framing) over an inherited
socketpair fd.

LOAD   artifact_path (model.rai, tar), class_count, serving_digest, worker_generation
       -> builds the NpuPipeline on the device (one hw_context)
INFER  float32 [1,3,320,320] -> NPU segments + native host passes + ORT head decode
       -> frigate_xdna.models.contracts.decode_yolo_raw -> 480-byte [20,6]

A dispatch timeout is a DEVICE_FAULT: the worker reports it and exits; it never keeps
using a possibly hung device (recovery is the operator's, never an auto-retry).
No network, no filesystem access beyond the supervisor-validated artifact path and a
private temp dir.
"""

import json
import os
import socket
import struct
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
try:
    import npu_pipeline

    _IMPORT_ERROR = None
except Exception as _e:  # noqa: BLE001 - reported on LOAD, never a silent exit
    npu_pipeline, _IMPORT_ERROR = None, f"{type(_e).__name__}: {_e}"

PROTOCOL = 1
MAX_HEADER = 16 * 1024
RESULT_BYTES = 20 * 6 * 4
EXPECT_SHAPE = (1, 3, 320, 320)


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("peer closed")
        buf.extend(chunk)
    return bytes(buf)


def send(sock, header, payload=b""):
    header = dict(header, protocol_version=PROTOCOL, payload_length=len(payload))
    js = json.dumps(header).encode()
    sock.sendall(struct.pack("!I", len(js)) + js + payload)


def main(argv):
    fd = (
        int(argv[argv.index("--fd") + 1])
        if "--fd" in argv
        else int(os.environ.get("FXDNA_NATIVE_FD", "3"))
    )
    sock = socket.socket(fileno=fd)
    pipe, generation, profile = None, 0, None
    while True:
        try:
            (hlen,) = struct.unpack("!I", recv_exact(sock, 4))
        except ConnectionError:
            return 0
        if hlen == 0 or hlen > MAX_HEADER:
            return 2
        header = json.loads(recv_exact(sock, hlen).decode())
        plen = int(header.get("payload_length", 0))
        if plen < 0 or plen > 16 * 1024 * 1024:
            return 2
        payload = recv_exact(sock, plen) if plen else b""
        mt, rid = header.get("message_type"), header.get("request_id", 0)
        base = {"request_id": rid, "worker_generation": generation}

        def fail(kind, code, msg, **kw):
            send(
                sock,
                dict(
                    base,
                    message_type=kind,
                    error_code=code,
                    error_message=msg[:400],
                    **kw,
                ),
            )

        if mt == "SHUTDOWN":
            try:
                send(sock, dict(base, message_type="STATUS"))
            except OSError:
                pass  # retire() closes its end right after sending SHUTDOWN
            pipe = None  # release the device context before exiting
            return 0
        if mt == "STATUS":
            rep = dict(base, message_type="STATUS")
            if pipe is None:
                rep["error_code"] = "MODEL_NOT_PREPARED"
            send(sock, rep)
            continue
        if mt == "LOAD":
            if npu_pipeline is None:
                fail(
                    "STATUS",
                    "WORKER_ENV",
                    f"worker runtime unavailable: {_IMPORT_ERROR}",
                )
                continue
            try:
                from frigate_xdna.models.contracts import RawYoloProfile

                art = header.get("artifact_path") or ""
                cc = int(header.get("class_count", 0))
                if not art or cc <= 0:
                    fail(
                        "STATUS",
                        "INVALID_ARGS",
                        "LOAD needs artifact_path and class_count",
                    )
                    continue
                pipe, manifest = npu_pipeline.NpuPipeline.from_artifact(art)
                out_ch = pipe.head.get_outputs()[0].shape[1]
                if out_ch != 4 + cc:
                    pipe = None
                    fail(
                        "STATUS",
                        "INVALID_MODEL",
                        f"artifact head has {out_ch} channels, "
                        f"class_count {cc} needs {4 + cc}",
                    )
                    continue
                generation = int(header.get("worker_generation", 0))
                profile = RawYoloProfile(
                    layout="cxcywh", coordinate_units="pixels", class_count=cc
                )
                base["worker_generation"] = generation
                cpu_work = pipe.describe()["cpu_host_passes"] + [
                    "head_decode_onnxruntime",
                    "nms",
                ]
                send(
                    sock,
                    dict(
                        base,
                        message_type="STATUS",
                        state="LOADED",
                        explicit_cpu_work=cpu_work,
                    ),
                )
            except npu_pipeline.NpuTimeout as e:
                fail("STATUS", "DEVICE_FAULT", str(e))
                return 3
            except Exception as e:  # noqa: BLE001 - reported structurally
                pipe = None
                fail("STATUS", "INVALID_MODEL", f"{type(e).__name__}: {e}")
            continue
        if mt == "INFER":
            spec = header.get("tensor_spec") or {}
            if pipe is None or int(header.get("worker_generation", -1)) != generation:
                fail("RESULT", "INVALID_ARGS", "no loaded model for this generation")
                continue
            try:
                import numpy as np

                from frigate_xdna.models.contracts import (
                    decode_yolo_raw,
                    validate_tensor,
                )

                shape = tuple(int(v) for v in spec.get("shape", ()))
                if shape != EXPECT_SHAPE:
                    fail(
                        "RESULT",
                        "INVALID_TENSOR",
                        f"shape {shape} is not {EXPECT_SHAPE}",
                    )
                    continue
                x = validate_tensor(payload, shape, spec.get("dtype", ""))
                raw = pipe.infer_raw(x)
                det = decode_yolo_raw(
                    np.asarray(raw[0], dtype=np.float64), profile, (320.0, 320.0)
                )
                body = np.ascontiguousarray(det, dtype="<f4").tobytes()
                if len(body) != RESULT_BYTES or not np.isfinite(det).all():
                    fail("RESULT", "INVALID_RESULT", "decoded frame malformed")
                    continue
                send(sock, dict(base, message_type="RESULT"), body)
            except ValueError as e:
                fail("RESULT", "INVALID_TENSOR", str(e))
            except Exception as e:  # noqa: BLE001
                if isinstance(e, npu_pipeline.NpuTimeout):
                    fail("RESULT", "DEVICE_FAULT", str(e))
                    return 3
                fail("RESULT", "INFER_FAILED", f"{type(e).__name__}: {e}")
            continue
        fail("STATUS", "INVALID_ARGS", f"unknown message {mt!r}")


if __name__ == "__main__":
    sys.exit(main(sys.argv))
