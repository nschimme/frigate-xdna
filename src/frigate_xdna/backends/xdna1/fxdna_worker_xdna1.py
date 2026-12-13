#!/usr/bin/env python3
"""fxdna-worker for the XDNA1 backend (xdna1-bf16-v1 artifacts).

Speaks the private supervisor IPC (frigate_xdna.runtime.ipc framing) over an inherited
socketpair fd.

LOAD   artifact_path (model.rai, tar), class_count, serving_digest, worker_generation
       -> builds the NpuPipeline on the device (one hw_context)
INFER  float32 [1,3,H,H] -> NPU segments + native host passes + native/ORT head decode
       -> 480-byte [20,6]

A dispatch timeout is a DEVICE_FAULT: the worker reports it and exits; it never keeps
using a possibly hung device (recovery is the operator's, never an auto-retry).
No network, no filesystem access beyond the supervisor-validated artifact path and a
private temp dir.
"""

import json
import mmap
import os
import socket
import struct
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
try:
    from . import hostpass, npu_pipeline

    _IMPORT_ERROR = None
except Exception as _e:  # noqa: BLE001 - reported on LOAD, never a silent exit
    npu_pipeline = hostpass = None
    _IMPORT_ERROR = f"{type(_e).__name__}: {_e}"

PROTOCOL = 1
MAX_HEADER = 16 * 1024
RESULT_BYTES = 20 * 6 * 4


def recv_into_buf(sock, buf, n):
    mv = memoryview(buf)[:n]
    got = 0
    while got < n:
        r = sock.recv_into(mv[got:])
        if r == 0:
            raise ConnectionError("peer closed")
        got += r
    return mv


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
    shm_mm = None
    shm_mv = None
    shm_env = os.environ.get("FXDNA_SHM_FD")
    if shm_env:
        sfd = None
        try:
            sfd = int(shm_env)
            shm_mm = mmap.mmap(
                sfd, 16 * 1024 * 1024, mmap.MAP_SHARED, mmap.PROT_READ
            )
            shm_mv = memoryview(shm_mm)
        except (ValueError, OSError):
            if shm_mm is not None:
                shm_mm.close()
            shm_mm = None
            shm_mv = None
        finally:
            if sfd is not None:
                try:
                    os.close(sfd)
                except OSError:
                    pass
    hdr_buf = bytearray(MAX_HEADER)
    len_buf = bytearray(4)
    in_buf = bytearray(3 * 320 * 320 * 4)
    pipe, generation = None, 0
    expect_shape = (1, 3, 320, 320)
    expect_bytes = 3 * 320 * 320 * 4
    try:
        return _serve_loop(
            sock, shm_mv, hdr_buf, len_buf, in_buf,
            pipe, generation, expect_shape, expect_bytes,
        )
    finally:
        if shm_mv is not None:
            shm_mv.release()
        if shm_mm is not None:
            shm_mm.close()


def _serve_loop(
    sock, shm_mv, hdr_buf, len_buf, in_buf,
    pipe, generation, expect_shape, expect_bytes,
):
    while True:
        try:
            recv_into_buf(sock, len_buf, 4)
            (hlen,) = struct.unpack("!I", len_buf)
        except ConnectionError:
            return 0
        if hlen == 0 or hlen > MAX_HEADER:
            return 2
        try:
            header = json.loads(bytes(recv_into_buf(sock, hdr_buf, hlen)).decode())
        except ConnectionError:
            return 0
        plen = int(header.get("payload_length", 0))
        if plen < 0 or plen > 16 * 1024 * 1024:
            return 2
        if plen > len(in_buf):
            in_buf = bytearray(plen)
        try:
            payload_mv = recv_into_buf(sock, in_buf, plen) if plen else b""
        except ConnectionError:
            return 0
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
                art = header.get("artifact_path") or ""
                cc = int(header.get("class_count", 0))
                if not art or cc <= 0:
                    fail(
                        "STATUS",
                        "INVALID_ARGS",
                        "LOAD needs artifact_path and class_count",
                    )
                    continue
                pipe, _manifest = npu_pipeline.NpuPipeline.from_artifact(art)
                out_ch = 4 + pipe.class_count
                if out_ch != 4 + cc:
                    pipe = None
                    fail(
                        "STATUS",
                        "INVALID_MODEL",
                        f"artifact head has {out_ch} channels, "
                        f"class_count {cc} needs {4 + cc}",
                    )
                    continue
                sz = int(getattr(pipe.P, "input_size", 320))
                expect_shape = (1, 3, sz, sz)
                expect_bytes = 3 * sz * sz * 4
                if len(in_buf) < expect_bytes:
                    in_buf = bytearray(expect_bytes)
                generation = int(header.get("worker_generation", 0))
                base["worker_generation"] = generation
                head_tag = (
                    "head_decode_native_dfl"
                    if pipe.dfl_head is not None
                    else "head_decode_onnxruntime"
                )
                cpu_work = pipe.describe()["cpu_host_passes"] + [head_tag, "nms"]
                send(
                    sock,
                    dict(
                        base,
                        message_type="STATUS",
                        state="LOADED",
                        shm_ready=shm_mv is not None,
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

                shape = tuple(int(v) for v in spec.get("shape", ()))
                dtype_name = spec.get("dtype", "")
                if dtype_name != "float32":
                    raise ValueError(
                        f"unsupported dtype {dtype_name!r}: only the "
                        "serving contract's float32 input is accepted"
                    )
                if shape != expect_shape:
                    raise ValueError(f"shape {shape} is not {expect_shape}")
                if "shm_length" in header:
                    if shm_mv is None or plen != 0:
                        raise ValueError("shared-memory INFER unavailable")
                    shm_len = int(header["shm_length"])
                    if shm_len < 0 or shm_len > len(shm_mv):
                        raise ValueError(f"shm_length {shm_len} out of range")
                    if shm_len != expect_bytes:
                        raise ValueError(
                            f"byte count {shm_len} != shape product {expect_bytes}"
                        )
                    infer_mv = shm_mv[:shm_len]
                else:
                    if plen != expect_bytes:
                        raise ValueError(
                            f"byte count {plen} != shape product {expect_bytes}"
                        )
                    infer_mv = payload_mv
                x = np.frombuffer(infer_mv, dtype=np.float32).reshape(shape)
                det = pipe.infer_detections(x)
                body = np.ascontiguousarray(det, dtype="<f4").tobytes()
                if not np.isfinite(det).all():
                    fail("RESULT", "DEVICE_FAULT", "non-finite decoded result")
                    return 3
                if len(body) != RESULT_BYTES:
                    fail("RESULT", "INVALID_RESULT", "decoded frame malformed")
                    continue
                send(sock, dict(base, message_type="RESULT"), body)
            except hostpass.NonFiniteOutput as e:
                # Non-finite NPU output: a device fault, never a client error.
                fail("RESULT", "DEVICE_FAULT", str(e))
                return 3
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
