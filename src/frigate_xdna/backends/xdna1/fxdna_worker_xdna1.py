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


class _FrameError(Exception):
    """Invalid header or payload length on the IPC stream."""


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


def _send_error(sock, base, kind, code, msg, **kw):
    send(
        sock,
        dict(base, message_type=kind, error_code=code, error_message=msg[:400], **kw),
    )


def _open_shm():
    shm_env = os.environ.get("FXDNA_SHM_FD")
    if not shm_env:
        return None, None
    sfd = None
    shm_mm = None
    try:
        sfd = int(shm_env)
        shm_mm = mmap.mmap(sfd, 16 * 1024 * 1024, mmap.MAP_SHARED, mmap.PROT_READ)
        return shm_mm, memoryview(shm_mm)
    except (ValueError, OSError):
        if shm_mm is not None:
            shm_mm.close()
        return None, None
    finally:
        if sfd is not None:
            try:
                os.close(sfd)
            except OSError:
                pass


def _read_frame(sock, len_buf, hdr_buf, in_buf):
    try:
        recv_into_buf(sock, len_buf, 4)
    except ConnectionError:
        return None
    (hlen,) = struct.unpack("!I", len_buf)
    if hlen == 0 or hlen > MAX_HEADER:
        raise _FrameError()
    try:
        header = json.loads(bytes(recv_into_buf(sock, hdr_buf, hlen)).decode())
        plen = int(header.get("payload_length", 0))
        if plen < 0 or plen > 16 * 1024 * 1024:
            raise _FrameError()
        if plen > len(in_buf):
            in_buf = bytearray(plen)
        payload_mv = recv_into_buf(sock, in_buf, plen) if plen else b""
    except ConnectionError:
        return None
    return header, plen, payload_mv, in_buf


def _handle_load(sock, header, base, shm_mv, in_buf, state):
    if npu_pipeline is None:
        _send_error(
            sock, base, "STATUS", "WORKER_ENV",
            f"worker runtime unavailable: {_IMPORT_ERROR}",
        )
        return None, state, in_buf
    art = header.get("artifact_path") or ""
    cc = int(header.get("class_count", 0))
    if not art or cc <= 0:
        _send_error(
            sock, base, "STATUS", "INVALID_ARGS",
            "LOAD needs artifact_path and class_count",
        )
        return None, state, in_buf
    try:
        pipe, _manifest = npu_pipeline.NpuPipeline.from_artifact(art)
        out_ch = 4 + pipe.class_count
        if out_ch != 4 + cc:
            _send_error(
                sock, base, "STATUS", "INVALID_MODEL",
                f"artifact head has {out_ch} channels, class_count {cc} needs {4 + cc}",
            )
            return None, (None, state[1], state[2], state[3]), in_buf
        sz = int(getattr(pipe.P, "input_size", 320))
        expect_shape = (1, 3, sz, sz)
        expect_bytes = 3 * sz * sz * 4
        if len(in_buf) < expect_bytes:
            in_buf = bytearray(expect_bytes)
        generation = int(header.get("worker_generation", 0))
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
                worker_generation=generation,
                message_type="STATUS",
                state="LOADED",
                shm_ready=shm_mv is not None,
                explicit_cpu_work=cpu_work,
            ),
        )
        return None, (pipe, generation, expect_shape, expect_bytes), in_buf
    except npu_pipeline.NpuTimeout as e:
        _send_error(sock, base, "STATUS", "DEVICE_FAULT", str(e))
        return 3, state, in_buf
    except Exception as e:  # noqa: BLE001 - reported structurally
        _send_error(sock, base, "STATUS", "INVALID_MODEL", f"{type(e).__name__}: {e}")
        return None, (None, state[1], state[2], state[3]), in_buf


def _resolve_infer_view(header, plen, payload_mv, shm_mv, expect_shape, expect_bytes):
    spec = header.get("tensor_spec") or {}
    shape = tuple(int(v) for v in spec.get("shape", ()))
    dtype_name = spec.get("dtype", "")
    if dtype_name != "float32":
        raise ValueError(
            f"unsupported dtype {dtype_name!r}: only the "
            "serving contract's float32 input is accepted"
        )
    if shape != expect_shape:
        raise ValueError(f"shape {shape} is not {expect_shape}")
    if "shm_length" not in header:
        if plen != expect_bytes:
            raise ValueError(f"byte count {plen} != shape product {expect_bytes}")
        return shape, payload_mv
    if shm_mv is None or plen != 0:
        raise ValueError("shared-memory INFER unavailable")
    shm_len = int(header["shm_length"])
    if shm_len < 0 or shm_len > len(shm_mv):
        raise ValueError(f"shm_length {shm_len} out of range")
    if shm_len != expect_bytes:
        raise ValueError(f"byte count {shm_len} != shape product {expect_bytes}")
    return shape, shm_mv[:shm_len]


def _handle_infer(sock, header, plen, payload_mv, base, shm_mv, state):
    pipe, generation, expect_shape, expect_bytes = state
    if pipe is None or int(header.get("worker_generation", -1)) != generation:
        _send_error(
            sock, base, "RESULT", "INVALID_ARGS", "no loaded model for this generation"
        )
        return None
    try:
        import numpy as np

        shape, infer_mv = _resolve_infer_view(
            header, plen, payload_mv, shm_mv, expect_shape, expect_bytes
        )
        x = np.frombuffer(infer_mv, dtype=np.float32).reshape(shape)
        det = pipe.infer_detections(x)
        body = np.ascontiguousarray(det, dtype="<f4").tobytes()
        if not np.isfinite(det).all():
            _send_error(
                sock, base, "RESULT", "DEVICE_FAULT", "non-finite decoded result"
            )
            return 3
        if len(body) != RESULT_BYTES:
            _send_error(
                sock, base, "RESULT", "INVALID_RESULT", "decoded frame malformed"
            )
            return None
        send(sock, dict(base, message_type="RESULT"), body)
    except hostpass.NonFiniteOutput as e:
        # Non-finite NPU output: a device fault, never a client error.
        _send_error(sock, base, "RESULT", "DEVICE_FAULT", str(e))
        return 3
    except ValueError as e:
        _send_error(sock, base, "RESULT", "INVALID_TENSOR", str(e))
    except Exception as e:  # noqa: BLE001
        if isinstance(e, npu_pipeline.NpuTimeout):
            _send_error(sock, base, "RESULT", "DEVICE_FAULT", str(e))
            return 3
        _send_error(sock, base, "RESULT", "INFER_FAILED", f"{type(e).__name__}: {e}")
    return None


def main(argv):
    fd = (
        int(argv[argv.index("--fd") + 1])
        if "--fd" in argv
        else int(os.environ.get("FXDNA_NATIVE_FD", "3"))
    )
    sock = socket.socket(fileno=fd)
    shm_mm, shm_mv = _open_shm()
    hdr_buf = bytearray(MAX_HEADER)
    len_buf = bytearray(4)
    in_buf = bytearray(3 * 320 * 320 * 4)
    state = (None, 0, (1, 3, 320, 320), 3 * 320 * 320 * 4)
    try:
        return _serve_loop(sock, shm_mv, hdr_buf, len_buf, in_buf, state)
    finally:
        if shm_mv is not None:
            shm_mv.release()
        if shm_mm is not None:
            shm_mm.close()


def _dispatch_msg(sock, header, plen, payload_mv, base, shm_mv, in_buf, state):
    mt = header.get("message_type")
    if mt == "SHUTDOWN":
        try:
            send(sock, dict(base, message_type="STATUS"))
        except OSError:
            pass  # retire() closes its end right after sending SHUTDOWN
        return 0, state, in_buf
    if mt == "STATUS":
        rep = dict(base, message_type="STATUS")
        if state[0] is None:
            rep["error_code"] = "MODEL_NOT_PREPARED"
        send(sock, rep)
        return None, state, in_buf
    if mt == "LOAD":
        return _handle_load(sock, header, base, shm_mv, in_buf, state)
    if mt == "INFER":
        rc = _handle_infer(sock, header, plen, payload_mv, base, shm_mv, state)
        return rc, state, in_buf
    _send_error(sock, base, "STATUS", "INVALID_ARGS", f"unknown message {mt!r}")
    return None, state, in_buf


def _serve_loop(sock, shm_mv, hdr_buf, len_buf, in_buf, state):
    while True:
        try:
            frame = _read_frame(sock, len_buf, hdr_buf, in_buf)
        except _FrameError:
            return 2
        if frame is None:
            return 0
        header, plen, payload_mv, in_buf = frame
        base = {
            "request_id": header.get("request_id", 0),
            "worker_generation": state[1],
        }
        rc, state, in_buf = _dispatch_msg(
            sock, header, plen, payload_mv, base, shm_mv, in_buf, state
        )
        if rc is not None:
            return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv))
