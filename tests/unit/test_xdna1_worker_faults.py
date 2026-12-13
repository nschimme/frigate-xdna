"""XDNA1 worker error classification (host-only, fake pipeline, no device).

Non-finite NPU output is a device fault (supervisor drops + inhibits); a bad
client tensor is not.
"""
import json
import socket
import struct
import threading
import unittest
from unittest import mock

import numpy as np

from frigate_xdna.backends.xdna1 import fxdna_worker_xdna1 as w
from frigate_xdna.backends.xdna1 import hostpass


class _FakePipe:
    class_count = 18
    dfl_head = None

    class P:  # noqa: N801 - mimics the plan object
        input_size = 320

    def __init__(self, behaviour):
        self._b = behaviour

    def describe(self):
        return {"cpu_host_passes": []}

    def infer_detections(self, x):
        return self._b(x)


def _send(sock, header, payload=b""):
    header = dict(header, protocol_version=1, payload_length=len(payload))
    js = json.dumps(header).encode()
    sock.sendall(struct.pack("!I", len(js)) + js + payload)


def _recv(sock):
    def exact(n):
        buf = b""
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("closed")
            buf += chunk
        return buf

    (hlen,) = struct.unpack("!I", exact(4))
    header = json.loads(exact(hlen))
    return header, exact(header["payload_length"])


@unittest.skipIf(
    w.npu_pipeline is None, f"worker runtime unavailable: {w._IMPORT_ERROR}"
)
class TestWorkerFaultClassification(unittest.TestCase):
    def _run(self, behaviour, n_requests=1, x=None):
        sup, child = socket.socketpair()
        self.addCleanup(sup.close)
        sup.settimeout(10)
        result = {}
        fake = _FakePipe(behaviour)

        def serve():
            with mock.patch.object(
                w.npu_pipeline.NpuPipeline, "from_artifact",
                return_value=(fake, {}),
            ):
                result["rc"] = w.main(["--fd", str(child.detach())])

        t = threading.Thread(target=serve, daemon=True)
        t.start()
        _send(sup, {"message_type": "LOAD", "request_id": 1, "artifact_path": "/x",
                    "class_count": 18, "worker_generation": 1})
        hdr, _ = _recv(sup)
        self.assertEqual(hdr.get("state"), "LOADED", hdr)
        x = np.zeros((1, 3, 320, 320), np.float32) if x is None else x
        replies = []
        for i in range(n_requests):
            _send(sup, {"message_type": "INFER", "request_id": 10 + i,
                        "worker_generation": 1,
                        "tensor_spec": {"shape": [1, 3, 320, 320],
                                        "dtype": "float32"}}, x.tobytes())
            replies.append(_recv(sup)[0])
        return t, sup, result, replies

    def test_non_finite_npu_output_is_a_device_fault_and_the_worker_exits(self):
        def boom(_x):
            raise hostpass.NonFiniteOutput("raw output contains NaN/Inf")

        t, sup, result, replies = self._run(boom)
        self.assertEqual(replies[0]["error_code"], "DEVICE_FAULT")
        t.join(10)
        self.assertFalse(t.is_alive())
        self.assertEqual(result["rc"], 3)

    def test_non_finite_decoded_frame_is_a_device_fault(self):
        t, sup, result, replies = self._run(
            lambda _x: np.full((20, 6), np.nan, np.float32))
        self.assertEqual(replies[0]["error_code"], "DEVICE_FAULT")
        t.join(10)
        self.assertEqual(result["rc"], 3)

    def test_bad_client_tensor_stays_invalid_tensor_and_the_worker_serves_on(self):
        def client_error(_x):
            raise ValueError("tensor contains NaN/Inf")

        t, sup, result, replies = self._run(client_error, n_requests=2)
        self.assertEqual([r["error_code"] for r in replies],
                         ["INVALID_TENSOR", "INVALID_TENSOR"])
        self.assertTrue(t.is_alive())  # still serving
        _send(sup, {"message_type": "SHUTDOWN", "request_id": 99,
                    "worker_generation": 1})
        _recv(sup)
        t.join(10)
        self.assertEqual(result["rc"], 0)


@unittest.skipIf(
    w.npu_pipeline is None, f"worker runtime unavailable: {w._IMPORT_ERROR}"
)
class TestFailedRunIsNotRestarted(unittest.TestCase):
    def test_a_failed_run_is_a_device_fault_for_every_segment(self):
        bad, other = mock.Mock(), mock.Mock()
        bad.start.side_effect = RuntimeError("submit failed")
        pipe = w.npu_pipeline.NpuPipeline.__new__(w.npu_pipeline.NpuPipeline)
        pipe.runs = {(0, 1): bad, (1, 2): other}
        for seg in ((0, 1), (0, 1), (1, 2)):
            with self.assertRaises(w.npu_pipeline.NpuTimeout):
                pipe._dispatch(seg)
        with self.assertRaises(w.npu_pipeline.NpuTimeout):
            pipe._run_steps(None, None)
        with self.assertRaises(w.npu_pipeline.NpuTimeout):
            pipe._run_compiled(None)
        self.assertEqual(bad.start.call_count, 1)
        other.start.assert_not_called()

if __name__ == "__main__":
    unittest.main()
