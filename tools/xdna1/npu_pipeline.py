"""One XDNA1 detector pipeline: plan + weights + NPU segments + native host passes.

Explicit CPU work (nothing is hidden): `describe()` lists the NPU segments and the
host steps; host passes run natively on the bf16 buffer (`hostpass.c`), the head
decode (DFL / box decode, from the six head-conv outputs) is ONNX Runtime on one CPU
thread, NMS is cv2. A hung NPU raises NpuTimeout (never blocks forever).
"""

import collections
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hostpass  # noqa: E402
import plan  # noqa: E402
import plan_exec  # noqa: E402
import plan_model  # noqa: E402
import postproc  # noqa: E402


class NpuTimeout(RuntimeError):
    """An NPU dispatch did not complete in time.

    The device may need a reset (module reload needs sudo): do not retry blindly.
    """


class NpuPipeline:
    """Device-side pipeline of one plan.

    Build it with `from_model` (tools, tests) or `from_artifact` (the worker).
    """

    def __init__(
        self,
        P,
        heads,
        head_onnx_path,
        xclbin_path,
        stream_paths,
        weights_u16,
        wait_timeout_ms=5000,
    ):
        import onnxruntime as ort
        import pyxrt

        self.pyxrt = pyxrt
        self.timeout_ms = wait_timeout_ms
        self.P = P
        self.heads = list(heads)
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.intra_op_num_threads = 1
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.head = ort.InferenceSession(
            head_onnx_path, so, providers=["CPUExecutionProvider"]
        )
        S = pyxrt.xclBOSyncDirection
        self.TO, self.FROM = S.XCL_BO_SYNC_BO_TO_DEVICE, S.XCL_BO_SYNC_BO_FROM_DEVICE
        self.dev = pyxrt.device(0)
        xcl = pyxrt.xclbin(xclbin_path)
        self.dev.register_xclbin(xcl)
        ctx = pyxrt.hw_context(self.dev, xcl.get_uuid())
        self.k = pyxrt.kernel(ctx, xcl.get_kernels()[0].get_name())
        blob = np.ascontiguousarray(weights_u16, dtype=np.uint16)
        if blob.size != P.w_elems:
            raise ValueError(
                f"weights hold {blob.size} elements, the plan needs {P.w_elems}"
            )
        self.bA = pyxrt.bo(
            self.dev, P.a_elems * 2, pyxrt.bo.host_only, self.k.group_id(3)
        )
        self.bA.write(bytes(P.a_elems * 2), 0)
        self.bA.sync(self.TO)
        self.bW = pyxrt.bo(
            self.dev, blob.size * 2, pyxrt.bo.host_only, self.k.group_id(4)
        )
        self.bW.write(blob.tobytes(), 0)
        self.bW.sync(self.TO)
        self.n = P.act_elems
        self.bC = pyxrt.bo(self.dev, self.n * 2, pyxrt.bo.host_only, self.k.group_id(5))
        self.a16 = np.frombuffer(self.bC.map(), dtype=np.uint16, count=self.n)
        self.a16[:] = 0
        self.bC.sync(self.TO)  # zeroed once; plane pads / borders rely on it
        self.hp = hostpass.HostPasses(P, self.a16)
        self.streams = {}
        for seg in P.segments:
            arr = np.fromfile(stream_paths[seg], dtype=np.uint8)
            bo = pyxrt.bo(self.dev, arr.nbytes, pyxrt.bo.cacheable, self.k.group_id(1))
            bo.write(arr, 0)
            bo.sync(self.TO)
            self.streams[seg] = (bo, arr.nbytes)
        self.seg_ms = {s: collections.deque(maxlen=512) for s in P.segments}
        self._ex = None

    @classmethod
    def from_model(cls, model_path, xclbin, stream_dir, wait_timeout_ms=5000, m=128):
        import onnx
        from onnx import shape_inference, utils

        model = shape_inference.infer_shapes(onnx.load(model_path))
        P = plan_model.build(model, m)
        errs = plan_model.check(P)
        if errs:
            raise ValueError(f"plan static check failed: {errs[:3]}")
        heads = [e.out_tensor for e in P.layers if e.spec.mode == 0]
        head_path = os.path.join(
            tempfile.gettempdir(), f"xdna1_head_{os.getpid()}.onnx"
        )
        utils.extract_model(model_path, head_path, heads, ["output"])
        try:
            streams = {
                (a, b): os.path.join(stream_dir, f"seg{a}_{b}.bin")
                for a, b in P.segments
            }
            return cls(
                P,
                heads,
                head_path,
                xclbin,
                streams,
                plan_model.weights_blob(P),
                wait_timeout_ms,
            )
        finally:
            os.unlink(head_path)

    @classmethod
    def from_artifact(cls, path, wait_timeout_ms=5000):
        """Load a model.rai of the XDNA1 backend (see plan_io)."""
        import plan_io

        manifest, mem = plan_io.read(path)
        P = plan_io.load_runtime_plan(manifest["plan"])
        with tempfile.TemporaryDirectory(prefix="fxdna-xdna1-") as d:
            os.chmod(d, 0o700)

            def put(name):
                p = os.path.join(d, name)
                with open(p, "wb") as f:
                    f.write(mem[name])
                return p

            streams = {}
            for a, b in P.segments:
                name = f"seg{a}_{b}.bin"
                if name not in mem:
                    raise ValueError(f"artifact lacks the stream for layers {a}:{b}")
                streams[(a, b)] = put(name)
            weights = np.frombuffer(mem["weights.bf16"], dtype="<u2")
            pipe = cls(
                P,
                P.heads,
                put("head.onnx"),
                put("model.xclbin"),
                streams,
                weights,
                wait_timeout_ms,
            )
            return pipe, manifest

    def describe(self):
        P = self.P
        return {
            "npu_segments": [{"layers": [a, b], "count": b - a} for a, b in P.segments],
            "cpu_host_passes": [
                f"{st[1].kind}" for st in P.steps if st[0] == "host"
            ],
            "cpu_head_decode": (
                "onnxruntime (1 thread): DFL + box decode of the six head-conv "
                "outputs; NMS: cv2"
            ),
            "arena_mb": round(self.n * 2 / 1e6, 1),
            "weights_mb": round(P.w_elems * 2 / 1e6, 1),
        }

    # -- ranges ------------------------------------------------------------------------
    def _rng(self, t):
        s = self.P.slots[t]
        r = self.P.regions[s.region]
        return r["base"], r["pix"] * r["pitch"]

    def _dst(self, hp):
        if hp.kind.startswith("planes"):
            ch = 32 if hp.kind == "planes_img" else len(self.P.slots[hp.src].li)
            n = hp.info["pix"] * ch
            return [(hp.info["E"], n), (hp.info["O"], n)]
        return [self._rng(hp.dst)]

    def _dispatch(self, seg):
        bo, nbytes = self.streams[seg]
        t0 = time.perf_counter()
        r = self.k(3, bo, nbytes, self.bA, self.bW, self.bC)
        if r.wait(self.timeout_ms) != self.pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
            raise NpuTimeout(
                f"segment {seg} did not complete within {self.timeout_ms} ms "
                f"(state {r.state()})"
            )
        self.seg_ms[seg].append((time.perf_counter() - t0) * 1e3)

    def _run_steps(self, x_chw, host_pass):
        steps = self.P.steps
        i = 0
        while i < len(steps):
            st = steps[i]
            if st[0] == "host":
                host_pass(st[1], x_chw)
                i += 1
                continue
            j = i
            while j < len(steps) and steps[j][0] == "layer":
                j += 1
            self._dispatch((steps[i][1], steps[j - 1][1] + 1))
            i = j

    # -- native path -------------------------------------------------------------------
    def _host_native(self, hp, x_chw):
        if hp.kind != "planes_img":
            off, n = self._rng(hp.src)
            self.bC.sync(self.FROM, n * 2, off * 2)
        self.hp.run(hp, img_chw=x_chw[0] if hp.kind == "planes_img" else None)
        for off, n in self._dst(hp):
            self.bC.sync(self.TO, n * 2, off * 2)

    def head_inputs_native(self, x_chw):
        self._run_steps(x_chw, self._host_native)
        for t in self.heads:
            off, n = self._rng(t)
            self.bC.sync(self.FROM, n * 2, off * 2)
        return {h.name: self.hp.unpack(h.name) for h in self.head.get_inputs()}

    def infer_raw(self, x_chw):
        """x_chw: float32 (1, 3, 320, 320) contiguous -> [1, 22, 2100] output."""
        return self.head.run(None, self.head_inputs_native(x_chw))[0]

    def infer(self, x_chw, threshold=0.4):
        """Frigate yolo-generic output: float32 [20, 6]."""
        return postproc.post_process_nms_yolo(
            self.infer_raw(x_chw), 320, 320, threshold
        )

    # -- numpy reference path (same arena, same device): for equivalence tests only ----
    def _host_numpy(self, hp, x_chw):
        ex = self._ex

        def pull(rs):
            for off, n in rs:
                self.bC.sync(self.FROM, n * 2, off * 2)
                ex.arena[off : off + n] = plan.from_bf16_bits(self.a16[off : off + n])

        def push(rs):
            for off, n in rs:
                self.a16[off : off + n] = plan.bf16_bits(ex.arena[off : off + n])
                self.bC.sync(self.TO, n * 2, off * 2)

        if hp.kind == "planes_img":
            ex.arena[:] = 0
            ex.img = np.ascontiguousarray(x_chw[0].transpose(1, 2, 0))
            ex.planes_img(hp)
            push(self._dst(hp))
            return
        pull([self._rng(hp.src)])
        (ex.planes if hp.kind.startswith("planes") else ex.host_map)(hp)
        push(self._dst(hp))

    def infer_raw_numpy(self, x_chw):
        if self._ex is None:
            raise RuntimeError("call attach_exec(model) first")
        self._run_steps(x_chw, self._host_numpy)
        for t in self.heads:
            off, n = self._rng(t)
            self.bC.sync(self.FROM, n * 2, off * 2)
            self._ex.arena[off : off + n] = plan.from_bf16_bits(
                self.a16[off : off + n]
            )
        ins = {
            h.name: self._ex.get(h.name).transpose(2, 0, 1)[None]
            for h in self.head.get_inputs()
        }
        return self.head.run(None, ins)[0]

    def attach_exec(self, model):
        self._ex = plan_exec.Exec(self.P, model, fp32=False)
