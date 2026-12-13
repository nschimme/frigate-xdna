"""One XDNA1 detector pipeline: plan + weights + NPU segments + native host passes.

Explicit CPU work (nothing is hidden): `describe()` lists the NPU segments and the
host steps; host passes run natively on the bf16 buffer (`hostpass.c`); head decode
runs natively in C (`hp_decode_dfl_heads`) when the verified DFL contract is present,
or falls back to ONNX Runtime on one CPU thread. A hung NPU raises NpuTimeout.
"""

import collections
import os
import tempfile
import time

import numpy as np

from . import hostpass, plan, plan_exec, plan_model, postproc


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
        head_onnx,
        xclbin_path,
        stream_paths,
        weights_u16,
        wait_timeout_ms=5000,
        dfl_head=None,
    ):
        import pyxrt

        self.pyxrt = pyxrt
        self.timeout_ms = wait_timeout_ms
        self.P = P
        self.heads = list(heads)
        self.dfl_head = dfl_head
        if isinstance(head_onnx, (bytes, bytearray)):
            self._head_onnx_bytes = bytes(head_onnx)
        else:
            with open(head_onnx, "rb") as f:
                self._head_onnx_bytes = f.read()
        self._head_session = None
        if dfl_head is None:
            self._ensure_head_session()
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
        self.bC = pyxrt.bo(
            self.dev, self.n * 2, pyxrt.bo.host_only, self.k.group_id(5)
        )
        self.a16 = np.frombuffer(self.bC.map(), dtype=np.uint16, count=self.n)
        self.a16[:] = 0
        self.bC.sync(self.TO)  # zeroed once; plane pads / borders rely on it
        self.hp = hostpass.HostPasses(P, self.a16)
        if self.dfl_head is not None:
            self.hp.prepare_dfl_head(self.dfl_head)
        self.streams = {}
        for seg in P.segments:
            arr = np.fromfile(stream_paths[seg], dtype=np.uint8)
            bo = pyxrt.bo(
                self.dev, arr.nbytes, pyxrt.bo.cacheable, self.k.group_id(1)
            )
            bo.write(arr, 0)
            bo.sync(self.TO)
            self.streams[seg] = (bo, arr.nbytes)
        # One run object per segment, arguments bound once: every dispatch
        # takes the same buffers, so a request only has to start it.
        self.runs = {seg: self._new_run(seg) for seg in self.streams}
        self.seg_ms = {s: collections.deque(maxlen=512) for s in P.segments}
        self._ex = None
        self._compile_ops()

    def _ensure_head_session(self):
        if self._head_session is None:
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.log_severity_level = 3
            so.intra_op_num_threads = 1
            so.add_session_config_entry("session.intra_op.allow_spinning", "0")
            self._head_session = ort.InferenceSession(
                self._head_onnx_bytes, so, providers=["CPUExecutionProvider"]
            )
        return self._head_session

    @property
    def head(self):
        return self._ensure_head_session()

    @property
    def class_count(self):
        if self.dfl_head is not None:
            return int(self.dfl_head["class_count"])
        return int(self.head.get_outputs()[0].shape[1]) - 4

    def _compile_ops(self):
        ops = []
        steps = self.P.steps
        i = 0
        while i < len(steps):
            st = steps[i]
            if st[0] == "host":
                hp = st[1]
                src_sync = None
                if hp.kind not in ("planes_img", "im2col_img"):
                    off, n = self._rng(hp.src)
                    src_sync = (n * 2, off * 2)
                dst_syncs = [(n * 2, off * 2) for off, n in self._dst(hp)]
                ops.append(("host", hp, src_sync, dst_syncs))
                i += 1
                continue
            j = i
            while j < len(steps) and steps[j][0] == "layer":
                j += 1
            seg = (steps[i][1], steps[j - 1][1] + 1)
            ops.append(("npu", seg))
            i = j
        self._exec_ops = ops
        self._head_syncs = [
            (n * 2, off * 2) for off, n in (self._rng(t) for t in self.heads)
        ]

    @classmethod
    def from_model(
        cls,
        model_path,
        xclbin,
        stream_dir,
        wait_timeout_ms=5000,
        m=plan_model.DEFAULT_TILE_M,
    ):
        import onnx
        from onnx import utils

        from . import make_artifact

        model = plan_model.normalize(onnx.load(model_path))
        P = plan_model.build(model, m)
        errs = plan_model.check(P)
        if errs:
            raise ValueError(f"plan static check failed: {errs[:3]}")
        heads = list(P.head_tensors)
        head_path = os.path.join(
            tempfile.gettempdir(), f"xdna1_head_{os.getpid()}.onnx"
        )
        utils.extract_model(model_path, head_path, heads, [P.output_name])
        try:
            streams = {
                (a, b): os.path.join(stream_dir, f"seg{a}_{b}.bin")
                for a, b in P.segments
            }
            dfl_head = make_artifact.detect_dfl_head(model, P, heads)
            return cls(
                P,
                heads,
                head_path,
                xclbin,
                streams,
                plan_model.weights_blob(P),
                wait_timeout_ms,
                dfl_head=dfl_head,
            )
        finally:
            os.unlink(head_path)

    @classmethod
    def from_artifact(cls, path, wait_timeout_ms=5000):
        """Load a model.rai of the XDNA1 backend (see plan_io)."""
        from . import plan_io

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
                mem["head.onnx"],
                put("model.xclbin"),
                streams,
                weights,
                wait_timeout_ms,
                dfl_head=manifest.get("dfl_head"),
            )
            return pipe, manifest

    def describe(self):
        P = self.P
        head_desc = (
            "native C (hp_decode_dfl_heads): threshold-before-decode DFL + NMS"
            if self.dfl_head is not None
            else "onnxruntime (1 thread): DFL + box decode; NMS: cv2"
        )
        return {
            "npu_segments": [{"layers": [a, b], "count": b - a} for a, b in P.segments],
            "cpu_host_passes": [
                f"{st[1].kind}" for st in P.steps if st[0] == "host"
            ],
            "cpu_head_decode": head_desc,
            "arena_mb": round(self.n * 2 / 1e6, 1),
            "weights_mb": round(P.w_elems * 2 / 1e6, 1),
        }

    # -- ranges ------------------------------------------------------------------------
    def _rng(self, t):
        s = self.P.slots[t]
        r = self.P.regions[s.region]
        return r["base"] + (s.c0 // 32) * r["pix"] * 32, len(s.li) * r["pix"]

    def _dst(self, hp):
        if hp.kind == "im2col_img":
            return [(hp.info["base"], hp.info["pix"] * hp.info["pitch"])]
        if hp.kind.startswith("planes"):
            ch = 32 if hp.kind == "planes_img" else len(self.P.slots[hp.src].li)
            n = hp.info["pix"] * ch
            return [(hp.info["E"], n), (hp.info["O"], n)]
        return [self._rng(hp.dst)]

    def _new_run(self, seg):
        bo, nbytes = self.streams[seg]
        run = self.pyxrt.run(self.k)
        for i, arg in enumerate((3, bo, nbytes, self.bA, self.bW, self.bC)):
            run.set_arg(i, arg)
        return run

    #: why the pipeline must not touch its buffers again, once a run has failed
    _fault: str | None = None

    def _refuse_after_fault(self):
        if self._fault:
            raise NpuTimeout(self._fault)

    def _dispatch(self, seg):
        self._refuse_after_fault()
        t0 = time.perf_counter()
        r = self.runs[seg]
        try:
            r.start()
            state = r.wait(self.timeout_ms)
        except Exception as e:
            # The run may still be in flight, on buffers every segment shares.
            self._fault = f"segment {seg} failed and may still be running: {e}"
            raise NpuTimeout(self._fault) from e
        if state != self.pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
            self._fault = (
                f"segment {seg} did not complete within {self.timeout_ms} ms "
                f"(state {r.state()})"
            )
            raise NpuTimeout(self._fault)
        self.seg_ms[seg].append((time.perf_counter() - t0) * 1e3)

    def _run_steps(self, x_chw, host_pass):
        self._refuse_after_fault()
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
        is_img = hp.kind in ("planes_img", "im2col_img")
        if not is_img:
            off, n = self._rng(hp.src)
            self.bC.sync(self.FROM, n * 2, off * 2)
        self.hp.run(hp, img_chw=x_chw[0] if is_img else None)
        for off, n in self._dst(hp):
            self.bC.sync(self.TO, n * 2, off * 2)

    def _run_host_op(self, hp, img_chw, check_input, src_sync, dst_syncs):
        buf_c, sync_to, sync_from = self.bC, self.TO, self.FROM
        hp_runner = self.hp
        if hp.kind in ("planes_img", "im2col_img"):
            if check_input:
                hp_runner.run_planes_img_chw_checked(hp, img_chw)
            else:
                hp_runner.run(hp, img_chw=img_chw)
        else:
            if src_sync is not None:
                buf_c.sync(sync_from, src_sync[0], src_sync[1])
            hp_runner.run(hp)
        for nbytes, byte_off in dst_syncs:
            buf_c.sync(sync_to, nbytes, byte_off)

    def _run_compiled(self, x_chw, check_input=False):
        self._refuse_after_fault()
        img_chw = x_chw[0]
        buf_c, sync_from = self.bC, self.FROM
        for op in self._exec_ops:
            if op[0] == "npu":
                self._dispatch(op[1])
            else:
                _, hp, src_sync, dst_syncs = op
                self._run_host_op(hp, img_chw, check_input, src_sync, dst_syncs)
        for nbytes, byte_off in self._head_syncs:
            buf_c.sync(sync_from, nbytes, byte_off)

    def head_inputs_native(self, x_chw):
        self._run_compiled(x_chw, check_input=False)
        return {h.name: self.hp.unpack(h.name) for h in self.head.get_inputs()}

    def infer_raw(self, x_chw):
        """x_chw: float32 (1, 3, H, H) contiguous -> raw [1, 4+C, anchors] output."""
        return self.head.run(None, self.head_inputs_native(x_chw))[0]

    def infer_detections(
        self, x_chw, score_threshold=0.25, nms_iou=0.45, max_detections=20
    ):
        """Run full pipeline and decode [max_detections, 6] detections."""
        if self.dfl_head is not None:
            self._run_compiled(x_chw, check_input=True)
            return self.hp.decode_dfl_heads(
                score_thr=score_threshold,
                nms_iou=nms_iou,
                max_det=max_detections,
            )
        from frigate_xdna.models.contracts import RawYoloProfile, decode_yolo_raw

        if not np.isfinite(x_chw).all():
            raise ValueError("tensor contains NaN/Inf")
        raw = self.infer_raw(x_chw)
        if not np.isfinite(raw[0]).all():
            raise hostpass.NonFiniteOutput("raw output contains NaN/Inf")
        sz = float(getattr(self.P, "input_size", 320))
        prof = RawYoloProfile(
            layout="cxcywh",
            coordinate_units="pixels",
            class_count=self.class_count,
            score_threshold=score_threshold,
            nms_iou=nms_iou,
            max_detections=max_detections,
        )
        return decode_yolo_raw(np.asarray(raw[0], dtype=np.float64), prof, (sz, sz))

    def infer(self, x_chw, threshold=0.4):
        """Frigate yolo-generic output: float32 [20, 6]."""
        sz = int(getattr(self.P, "input_size", 320))
        return postproc.post_process_nms_yolo(
            self.infer_raw(x_chw), sz, sz, threshold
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

        if hp.kind == "im2col_img":
            ex.arena[:] = 0
            ex.img = np.ascontiguousarray(x_chw[0].transpose(1, 2, 0))
            ex.im2col_img(hp)
            push(self._dst(hp))
            return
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
