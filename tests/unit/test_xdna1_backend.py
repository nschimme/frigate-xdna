"""Hardware-free tests of the XDNA1 compile backend and its supervisor wiring.

The compile script is replaced by a tiny stand-in so no toolchain is needed.
"""

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

from frigate_xdna.compiler import xdna1

FAKE_COMPILE = r"""
import json, os, sys
if sys.argv[1:] == ["--identity"]:
    print(json.dumps({"recipe_config_sha256": "a" * 64, "payload_sha256": "b" * 64,
                      "toolchain": "fake"}))
    raise SystemExit(0)
src, work, out = sys.argv[1:4]
mode = open(src).read().strip()
print(json.dumps({"phase": "PLANNING"}), flush=True)
if mode == "fail":
    print("boom: plan static check failed", flush=True)
    raise SystemExit(1)
if mode == "unsupported":
    print("UNSUPPORTED_MODEL: operator Relu (node n1) is not supported", flush=True)
    raise SystemExit(1)
if mode == "hang":
    import time
    time.sleep(60)
os.makedirs(work, exist_ok=True)
open(out, "wb").write(b"rai-bytes")
print(json.dumps({"phase": "STREAM", "segment": [0, 1]}), flush=True)
print(json.dumps({"phase": "DONE", "source_sha256": "c" * 64}), flush=True)
"""


def _tools_dir():
    d = tempfile.mkdtemp()
    p = os.path.join(d, "compile_model.py")
    with open(p, "w") as f:
        f.write(FAKE_COMPILE)
    return d


def _drive(job, limit=20.0):
    t0 = time.monotonic()
    while job.poll(0.1) not in job.TERMINAL:
        if time.monotonic() - t0 > limit:
            raise AssertionError("job did not finish")
        time.sleep(0.05)
    return job.state


class TestXdna1Backend(unittest.TestCase):
    def setUp(self):
        self.tools = _tools_dir()
        self.work = tempfile.mkdtemp()
        self.cfg = xdna1.Xdna1Config(tools_dir=self.tools, python=sys.executable)

    def _job(self, mode, timeout_s=30.0):
        src = os.path.join(self.work, f"src-{mode}.onnx")
        with open(src, "w") as f:
            f.write(mode)
        return xdna1.Xdna1CompileJob(
            source_sha256="s" * 64,
            compile_key="k" * 64,
            source_path=src,
            workdir=os.path.join(self.work, f"w-{mode}"),
            config=self.cfg,
            timeout_s=timeout_s,
        )

    def test_config_from_env(self):
        cfg = xdna1.Xdna1Config.from_env(
            {
                "FXDNA_XDNA1_TOOLS": "/t",
                "FXDNA_XDNA1_PYTHON": "/p/python",
                "FXDNA_XDNA1_JOBS": "2",
                "FXDNA_XDNA1_LIBS": "/a:/b",
            },
            sys_root=tempfile.mkdtemp(),  # no NPU visible, whatever the host has
        )
        self.assertEqual(
            (cfg.tools_dir, cfg.python, cfg.jobs, cfg.lib_dirs),
            ("/t", "/p/python", 2, ("/a", "/b")),
        )
        self.assertEqual(cfg.worker_bin, "/t/fxdna-worker-xdna1")

    def test_identity_comes_from_the_toolchain_interpreter(self):
        ident = self.cfg.identity()
        self.assertEqual(ident["recipe_id"], xdna1.RECIPE_ID)
        self.assertEqual(ident["recipe_cfg"], "a" * 64)
        self.assertEqual(ident["payload"], "b" * 64)
        self.assertEqual(ident["target"], xdna1.TARGET_PROFILE)

    def test_successful_compile_reaches_prepared_with_an_artifact(self):
        job = self._job("ok")
        self.assertEqual(_drive(job), "PREPARED")
        self.assertTrue(job.result.rai_path.endswith("model.rai"))
        with open(job.result.rai_path, "rb") as f:
            self.assertEqual(f.read(), b"rai-bytes")
        self.assertEqual(job.result.bf16_sha256, "c" * 64)
        self.assertEqual(job.BACKEND_ID, xdna1.BACKEND_ID)

    def test_failed_compile_reports_the_reason(self):
        job = self._job("fail")
        self.assertEqual(_drive(job), "COMPILE_FAILED")
        self.assertIn("boom", job.result.error)
        self.assertEqual(job.result.rai_path, "")

    def test_planner_rejection_is_an_unsupported_contract_with_its_reason(self):
        job = self._job("unsupported")
        self.assertEqual(_drive(job), "UNSUPPORTED_CONTRACT")
        self.assertIn("operator Relu", job.result.detail)
        self.assertEqual(job.result.rai_path, "")

    def test_failure_detail_carries_the_compiler_output_not_the_success_summary(self):
        job = self._job("fail")
        _drive(job)
        self.assertIn("boom", job.result.detail)

    def test_timeout_kills_the_compiler_and_fails(self):
        job = self._job("hang", timeout_s=1.0)
        self.assertEqual(_drive(job), "COMPILE_FAILED")
        self.assertEqual(job.result.returncode, 124)

    def test_phase_follows_the_compiler_progress(self):
        job = self._job("ok")
        self.assertEqual(job.phase, "QUEUED")
        _drive(job)
        self.assertEqual(job.phase, "PREPARED")


class TestRuntimeReport(unittest.TestCase):
    def test_host_info_reports_the_distro_runtime_for_xdna1(self):
        from frigate_xdna.runtime_versions import embedded_runtime

        rt = embedded_runtime("xdna1")
        self.assertEqual(rt["recipe"], "xdna1-bf16-v1")
        self.assertEqual(rt["flexmlrt"], "n/a")
        self.assertEqual(rt["xrt"], rt["xdna_shim"])
        # default (vendor appliance) report is unchanged
        self.assertEqual(embedded_runtime()["recipe"], "bf16-vaiml-v1")


class TestSupervisorSelection(unittest.TestCase):
    def setUp(self):
        # These build a real Supervisor: pin the target so the host's NPU (and a
        # developer's own setting) cannot change the outcome.
        from unittest import mock

        patch = mock.patch.dict(os.environ, {"FXDNA_XDNA1_TARGET": "npu"})
        patch.start()
        self.addCleanup(patch.stop)

    def test_env_selects_the_backend_and_its_cache_identity(self):
        from unittest import mock

        from frigate_xdna.config import load_config
        from frigate_xdna.supervisor import Supervisor

        tools = _tools_dir()
        data = tempfile.mkdtemp()
        old = {
            k: os.environ.get(k)
            for k in ("FXDNA_BACKEND", "FXDNA_XDNA1_TOOLS", "FXDNA_XDNA1_PYTHON")
        }
        os.environ.update(
            FXDNA_BACKEND="xdna1",
            FXDNA_XDNA1_TOOLS=tools,
            FXDNA_XDNA1_PYTHON=sys.executable,
        )
        try:
            sup = Supervisor(load_config({}), data_dir=data)
            try:
                self.assertEqual(sup.compiler_backend_id, xdna1.BACKEND_ID)
                self.assertEqual(
                    sup._worker_bin, os.path.join(tools, "fxdna-worker-xdna1")
                )
                self.assertEqual(sup._identity()["recipe_cfg"], "a" * 64)
                # the key check has its own test (test_xdna1_review_fixes)
                with mock.patch.object(sup, "_check_compile_key"):
                    job = sup._make_backend_job(
                        source_sha256="s" * 64,
                        compile_key="k" * 64,
                        source_path=__file__,
                        job_uuid="u",
                    )
                self.assertIsInstance(job, xdna1.Xdna1CompileJob)
            finally:
                sup.stop()
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_artifacts_of_another_layout_are_neither_reused_nor_activated(self):
        from unittest import mock

        from frigate_xdna.config import load_config
        from frigate_xdna.errors import FxdnaError
        from frigate_xdna.supervisor import Supervisor

        env = {
            "FXDNA_BACKEND": "xdna1",
            "FXDNA_XDNA1_TOOLS": _tools_dir(),
            "FXDNA_XDNA1_PYTHON": sys.executable,
        }
        with mock.patch.dict(os.environ, env):
            sup = Supervisor(load_config({}), data_dir=tempfile.mkdtemp())
        self.addCleanup(sup.stop)
        old, older, new = "0" * 64, "1" * 64, "2" * 64
        for key, compat in (
            (old, "xdna1-artifact-v1"),
            (older, None),  # written before the manifest carried it
            (new, xdna1.ARTIFACT_COMPAT_ID),
        ):
            path = os.path.join(sup.data_dir, "artifacts", key)
            os.makedirs(path)
            manifest = {
                "backend": xdna1.BACKEND_ID,
                "target_profile": xdna1.TARGET_PROFILE,
                "artifact_compat": compat,
            }
            with open(os.path.join(path, "artifact.json"), "w") as f:
                json.dump(manifest, f)
            sup.registry.add_artifact(
                key, "s" * 64, "d" * 64, 1, "r", xdna1.TARGET_PROFILE
            )
        for key in (old, older):
            self.assertFalse(sup._backend_ok(key))
            with self.assertRaises(FxdnaError) as cm:
                sup._inspect_activation(key)
            self.assertEqual(cm.exception.error_code, "NOT_PREPARED")
            self.assertIn("prepare the model again", str(cm.exception))
        self.assertTrue(sup._backend_ok(new))
        sup.registry.create_job("job", "local://m", old, "boot")
        sup.registry.execute("UPDATE jobs SET stage='PREPARED' WHERE uuid='job'")
        with self.assertRaises(FxdnaError) as cm:
            sup.activate("local://m")
        self.assertEqual(cm.exception.error_code, "NOT_PREPARED")

    def test_reactivating_the_live_artifact_is_a_noop_on_xdna1(self):
        from frigate_xdna.config import load_config
        from frigate_xdna.supervisor import Supervisor

        class LiveWorker:
            loaded = True
            generation = 1

            def alive(self):
                return True

        tools = _tools_dir()
        env = {
            "FXDNA_BACKEND": "xdna1",
            "FXDNA_XDNA1_TOOLS": tools,
            "FXDNA_XDNA1_PYTHON": sys.executable,
        }
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            sup = Supervisor(load_config({}), data_dir=tempfile.mkdtemp())
            try:
                w = LiveWorker()
                sup._worker, sup._worker_compile_key = w, "k" * 64
                self.assertTrue(sup.activate_worker("k" * 64))
                self.assertIs(sup._worker, w)  # no retire, no respawn
                # a different key goes through the normal path (and is refused
                # here because no such artifact exists)
                self.assertFalse(sup.activate_worker("z" * 64))
            finally:
                sup._worker = None
                sup.stop()
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_default_backend_keeps_the_vendor_identity(self):
        from frigate_xdna import supervisor as sv
        from frigate_xdna.config import load_config

        data = tempfile.mkdtemp()
        os.environ.pop("FXDNA_BACKEND", None)
        sup = sv.Supervisor(load_config({}), data_dir=data)
        try:
            self.assertIsNone(sup.xdna1)
            self.assertEqual(sup._identity()["recipe_id"], sv.RECIPE_ID)
            self.assertEqual(sup._identity()["target"], sv.TARGET_PROFILE)
        finally:
            sup.stop()


class TestGeneratorRefusal(unittest.TestCase):
    def test_a_refused_layer_is_an_unsupported_model(self):
        from unittest import mock

        from frigate_xdna.backends.xdna1 import compile_model

        said = "UNSUPPORTED_MODEL: layer 0 needs more DMA transfers"
        done = subprocess.CompletedProcess([], 1, "", said + "\n")
        args = dict.fromkeys(
            ("layers", "segments", "a_elems", "w_elems", "act_elems", "sink"), "0"
        )
        with mock.patch.object(compile_model.subprocess, "run", return_value=done):
            with self.assertRaises(SystemExit) as cm:
                compile_model.build_stream(args, (0, 1), tempfile.mkdtemp())
        self.assertEqual(str(cm.exception), said)


class TestCompileSerialisation(unittest.TestCase):
    def test_two_jobs_never_compile_at_the_same_time(self):
        script = (
            "import os, sys, time\n"
            "src, work, out = sys.argv[1:4]\n"
            "log = open(src).read().strip()\n"
            "open(log, 'a').write('start %f\\n' % time.time())\n"
            "time.sleep(0.6)\n"
            "os.makedirs(work, exist_ok=True)\n"
            "open(out, 'wb').write(b'x')\n"
            "open(log, 'a').write('end %f\\n' % time.time())\n"
            "print('{\"phase\": \"DONE\", \"source_sha256\": \"c\"}', flush=True)\n"
        )
        tools = tempfile.mkdtemp()
        with open(os.path.join(tools, "compile_model.py"), "w") as f:
            f.write(script)
        work = tempfile.mkdtemp()
        log = os.path.join(work, "log.txt")
        cfg = xdna1.Xdna1Config(tools_dir=tools, python=sys.executable)
        jobs = []
        for i in range(2):
            src = os.path.join(work, f"s{i}.onnx")
            with open(src, "w") as f:
                f.write(log)
            jobs.append(xdna1.Xdna1CompileJob(
                source_sha256="s" * 64, compile_key=str(i) * 64, source_path=src,
                workdir=os.path.join(work, f"w{i}"), config=cfg, timeout_s=30.0))
        for j in jobs:
            j.poll(0.1)  # both start their threads
        self.assertEqual([_drive(j) for j in jobs], ["PREPARED", "PREPARED"])
        events = [ln.split() for ln in open(log).read().splitlines()]
        self.assertEqual([e[0] for e in events], ["start", "end", "start", "end"])
        self.assertLessEqual(float(events[1][1]), float(events[2][1]))


class TestConfigErrors(unittest.TestCase):
    def test_unknown_backend_name_is_refused_not_silently_vendor(self):
        from unittest import mock

        from frigate_xdna import supervisor as sv
        from frigate_xdna.config import load_config
        from frigate_xdna.errors import FxdnaError

        with mock.patch.dict(os.environ, {"FXDNA_BACKEND": "xdna"}):
            with self.assertRaises(FxdnaError) as cm:
                sv.Supervisor(load_config({}), data_dir=tempfile.mkdtemp())
        self.assertEqual(cm.exception.error_code, "INVALID_CONFIG")

    def test_bad_jobs_value_is_a_config_error(self):
        from frigate_xdna.errors import FxdnaError

        for bad in ("0", "-2", "many"):
            with self.assertRaises(FxdnaError, msg=bad):
                xdna1.Xdna1Config.from_env({"FXDNA_XDNA1_JOBS": bad})

    def test_broken_toolchain_identity_is_a_structured_not_ready_error(self):
        from frigate_xdna.errors import FxdnaError

        tools = tempfile.mkdtemp()
        with open(os.path.join(tools, "compile_model.py"), "w") as f:
            f.write("import sys; print('not json'); sys.exit(0)\n")
        cfg = xdna1.Xdna1Config(tools_dir=tools, python=sys.executable)
        with self.assertRaises(FxdnaError) as cm:
            cfg.identity()
        self.assertEqual(cm.exception.error_code, "NOT_READY")
        cfg2 = xdna1.Xdna1Config(tools_dir=tools, python="/nonexistent/python")
        with self.assertRaises(FxdnaError):
            cfg2.identity()


if __name__ == "__main__":
    unittest.main()


class TestChildPythonPath(unittest.TestCase):
    def test_only_a_dedicated_src_dir_is_put_on_pythonpath(self):
        from unittest import mock

        from frigate_xdna.compiler import xdna1

        def run(names):
            with (
                mock.patch.object(xdna1.os, "listdir", return_value=names),
            ):
                return xdna1.child_env_pythonpath()

        self.assertEqual(
            run(["frigate_xdna", "__pycache__", "x.egg-info"]),
            {"PYTHONPATH": xdna1._SRC_ROOT},
        )
        # shared site-packages: would shadow the child's own numpy/onnx
        self.assertEqual(run(["frigate_xdna", "numpy", "onnx"]), {})
