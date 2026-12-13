"""NPU target selection for the XDNA1 backend: detection, cache identity, plumbing."""
import os
import sys
import tempfile
import time
import unittest
from unittest import mock

from frigate_xdna.compiler import xdna1
from frigate_xdna.errors import FxdnaError


def _sysfs(vendor=None, device=None, name="accel0"):
    """Fake sysfs root, with one accel device when ids are given."""
    root = tempfile.mkdtemp()
    if vendor:
        dev = os.path.join(root, "class", "accel", name, "device")
        os.makedirs(dev)
        for key, value in (("vendor", vendor), ("device", device)):
            with open(os.path.join(dev, key), "w") as f:
                f.write(value + "\n")
    return root


class TestDetectTarget(unittest.TestCase):
    def test_no_visible_npu_and_xdna1_build_for_xdna1(self):
        self.assertEqual(xdna1.detect_target({}, _sysfs()), "npu")
        self.assertEqual(xdna1.detect_target({}, _sysfs("0x1022", "0x1502")), "npu")

    def test_xdna2_must_be_asked_for(self):
        root = _sysfs("0x1022", "0x17f0")
        with self.assertRaises(FxdnaError) as cm:
            xdna1.detect_target({}, root)
        self.assertEqual(cm.exception.error_code, "NOT_READY")
        self.assertIn("FXDNA_XDNA1_TARGET=npu2", str(cm.exception))
        self.assertEqual(
            xdna1.detect_target({"FXDNA_XDNA1_TARGET": "npu2"}, root), "npu2")

    def test_the_configured_device_node_is_the_one_inspected(self):
        root = _sysfs("0x1022", "0x17f0", name="accel1")
        with self.assertRaises(FxdnaError):
            xdna1.detect_target({"FXDNA_DEVICE": "/dev/accel/accel1"}, root)
        # trailing whitespace must not turn an XDNA2 device into "none visible"
        with self.assertRaises(FxdnaError):
            xdna1.detect_target({"FXDNA_DEVICE": "/dev/accel/accel1 "}, root)

    def test_unknown_npu_and_bad_override_are_refused(self):
        root_unknown = _sysfs("0x8086", "0x7d1d")
        with self.assertRaises(FxdnaError) as cm:
            xdna1.detect_target({}, root_unknown)
        self.assertEqual(cm.exception.error_code, "NOT_READY")
        root_default = _sysfs()
        with self.assertRaises(FxdnaError) as cm:
            xdna1.detect_target({"FXDNA_XDNA1_TARGET": "npu9"}, root_default)
        self.assertEqual(cm.exception.error_code, "INVALID_CONFIG")


class TestTargetIdentity(unittest.TestCase):
    def _cfg(self, target):
        cfg = xdna1.Xdna1Config(tools_dir=tempfile.mkdtemp(), python=sys.executable,
                                target=target)
        with open(os.path.join(cfg.tools_dir, "compile_model.py"), "w") as f:
            f.write(
                "import json, sys\n"
                "if sys.argv[1:] == ['--identity']:\n"
                "    print(json.dumps({'recipe_config_sha256': 'a',\n"
                "                      'payload_sha256': 'b'}))\n"
                "    raise SystemExit(0)\n"
                "open(sys.argv[3], 'w').write(sys.argv[5])\n"
                "print(json.dumps({'phase': 'DONE', 'source_sha256': 'c'}))\n")
        return cfg

    def test_the_two_generations_never_share_a_cache_identity(self):
        one, two = self._cfg("npu").identity(), self._cfg("npu2").identity()
        self.assertEqual(one["target"], xdna1.TARGET_PROFILE)
        self.assertEqual(one["compat"], xdna1.ARTIFACT_COMPAT_ID)
        self.assertNotEqual(one["target"], two["target"])
        self.assertNotEqual(one["compat"], two["compat"])

    def test_the_target_reaches_the_compile_child(self):
        work = tempfile.mkdtemp()
        job = xdna1.Xdna1CompileJob(
            source_sha256="s" * 64, compile_key="k" * 64,
            source_path=os.path.join(work, "m.onnx"), workdir=work,
            config=self._cfg("npu2"), timeout_s=30.0)
        deadline = time.monotonic() + 20
        while job.poll(0.1) not in job.TERMINAL:
            self.assertLess(time.monotonic(), deadline, "job did not finish")
        self.assertEqual(job.state, "PREPARED")
        with open(job.result.rai_path) as f:
            self.assertEqual(f.read(), "npu2")


class TestSupervisorTargetCheck(unittest.TestCase):
    def test_an_artifact_built_for_the_other_generation_is_not_loaded(self):
        from frigate_xdna import supervisor as sv
        from frigate_xdna.config import load_config

        env = {"FXDNA_BACKEND": "xdna1", "FXDNA_XDNA1_TARGET": "npu"}
        with mock.patch.dict(os.environ, env):
            sup = sv.Supervisor(load_config({}), data_dir=tempfile.mkdtemp())
        try:
            sup.registry.add_artifact("k" * 64, "s" * 64, "a" * 64, 1,
                                      xdna1.RECIPE_ID,
                                      xdna1.TARGETS["npu2"][0])
            with self.assertRaises(FxdnaError) as cm:
                sup._inspect_activation("k" * 64)
            self.assertEqual(cm.exception.error_code, "NOT_PREPARED")
            self.assertIn(
                f"was built for {xdna1.TARGETS['npu2'][0]}", str(cm.exception)
            )
            self.assertTrue(sup._target_ok(xdna1.TARGET_PROFILE))
        finally:
            sup.stop()


class TestResumedJobKey(unittest.TestCase):
    def test_a_job_keyed_for_another_identity_is_refused(self):
        from frigate_xdna.cache.keys import compile_key
        from frigate_xdna.supervisor import Supervisor

        ident = {"payload": "p", "recipe_id": "r", "recipe_cfg": "c",
                 "target": "t", "compat": "v"}
        source = os.path.join(tempfile.mkdtemp(), "model.onnx")
        open(source, "wb").close()
        shape = [1, 3, 320, 320]
        sup = mock.Mock()
        sup._compile_source_path.return_value = source
        sup._identity.return_value = ident
        with mock.patch("frigate_xdna.supervisor._inspect.load_graph_bytes",
                        return_value=(None, None)), \
                mock.patch("frigate_xdna.supervisor._inspect.inspect_model",
                           return_value={"input_shape": shape}):
            key = compile_key("s" * 64, "p", "r", "c", "t", "v",
                              {"shape": shape, "dtype": "float32"})
            Supervisor._check_compile_key(sup, key, "s" * 64)
            with self.assertRaises(FxdnaError) as cm:
                Supervisor._check_compile_key(sup, "k" * 64, "s" * 64)
            self.assertEqual(cm.exception.error_code, "NOT_PREPARED")

if __name__ == "__main__":
    unittest.main()
