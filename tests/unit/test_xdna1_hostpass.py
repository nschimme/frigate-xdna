import os
import shutil
import subprocess
import sys
import unittest

_tool = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__), "..", "..", "tools", "xdna1", "test_hostpass.py"
    )
)


@unittest.skipUnless(
    shutil.which("gcc")
    and os.environ.get("MODEL")
    and os.path.exists(os.environ.get("MODEL", "")),
    "needs gcc and MODEL=<yolov9 onnx>",
)
class TestNativeHostPasses(unittest.TestCase):
    def test_native_passes_match_numpy_executor_bit_for_bit(self):
        r = subprocess.run(
            [sys.executable, _tool],
            capture_output=True,
            text=True,
            env=dict(os.environ, HOSTPASS_BUILD=os.environ.get("TMPDIR", "/tmp")),
            timeout=900,
        )
        self.assertIn("RESULT: PASS", r.stdout, r.stdout[-2000:] + r.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
