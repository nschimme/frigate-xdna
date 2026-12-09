"""The vendor image strips backends/xdna1 down to the adapter (packaging/Dockerfile);
the supervisor must still import and run the vendor backend from that reduced tree."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = os.path.join(os.path.dirname(__file__), "..", "..")


class TestVendorImageScope(unittest.TestCase):
    def test_supervisor_imports_with_the_xdna1_runtime_stripped(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "src")
            shutil.copytree(os.path.join(REPO, "src"), src,
                            ignore=shutil.ignore_patterns("__pycache__"))
            x = os.path.join(src, "frigate_xdna", "backends", "xdna1")
            for n in os.listdir(x):
                if n not in ("__init__.py", "backend.py"):
                    p = os.path.join(x, n)
                    shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
            code = (f"import sys; sys.path.insert(0, {src!r}); "
                    "from frigate_xdna import supervisor as s, config; "
                    "import tempfile; "
                    "sup = s.Supervisor(config.load_config({}), "
                    "data_dir=tempfile.mkdtemp()); "
                    "print(type(sup.backend).__name__); sup.stop()")
            env = {k: v for k, v in os.environ.items() if k != "FXDNA_BACKEND"}
            r = subprocess.run([sys.executable, "-c", code], env=env,
                               capture_output=True, text=True, timeout=60)
            self.assertEqual(r.stdout.strip(), "VendorBackend", r.stderr[-800:])


if __name__ == "__main__":
    unittest.main()
