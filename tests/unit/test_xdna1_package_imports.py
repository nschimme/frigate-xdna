"""The xdna1 modules moved into a package: no flat `import plan_io`-style
imports of siblings may remain (they only fail on the device path, e.g. LOAD)."""
import ast
import os
import unittest

PKG = os.path.join(os.path.dirname(__file__), "..", "..", "src", "frigate_xdna",
                   "backends", "xdna1")


class TestNoFlatSiblingImports(unittest.TestCase):
    def test_siblings_are_imported_relatively_at_any_depth(self):
        siblings = {f[:-3] for f in os.listdir(PKG) if f.endswith(".py")}
        siblings.discard("__init__")
        bad = []
        for root, _dirs, files in os.walk(PKG):
            for f in files:
                if not f.endswith(".py"):
                    continue
                path = os.path.join(root, f)
                tree = ast.parse(open(path).read())
                for n in ast.walk(tree):
                    mods = []
                    if isinstance(n, ast.Import):
                        mods = [a.name.split(".")[0] for a in n.names]
                    elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
                        mods = [n.module.split(".")[0]]
                    bad += [f"{os.path.relpath(path, PKG)}:{n.lineno} {m}"
                            for m in mods if m in siblings]
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
