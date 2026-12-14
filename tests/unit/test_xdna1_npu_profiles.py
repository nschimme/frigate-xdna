"""Device profiles: what differs between NPU generations, and what is refused."""
import dataclasses
import unittest

from frigate_xdna import npu_profiles
from frigate_xdna.compiler import xdna1


class TestDeviceProfiles(unittest.TestCase):
    def test_the_cache_identity_comes_from_the_profiles(self):
        self.assertEqual(sorted(npu_profiles.PROFILES), ["npu", "npu2"])
        for dev, prof in npu_profiles.PROFILES.items():
            self.assertEqual(npu_profiles.profile(dev), prof)
            self.assertEqual(xdna1.TARGETS[dev], (prof.target_profile, prof.compat_id))
        ids = [(p.target_profile, p.compat_id) for p in npu_profiles.PROFILES.values()]
        self.assertEqual(len(set(ids)), len(ids))

    def test_what_the_code_cannot_follow_yet_is_refused(self):
        npu2 = npu_profiles.PROFILES["npu2"]
        for change, said in (({"cols": 8}, "8 columns"), ({"mmul": (8, 8, 4)}, "tile")):
            with self.assertRaisesRegex(ValueError, said):
                npu_profiles.check_supported(dataclasses.replace(npu2, **change))
        with self.assertRaisesRegex(ValueError, "unknown NPU device"):
            npu_profiles.profile("npu9")


if __name__ == "__main__":
    unittest.main()
