"""Contract tests: raw-YOLO decode semantics shared by the xdna1 paths.

SPEC 7.1: deterministic class-aware NMS, descending score, cap at
max_detections. `hp_decode_dfl_heads` (hostpass.c) is compared to this
reference by tests/unit/test_xdna1_hostpass.py (needs gcc); this file pins
the reference itself, including the edge cases where the vendor C++ decoder
differs (>= vs >, clamping, non-finite handling). Not a test of the vendor
decoder, which is not built on this host.
"""
import unittest

import numpy as np

from frigate_xdna.models.contracts import RawYoloProfile, decode_yolo_raw

WH = (320.0, 320.0)


def _raw(boxes, n_classes=3):
    """boxes: (cx, cy, w, h, class, score) -> raw (4+n_classes, N)."""
    raw = np.zeros((4 + n_classes, len(boxes)), np.float64)
    for j, (cx, cy, w, h, c, s) in enumerate(boxes):
        raw[:4, j] = (cx, cy, w, h)
        raw[4 + c, j] = s
    return raw


def _prof(**kw):
    return RawYoloProfile(layout="cxcywh", coordinate_units="pixels",
                          class_count=3, **kw)


class TestDecodeSemantics(unittest.TestCase):
    def test_score_equal_to_threshold_is_rejected(self):
        raw = _raw([(100, 100, 40, 40, 1, 0.25), (200, 200, 40, 40, 2, 0.26)])
        out = decode_yolo_raw(raw, _prof(score_threshold=0.25), WH)
        self.assertEqual(int((out[:, 1] > 0).sum()), 1)
        self.assertEqual(out[0, 0], 2.0)

    def test_nms_is_class_aware(self):
        same = _raw([(100, 100, 40, 40, 1, 0.9), (102, 100, 40, 40, 1, 0.8)])
        diff = _raw([(100, 100, 40, 40, 1, 0.9), (102, 100, 40, 40, 2, 0.8)])
        self.assertEqual(int((decode_yolo_raw(same, _prof(), WH)[:, 1] > 0)
                             .sum()), 1)
        out = decode_yolo_raw(diff, _prof(), WH)
        self.assertEqual(int((out[:, 1] > 0).sum()), 2)
        self.assertEqual(list(out[:2, 0]), [1.0, 2.0])  # numeric ids kept

    def test_descending_score_and_cap(self):
        boxes = [(10 + 12 * i, 160, 8, 8, i % 3, 0.3 + 0.01 * i)
                 for i in range(25)]
        out = decode_yolo_raw(_raw(boxes), _prof(), WH)
        self.assertEqual(out.shape, (20, 6))
        self.assertTrue(np.all(np.diff(out[:, 1]) <= 0))

    def test_coordinates_are_normalized_unclamped_yxyx(self):
        # box hanging off the image: xmin/ymin negative, xmax/ymax > 1
        out = decode_yolo_raw(_raw([(0, 0, 40, 40, 0, 0.9)]), _prof(), WH)
        cls, score, y1, x1, y2, x2 = out[0]
        self.assertAlmostEqual(y1, -20 / 320, places=6)
        self.assertAlmostEqual(x2, 20 / 320, places=6)
        raw = _raw([(320, 320, 100, 100, 0, 0.9)])
        out = decode_yolo_raw(raw, _prof(), WH)
        self.assertGreater(out[0, 4], 1.0)  # no clamp on the xdna1 side

    def test_nonfinite_raises_not_zeroed(self):
        for bad in (np.nan, np.inf, -np.inf):
            raw = _raw([(100, 100, 40, 40, 1, 0.9)])
            raw[0, 0] = bad
            with self.assertRaises(ValueError):
                decode_yolo_raw(raw, _prof(), WH)

    def test_wrong_class_count_is_refused_not_guessed(self):
        with self.assertRaises(ValueError):
            decode_yolo_raw(_raw([(1, 1, 1, 1, 0, 0.9)], n_classes=5),
                            _prof(), WH)


if __name__ == "__main__":
    unittest.main()
