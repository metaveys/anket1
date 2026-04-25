"""Boş–dolu fark (template subtraction) işaret tespiti."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from app.core.omr_reader import MarkDetectionConfig
from app.core.template_subtraction import detect_mark_by_template_subtraction


class TestTemplateSubtraction(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = MarkDetectionConfig()

    def test_identical_blank_no_mark(self) -> None:
        g = np.full((64, 64), 240, dtype=np.uint8)
        r = detect_mark_by_template_subtraction(g, g, self.cfg)
        self.assertFalse(r["marked"], msg=str(r))
        self.assertEqual(r.get("decision_reason"), "no_difference_from_blank_template")

    def test_user_stroke_marked(self) -> None:
        ref = np.full((80, 80), 250, dtype=np.uint8)
        fil = ref.copy()
        cv2.line(fil, (15, 40), (65, 40), 30, 2)
        r = detect_mark_by_template_subtraction(ref, fil, self.cfg)
        self.assertTrue(r["marked"], msg=str(r))
        self.assertEqual(r.get("method"), "template_subtraction")
        self.assertEqual(r.get("decision_reason"), "new_user_mark_detected")


if __name__ == "__main__":
    unittest.main()
