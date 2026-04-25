"""İşaret algılama: boş kutu, dolu, tik, çarpı, çizgi, nokta, hafif karalama senaryoları."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from app.core.omr_reader import MarkDetectionConfig, detect_any_mark


def _roi_white(w: int = 80, h: int = 48) -> np.ndarray:
    return np.full((h, w), 255, dtype=np.uint8)


class TestDetectAnyMark(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = MarkDetectionConfig()

    def test_empty_white_box(self) -> None:
        r = detect_any_mark(_roi_white(), self.cfg)
        self.assertFalse(r["marked"], msg=f"Boş kutu işaretli olmamalı: {r}")

    def test_fully_filled_box(self) -> None:
        g = np.zeros((80, 80), dtype=np.uint8)
        r = detect_any_mark(g, self.cfg)
        self.assertTrue(r["marked"], msg=f"Tam dolu kutu işaretli olmalı: {r}")
        self.assertGreater(r["confidence"], 0.2)

    def test_check_mark(self) -> None:
        g = _roi_white(100, 100)
        pts = np.array([[30, 52], [44, 68], [72, 36]], np.int32)
        cv2.polylines(g, [pts], isClosed=False, color=40, thickness=2)
        r = detect_any_mark(g, self.cfg)
        self.assertTrue(r["marked"], msg=f"Tik algılanmalı: {r}")

    def test_cross_mark(self) -> None:
        g = _roi_white(90, 90)
        cv2.line(g, (25, 25), (65, 65), 35, 2)
        cv2.line(g, (65, 25), (25, 65), 35, 2)
        r = detect_any_mark(g, self.cfg)
        self.assertTrue(r["marked"], msg=f"Çarpı algılanmalı: {r}")

    def test_single_thin_line(self) -> None:
        g = _roi_white(96, 64)
        cv2.line(g, (20, 32), (76, 32), 45, 1)
        r = detect_any_mark(g, self.cfg)
        self.assertTrue(r["marked"], msg=f"Tek çizgi algılanmalı: {r}")

    def test_dot(self) -> None:
        g = _roi_white(70, 70)
        cv2.circle(g, (35, 35), 3, 40, -1)
        r = detect_any_mark(g, self.cfg)
        self.assertTrue(r["marked"], msg=f"Nokta algılanmalı: {r}")

    def test_light_scribble(self) -> None:
        g = _roi_white(88, 88)
        rng = np.random.default_rng(42)
        for _ in range(120):
            x, y = int(rng.integers(22, 66)), int(rng.integers(22, 66))
            cv2.circle(g, (x, y), 1, int(rng.integers(35, 55)), -1)
        r = detect_any_mark(g, self.cfg)
        self.assertTrue(r["marked"], msg=f"Hafif karalama algılanmalı: {r}")

    def test_circle_outline_only_not_marked(self) -> None:
        g = _roi_white(100, 100)
        cv2.ellipse(g, (50, 50), (28, 22), 0, 0, 360, 42, 2)
        r = detect_any_mark(g, self.cfg)
        self.assertFalse(r["marked"], msg=f"Sadece daire çizgisi işaret sayılmamalı: {r}")
        self.assertIn(r.get("reason"), ("no_core_signal", "border_only", "empty"))

    def test_mark_inside_circle_roi(self) -> None:
        g = _roi_white(100, 100)
        cv2.ellipse(g, (50, 50), (28, 22), 0, 0, 360, 42, 2)
        cv2.circle(g, (50, 50), 6, 35, -1)
        r = detect_any_mark(g, self.cfg, option_shape="circle")
        self.assertTrue(r["marked"], msg=f"Dairenin içindeki dolgu işaretli olmalı: {r}")

    def test_printed_box_border_only(self) -> None:
        g = _roi_white(100, 100)
        cv2.rectangle(g, (0, 0), (99, 99), 40, 2)
        r = detect_any_mark(g, self.cfg)
        self.assertFalse(r["marked"])
        self.assertEqual(r.get("reason"), "border_only")

    def test_fine_pen_stroke(self) -> None:
        g = _roi_white(120, 72)
        for i in range(15, 105, 6):
            g[36, i] = 48
        r = detect_any_mark(g, self.cfg)
        self.assertTrue(r["marked"], msg=f"İnce kalem izi algılanmalı: {r}")


if __name__ == "__main__":
    unittest.main()
