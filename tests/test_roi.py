from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fallguard.roi import (
    BBox,
    ROI_PADDING_BGR,
    ROI_POLICY_VERSION,
    crop_person_roi,
)


class RoiTest(unittest.TestCase):
    def test_expansion_and_pixel_bounds(self) -> None:
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        bbox = BBox(0.20, 0.10, 0.40, 0.50)

        self.assertEqual(bbox.pixels(frame, margin=0.10), (32, 5, 128, 65))

    def test_crop_matches_runtime_policy(self) -> None:
        y_grid, x_grid = np.mgrid[0:100, 0:200]
        frame = np.stack(
            (
                x_grid % 256,
                y_grid % 256,
                (x_grid + y_grid) % 256,
            ),
            axis=2,
        ).astype(np.uint8)
        bbox = BBox(0.20, 0.10, 0.40, 0.50)

        actual = crop_person_roi(frame, bbox, size=64, margin=0.10)
        resized = cv2.resize(
            frame[5:65, 32:128],
            (64, 40),
            interpolation=cv2.INTER_AREA,
        )
        expected = np.full((64, 64, 3), ROI_PADDING_BGR, dtype=np.uint8)
        expected[12:52] = resized

        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual.shape, (64, 64, 3))
        self.assertEqual(ROI_POLICY_VERSION, "fallguard-roi-v2")

    def test_letterbox_preserves_wide_body_aspect_ratio(self) -> None:
        frame = np.full((40, 100, 3), 255, dtype=np.uint8)
        actual = crop_person_roi(
            frame,
            BBox(0.0, 0.0, 1.0, 1.0),
            size=100,
            margin=0.0,
        )

        content = np.any(actual != np.asarray(ROI_PADDING_BGR), axis=2)
        ys, xs = np.where(content)
        self.assertEqual((xs.min(), xs.max()), (0, 99))
        self.assertEqual((ys.min(), ys.max()), (30, 69))

    def test_edge_box_is_clipped(self) -> None:
        frame = np.full((50, 80, 3), 127, dtype=np.uint8)
        bbox = BBox(-0.10, 0.80, 0.40, 0.40)

        x1, y1, x2, y2 = bbox.pixels(frame, margin=0.10)
        self.assertEqual((x1, y1), (0, 38))
        self.assertLessEqual(x2, frame.shape[1])
        self.assertLessEqual(y2, frame.shape[0])
        self.assertEqual(crop_person_roi(frame, bbox, 32).shape, (32, 32, 3))

    def test_rejects_invalid_arguments(self) -> None:
        frame = np.zeros((20, 20, 3), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "输出尺寸"):
            crop_person_roi(frame, BBox(0.0, 0.0, 1.0, 1.0), 0)
        with self.assertRaisesRegex(ValueError, "扩边比例"):
            BBox(0.0, 0.0, 1.0, 1.0).pixels(frame, margin=-0.1)


if __name__ == "__main__":
    unittest.main()
