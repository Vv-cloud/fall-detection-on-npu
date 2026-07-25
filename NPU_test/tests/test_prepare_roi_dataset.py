from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.prepare_roi_dataset import convert_dataset


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class PrepareRoiDatasetTest(unittest.TestCase):
    def test_converts_dataset_with_largest_box(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-roi-data-") as temporary:
            root = Path(temporary)
            data_root = root / "source"
            output_root = root / "output"
            image_name = "train/standing/sample.jpg"
            image_path = data_root / "frames" / image_name
            image_path.parent.mkdir(parents=True)

            y_grid, x_grid = np.mgrid[0:80, 0:120]
            frame = np.stack(
                (
                    x_grid % 256,
                    y_grid % 256,
                    (x_grid + y_grid) % 256,
                ),
                axis=2,
            ).astype(np.uint8)
            self.assertTrue(cv2.imwrite(str(image_path), frame))
            write_csv(
                data_root / "train_manifest.csv",
                ["image", "class_index", "class_name"],
                [
                    {
                        "image": image_name,
                        "class_index": 0,
                        "class_name": "standing",
                    }
                ],
            )
            bbox_manifest = root / "boxes.csv"
            write_csv(
                bbox_manifest,
                ["image", "x", "y", "w", "h", "confidence", "track_id"],
                [
                    {
                        "image": image_name,
                        "x": 0.1,
                        "y": 0.1,
                        "w": 0.2,
                        "h": 0.3,
                        "confidence": 0.99,
                        "track_id": "small",
                    },
                    {
                        "image": image_name,
                        "x": 0.2,
                        "y": 0.1,
                        "w": 0.5,
                        "h": 0.7,
                        "confidence": 0.70,
                        "track_id": "large",
                    },
                ],
            )

            report = convert_dataset(
                data_root=data_root,
                bbox_manifest=bbox_manifest,
                output_root=output_root,
                splits=("train",),
                roi_size=32,
            )

            roi = cv2.imread(str(output_root / "frames" / image_name))
            self.assertIsNotNone(roi)
            self.assertEqual(roi.shape, (32, 32, 3))
            self.assertEqual(report["roi_policy"], "fallguard-roi-v1")
            self.assertEqual(report["splits"]["train"]["written"], 1)

            with (output_root / "train_manifest.csv").open(
                "r",
                encoding="utf-8",
                newline="",
            ) as handle:
                output_row = next(csv.DictReader(handle))
            self.assertEqual(output_row["roi_track_id"], "large")
            self.assertEqual(output_row["roi_bbox_w"], "0.5")
            self.assertEqual(output_row["roi_size"], "32")
            self.assertEqual(output_row["roi_policy"], "fallguard-roi-v1")
            self.assertTrue((output_root / "roi_report.json").is_file())

    def test_rejects_missing_bbox_before_conversion(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-roi-missing-") as temporary:
            root = Path(temporary)
            data_root = root / "source"
            image_name = "train/standing/sample.jpg"
            image_path = data_root / "frames" / image_name
            image_path.parent.mkdir(parents=True)
            self.assertTrue(
                cv2.imwrite(
                    str(image_path),
                    np.zeros((16, 16, 3), dtype=np.uint8),
                )
            )
            write_csv(
                data_root / "train_manifest.csv",
                ["image", "class_index"],
                [{"image": image_name, "class_index": 0}],
            )
            bbox_manifest = root / "boxes.csv"
            write_csv(
                bbox_manifest,
                ["image", "x", "y", "w", "h"],
                [],
            )

            with self.assertRaisesRegex(RuntimeError, "人体框缺失率"):
                convert_dataset(
                    data_root=data_root,
                    bbox_manifest=bbox_manifest,
                    output_root=root / "output",
                    splits=("train",),
                )
            self.assertFalse((root / "output").exists())

    def test_rejects_box_outside_image(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-roi-invalid-") as temporary:
            bbox_manifest = Path(temporary) / "boxes.csv"
            write_csv(
                bbox_manifest,
                ["image", "x", "y", "w", "h"],
                [
                    {
                        "image": "train/standing/sample.jpg",
                        "x": 1.2,
                        "y": 0.1,
                        "w": 0.2,
                        "h": 0.3,
                    }
                ],
            )

            with self.assertRaisesRegex(ValueError, "未与图片范围相交"):
                convert_dataset(
                    data_root=Path(temporary) / "source",
                    bbox_manifest=bbox_manifest,
                    output_root=Path(temporary) / "output",
                    splits=("train",),
                )


if __name__ == "__main__":
    unittest.main()
