from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.omnifall_bbox_manifest import (
    _normalize_relative_path,
    audit_official_metadata,
    convert_detector_manifest,
)
from training.image_artifacts import write_jpeg_verified


def write_csv(
    path: Path,
    fieldnames: list[str],
    rows: list[dict[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_frame_dataset(root: Path, images: list[str]) -> None:
    for image in images:
        image_path = root / "frames" / image
        image_path.parent.mkdir(parents=True, exist_ok=True)
        frame = np.zeros((80, 120, 3), dtype=np.uint8)
        write_jpeg_verified(image_path, frame, 90)
    write_csv(
        root / "train_manifest.csv",
        ["image", "class_index"],
        [{"image": image, "class_index": 0} for image in images],
    )


class OmniFallMetadataAuditTest(unittest.TestCase):
    def test_rejects_absolute_and_parent_paths(self) -> None:
        for value in (
            "C:/frames/sample.jpg.bin",
            "/frames/sample.jpg.bin",
            "../sample.jpg.bin",
        ):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "安全的相对路径"):
                    _normalize_relative_path(value, "image")

    def test_reports_missing_spatial_annotations(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omnifall-bbox-audit-") as temporary:
            root = Path(temporary)
            write_csv(
                root / "labels" / "of-syn.csv",
                [
                    "path",
                    "label",
                    "start",
                    "end",
                    "subject",
                    "cam",
                    "dataset",
                    "age_group",
                ],
                [
                    {
                        "path": "fall/a",
                        "label": 1,
                        "start": 0,
                        "end": 1,
                        "subject": -1,
                        "cam": -1,
                        "dataset": "of-syn",
                        "age_group": "adult",
                    },
                    {
                        "path": "adl/b",
                        "label": 8,
                        "start": 0,
                        "end": 1,
                        "subject": -1,
                        "cam": -1,
                        "dataset": "of-syn",
                        "age_group": "adult",
                    },
                ],
            )
            for split, paths in (
                ("train", ["fall/a"]),
                ("val", ["adl/b"]),
                ("test", []),
            ):
                write_csv(
                    root / "splits" / "syn" / "random" / f"{split}.csv",
                    ["path"],
                    [{"path": path} for path in paths],
                )

            report = audit_official_metadata(root)

            self.assertFalse(report["can_generate_ground_truth_bbox_from_metadata"])
            self.assertFalse(report["labels"]["bbox_coordinate_fields_present"])
            self.assertEqual(report["labels"]["segment_count"], 2)
            self.assertEqual(report["labels"]["video_count"], 2)
            self.assertEqual(
                report["split_integrity"]["overlap_video_counts"]["train_val"],
                0,
            )
            self.assertIn(
                "official_segment_labels_have_no_spatial_coordinates",
                report["reason_codes"],
            )


class OmniFallDetectorConversionTest(unittest.TestCase):
    DETECTION_FIELDS = [
        "image",
        "category",
        "x1",
        "y1",
        "x2",
        "y2",
        "image_width",
        "image_height",
        "confidence",
        "track_id",
        "coordinate_space",
        "detector",
        "detector_version",
        "model_sha256",
    ]

    def detection_row(self, image: str, **overrides: object) -> dict[str, object]:
        row: dict[str, object] = {
            "image": image,
            "category": "person",
            "x1": 12,
            "y1": 8,
            "x2": 72,
            "y2": 72,
            "image_width": 120,
            "image_height": 80,
            "confidence": 0.9,
            "track_id": "person-1",
            "coordinate_space": "pixel_xyxy",
            "detector": "human-detector",
            "detector_version": "1.0.0",
            "model_sha256": "a" * 64,
        }
        row.update(overrides)
        return row

    def test_converts_pixel_boxes_with_traceable_provenance(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omnifall-bbox-convert-") as temporary:
            root = Path(temporary)
            data_root = root / "data"
            image = "train/standing/sample.jpg.bin"
            write_frame_dataset(data_root, [image])
            detections = root / "detections.csv"
            write_csv(
                detections,
                self.DETECTION_FIELDS,
                [
                    self.detection_row(
                        image,
                        x1=-12,
                        x2=132,
                        confidence=0.8,
                        track_id="large",
                    ),
                    self.detection_row(
                        image,
                        x1=24,
                        x2=48,
                        confidence=0.95,
                        track_id="small",
                    ),
                    self.detection_row(
                        image,
                        category="chair",
                        confidence=0.99,
                    ),
                ],
            )
            output = root / "person_boxes.csv"

            report = convert_detector_manifest(
                data_root=data_root,
                detector_manifest=detections,
                output_path=output,
                splits=("train",),
                min_confidence=0.5,
            )

            with output.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["track_id"], "large")
            self.assertEqual(rows[0]["x"], "0")
            self.assertEqual(rows[0]["w"], "1")
            self.assertEqual(rows[0]["y"], "0.1")
            self.assertEqual(rows[0]["h"], "0.8")
            self.assertEqual(rows[0]["bbox_model_sha256"], "a" * 64)
            self.assertEqual(report["boundary"], "detector_derived_not_ground_truth")
            self.assertEqual(report["covered_image_count"], 1)
            self.assertEqual(report["box_count"], 2)
            report_path = output.with_suffix(".report.json")
            self.assertTrue(report_path.is_file())
            saved_report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(
                saved_report["output_manifest_sha256"],
                report["output_manifest_sha256"],
            )

    def test_rejects_missing_person_box_before_writing(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omnifall-bbox-missing-") as temporary:
            root = Path(temporary)
            data_root = root / "data"
            images = [
                "train/standing/one.jpg.bin",
                "train/standing/two.jpg.bin",
            ]
            write_frame_dataset(data_root, images)
            detections = root / "detections.csv"
            write_csv(
                detections,
                self.DETECTION_FIELDS,
                [self.detection_row(images[0])],
            )
            output = root / "person_boxes.csv"

            with self.assertRaisesRegex(RuntimeError, "缺失率 50.00%"):
                convert_detector_manifest(
                    data_root=data_root,
                    detector_manifest=detections,
                    output_path=output,
                    splits=("train",),
                )
            self.assertFalse(output.exists())

    def test_rejects_reported_image_size_mismatch(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omnifall-bbox-size-") as temporary:
            root = Path(temporary)
            data_root = root / "data"
            image = "train/standing/sample.jpg.bin"
            write_frame_dataset(data_root, [image])
            detections = root / "detections.csv"
            write_csv(
                detections,
                self.DETECTION_FIELDS,
                [self.detection_row(image, image_width=121)],
            )

            with self.assertRaisesRegex(ValueError, "与源图 120x80 不一致"):
                convert_detector_manifest(
                    data_root=data_root,
                    detector_manifest=detections,
                    output_path=root / "person_boxes.csv",
                    splits=("train",),
                )


if __name__ == "__main__":
    unittest.main()
