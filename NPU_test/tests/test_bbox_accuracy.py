from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.bbox_accuracy import (
    DETECTION_FIELDS,
    GT_FIELDS,
    REVIEW_FIELDS,
    Box,
    evaluate_bbox_accuracy,
    maximum_iou_matching,
    sha256_file,
)
from tests.test_build_bbox_review_set import build_formal_fixture
from training.build_bbox_review_set import build_bbox_review_set


def write_csv(
    path: Path,
    fieldnames: tuple[str, ...] | list[str],
    rows: list[dict[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def build_evaluation_fixture(root: Path) -> dict[str, object]:
    model_hash = "a" * 64
    detector_report_hash = "b" * 64
    preparation_hash = "c" * 64
    source_manifest_hash = "d" * 64
    image_hashes = ["1" * 64, "2" * 64, "3" * 64]
    images = [
        "test/standing/a.jpg.bin",
        "test/falling/b.jpg.bin",
        "test/sitting/c.jpg.bin",
    ]
    detector_rows = [
        {
            "image": images[0],
            "source_image_sha256": image_hashes[0],
            "category": "person",
            "x1": 0,
            "y1": 0,
            "x2": 50,
            "y2": 50,
            "image_width": 100,
            "image_height": 100,
            "confidence": 0.9,
            "track_id": 0,
            "coordinate_space": "pixel_xyxy",
            "detector": "fake-detector",
            "detector_version": "1",
            "model_sha256": model_hash,
        },
        {
            "image": images[1],
            "source_image_sha256": image_hashes[1],
            "category": "person",
            "x1": 0,
            "y1": 0,
            "x2": 100,
            "y2": 100,
            "image_width": 100,
            "image_height": 100,
            "confidence": 0.8,
            "track_id": 0,
            "coordinate_space": "pixel_xyxy",
            "detector": "fake-detector",
            "detector_version": "1",
            "model_sha256": model_hash,
        },
        {
            "image": images[1],
            "source_image_sha256": image_hashes[1],
            "category": "person",
            "x1": 0,
            "y1": 0,
            "x2": 50,
            "y2": 50,
            "image_width": 100,
            "image_height": 100,
            "confidence": 0.95,
            "track_id": 1,
            "coordinate_space": "pixel_xyxy",
            "detector": "fake-detector",
            "detector_version": "1",
            "model_sha256": model_hash,
        },
        {
            "image": images[2],
            "source_image_sha256": image_hashes[2],
            "category": "person",
            "x1": -1,
            "y1": 0,
            "x2": 20,
            "y2": 20,
            "image_width": 100,
            "image_height": 100,
            "confidence": 0.7,
            "track_id": 0,
            "coordinate_space": "pixel_xyxy",
            "detector": "fake-detector",
            "detector_version": "1",
            "model_sha256": model_hash,
        },
    ]
    detector_csv = root / "person_detections.csv"
    write_csv(detector_csv, DETECTION_FIELDS, detector_rows)
    detector_csv_hash = sha256_file(detector_csv)
    review_rows = []
    for index, (image, image_hash) in enumerate(zip(images, image_hashes)):
        review_rows.append(
            {
                "review_id": f"bbox-{index}",
                "image": image,
                "package_image": "",
                "source_image_sha256": image_hash,
                "split": "test",
                "class_index": index,
                "class_name": ("standing", "falling", "sitting")[index],
                "video_path": f"source/test/video_{index}",
                "sampling_mode": "diagnostic_stratified",
                "difficulty_type": ("nominal", "nominal", "invalid_box")[index],
                "difficulty_score": "0",
                "detector_person_count": 1 if index < 2 else 0,
                "detector_invalid_count": 1 if index == 2 else 0,
                "detector_selected_confidence": "",
                "detector_selected_area_ratio": "",
                "detector_selected_aspect_ratio": "",
                "detector_selected_touches_border": "",
                "image_width": 100,
                "image_height": 100,
                "source_manifest_sha256": source_manifest_hash,
                "preparation_report_sha256": preparation_hash,
                "detector_csv_sha256": detector_csv_hash,
                "detector_report_sha256": detector_report_hash,
                "detector": "fake-detector",
                "detector_version": "1",
                "model_sha256": model_hash,
            }
        )
    review_manifest = root / "review_manifest.csv"
    write_csv(review_manifest, REVIEW_FIELDS, review_rows)
    return {
        "model_hash": model_hash,
        "detector_csv_hash": detector_csv_hash,
        "image_hashes": image_hashes,
        "images": images,
        "detector_csv": detector_csv,
        "review_manifest": review_manifest,
        "review_rows": review_rows,
    }


def build_complete_gt(root: Path, fixture: dict[str, object]) -> Path:
    review_manifest = fixture["review_manifest"]
    assert isinstance(review_manifest, Path)
    review_hash = sha256_file(review_manifest)
    blinded_hash = "e" * 64
    images = list(fixture["images"])
    image_hashes = list(fixture["image_hashes"])
    rows: list[dict[str, object]] = []
    for index in range(3):
        is_person = index < 2
        rows.append(
            {
                "review_id": f"bbox-{index}",
                "image": images[index],
                "source_image_sha256": image_hashes[index],
                "review_manifest_sha256": review_hash,
                "blinded_annotation_manifest_sha256": blinded_hash,
                "annotation_state": "complete",
                "category": "target_person" if is_person else "no_person",
                "x1": 0 if is_person else "",
                "y1": 0 if is_person else "",
                "x2": 50 if is_person else "",
                "y2": 50 if is_person else "",
                "image_width": 100,
                "image_height": 100,
                "coordinate_space": "pixel_xyxy",
                "annotator": "测试标注员",
                "notes": "",
            }
        )
    gt = root / "ground_truth.csv"
    write_csv(gt, GT_FIELDS + ("notes",), rows)
    return gt


class BboxAccuracyTest(unittest.TestCase):
    def test_without_gt_never_fabricates_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture = build_evaluation_fixture(root)
            report = evaluate_bbox_accuracy(
                review_manifest=fixture["review_manifest"],
                detector_csv=fixture["detector_csv"],
                output_report=root / "pending.json",
            )
            self.assertEqual(report["status"], "awaiting_human_annotation")
            self.assertIsNone(report["metrics"])
            self.assertFalse(report["formal_eligible"])
            persisted = json.loads(
                (root / "pending.json").read_text(encoding="utf-8")
            )
            self.assertIsNone(persisted["metrics"])

    def test_computes_recall_misses_illegal_boxes_and_intervals(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture = build_evaluation_fixture(root)
            gt = build_complete_gt(root, fixture)
            report = evaluate_bbox_accuracy(
                review_manifest=fixture["review_manifest"],
                detector_csv=fixture["detector_csv"],
                ground_truth=gt,
                output_report=root / "accuracy.json",
                bootstrap_iterations=200,
                bootstrap_seed=7,
            )
            overall = report["metrics"]["overall"]
            self.assertEqual(overall["gt_person_boxes"], 2)
            self.assertEqual(overall["matched_person_boxes"], 2)
            self.assertEqual(overall["missed_person_boxes"], 0)
            self.assertEqual(overall["person_recall"], 1.0)
            self.assertEqual(overall["false_positive_person_boxes"], 1)
            self.assertAlmostEqual(overall["person_precision"], 2 / 3)
            self.assertAlmostEqual(overall["person_f1"], 0.8)
            self.assertAlmostEqual(
                overall["false_positive_boxes_per_image"],
                1 / 3,
            )
            self.assertEqual(overall["illegal_detector_boxes"], 1)
            self.assertEqual(overall["valid_detector_boxes"], 3)
            self.assertEqual(overall["unmatched_valid_detector_boxes"], 1)
            self.assertEqual(overall["selected_target_recall"], 0.5)
            self.assertEqual(overall["wrong_selection_rate"], 0.5)
            self.assertEqual(
                overall["avoidable_wrong_selection_images"],
                1,
            )
            self.assertIsNotNone(overall["person_recall_ci95_wilson"])
            self.assertIsNotNone(
                overall["person_recall_ci95_image_cluster_bootstrap"]
            )
            self.assertEqual(
                report["metrics"]["illegal_reason_counts"],
                {"out_of_bounds_or_empty": 1},
            )
            self.assertFalse(report["formal_eligible"])

    def test_rejects_incomplete_gt(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture = build_evaluation_fixture(root)
            gt = build_complete_gt(root, fixture)
            with gt.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
                fieldnames = list(rows[0])
            write_csv(gt, fieldnames, rows[:-1])
            with self.assertRaisesRegex(ValueError, "未覆盖"):
                evaluate_bbox_accuracy(
                    review_manifest=fixture["review_manifest"],
                    detector_csv=fixture["detector_csv"],
                    ground_truth=gt,
                    output_report=root / "accuracy.json",
                )

    def test_matching_uses_maximum_cardinality(self) -> None:
        gt = (Box(0, 0, 10, 10), Box(4, 0, 14, 10))
        detections = (Box(2, 0, 12, 10), Box(0, 0, 8, 10))
        matches = maximum_iou_matching(gt, detections, iou_threshold=0.5)
        self.assertEqual(len(matches), 2)
        self.assertEqual({item[0] for item in matches}, {0, 1})
        self.assertEqual({item[1] for item in matches}, {0, 1})

    def test_formal_uniform_evidence_survives_detector_gate_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture = build_formal_fixture(root)
            package = root / "review"
            review_report_payload = build_bbox_review_set(
                data_root=fixture["data_root"],
                detector_csv=fixture["detector_csv"],
                detector_report=fixture["detector_report"],
                preparation_report=fixture["preparation"],
                output_dir=package,
                copy_images=False,
            )
            self.assertTrue(review_report_payload["formal_eligible"])
            self.assertFalse(
                review_report_payload["detector_coverage_gate_passed"]
            )
            template = package / "ground_truth_template.csv"
            with template.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
                fieldnames = list(rows[0])
            for row in rows:
                row.update(
                    {
                        "annotation_state": "complete",
                        "category": "target_person",
                        "x1": "25",
                        "y1": "10",
                        "x2": "70",
                        "y2": "90",
                        "annotator": "盲标员甲",
                    }
                )
            gt = package / "ground_truth.csv"
            write_csv(gt, fieldnames, rows)
            report = evaluate_bbox_accuracy(
                review_manifest=package / "review_manifest.csv",
                review_report=package / "review_report.json",
                detector_csv=fixture["detector_csv"],
                ground_truth=gt,
                output_report=root / "formal_accuracy.json",
            )
            self.assertTrue(report["artifact_integrity_verified"])
            self.assertFalse(report["detector_coverage_gate_passed"])
            self.assertTrue(report["formal_eligible"])
            self.assertIsNotNone(
                report["metrics"]["overall"][
                    "primary_ci95_source_video_cluster_bootstrap"
                ]
            )
            with self.assertRaisesRegex(ValueError, "正式 bbox 准确率固定要求"):
                evaluate_bbox_accuracy(
                    review_manifest=package / "review_manifest.csv",
                    review_report=package / "review_report.json",
                    detector_csv=fixture["detector_csv"],
                    ground_truth=gt,
                    output_report=root / "bad_seed.json",
                    bootstrap_seed=9,
                )

            detector_payload = json.loads(
                fixture["detector_report"].read_text(encoding="utf-8")
            )
            detector_payload["coverage"]["zero_person_images"] += 1
            fixture["detector_report"].write_text(
                json.dumps(detector_payload),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                ValueError,
                "detector report SHA-256",
            ):
                evaluate_bbox_accuracy(
                    review_manifest=package / "review_manifest.csv",
                    review_report=package / "review_report.json",
                    detector_csv=fixture["detector_csv"],
                    output_report=root / "tampered.json",
                )

    def test_gt_requires_target_single_annotator_and_unique_no_person(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture = build_evaluation_fixture(root)
            base_gt = build_complete_gt(root, fixture)
            with base_gt.open("r", encoding="utf-8", newline="") as handle:
                original = list(csv.DictReader(handle))
                fieldnames = list(original[0])

            invalid_sets: list[tuple[str, list[dict[str, str]], str]] = []
            missing_target = [dict(row) for row in original]
            missing_target[0]["category"] = "person"
            invalid_sets.append(
                ("missing_target", missing_target, "target_person")
            )
            duplicate_no_person = [dict(row) for row in original]
            duplicate_no_person.append(dict(duplicate_no_person[-1]))
            invalid_sets.append(
                ("duplicate_no_person", duplicate_no_person, "no_person")
            )
            mixed_annotator = [dict(row) for row in original]
            extra_person = dict(mixed_annotator[0])
            extra_person["category"] = "person"
            extra_person["x1"] = "60"
            extra_person["x2"] = "90"
            extra_person["annotator"] = "另一标注员"
            mixed_annotator.append(extra_person)
            invalid_sets.append(
                ("mixed_annotator", mixed_annotator, "同一 annotator")
            )

            for name, rows, pattern in invalid_sets:
                with self.subTest(name=name):
                    gt = root / f"{name}.csv"
                    write_csv(gt, fieldnames, rows)
                    with self.assertRaisesRegex(ValueError, pattern):
                        evaluate_bbox_accuracy(
                            review_manifest=fixture["review_manifest"],
                            detector_csv=fixture["detector_csv"],
                            ground_truth=gt,
                            output_report=root / f"{name}.json",
                        )

            with self.assertRaisesRegex(
                ValueError,
                "minimum_review_images 硬下限",
            ):
                evaluate_bbox_accuracy(
                    review_manifest=fixture["review_manifest"],
                    detector_csv=fixture["detector_csv"],
                    output_report=root / "low_minimum.json",
                    minimum_review_images=199,
                )


if __name__ == "__main__":
    unittest.main()
