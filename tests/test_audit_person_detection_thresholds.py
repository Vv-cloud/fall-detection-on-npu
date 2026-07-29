from __future__ import annotations

import csv
import hashlib
import json
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.audit_person_detection_thresholds import audit_thresholds
from training.image_artifacts import write_jpeg_verified


@dataclass(frozen=True)
class FakeDetection:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float


class FakeDetector:
    def __init__(self, model_path: Path, scores: list[float]) -> None:
        self.model_sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
        self.scores = scores
        self.calls = 0

    def detect(self, frame_bgr: np.ndarray) -> tuple[FakeDetection, ...]:
        score = self.scores[self.calls]
        self.calls += 1
        return (FakeDetection(2, 2, 20, 20, score),)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(
    path: Path,
    fieldnames: list[str],
    rows: list[dict[str, object]],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_fixture(
    root: Path,
    *,
    include_test_zero: bool = False,
) -> dict[str, Path]:
    data_root = root / "data"
    data_root.mkdir()
    rows_by_split: dict[str, list[dict[str, object]]] = {
        "train": [],
        "val": [],
        "test": [],
    }
    zero_images = ["train/falling/a.jpg.bin", "val/lying/b.jpg.bin"]
    if include_test_zero:
        zero_images.append("test/falling/c.jpg.bin")
    for index, image in enumerate(zero_images):
        split, class_name, _ = image.split("/", 2)
        image_path = data_root / "frames" / image
        image_hash = write_jpeg_verified(
            image_path,
            np.full((24, 32, 3), 20 + index, dtype=np.uint8),
            90,
        )
        rows_by_split[split].append(
            {
                "image": image,
                "image_sha256": image_hash,
                "class_name": class_name,
            }
        )
    source_manifests: dict[str, dict[str, object]] = {}
    for split, rows in rows_by_split.items():
        manifest_path = data_root / f"{split}_manifest.csv"
        write_csv(
            manifest_path,
            ["image", "image_sha256", "class_name"],
            rows,
        )
        source_manifests[split] = {
            "path": manifest_path.name,
            "sha256": sha256_file(manifest_path),
            "samples": len(rows),
        }

    checkpoint = data_root / "person_detections.progress.jsonl"
    with checkpoint.open("w", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "schema_version": "phasefall-person-detection-checkpoint-v1",
                    "kind": "header",
                }
            )
            + "\n"
        )
        for image in zero_images:
            handle.write(
                json.dumps(
                    {
                        "kind": "image",
                        "image": image,
                        "detections": [],
                        "error": None,
                    }
                )
                + "\n"
            )
    model_path = root / "person.onnx"
    model_path.write_bytes(b"fake-person-model")
    report_path = data_root / "person_detections.report.json"
    report_path.write_text(
        json.dumps(
            {
                "schema_version": "phasefall-person-detection-v1",
                "model": {"sha256": sha256_file(model_path)},
                "configuration": {"confidence_threshold": 0.25},
                "coverage": {"zero_person_images": len(zero_images)},
                "checkpoint": {
                    "path": checkpoint.name,
                    "sha256": sha256_file(checkpoint),
                },
                "source_manifests": source_manifests,
            }
        ),
        encoding="utf-8",
    )
    return {
        "data_root": data_root,
        "model": model_path,
        "report": report_path,
        "checkpoint": checkpoint,
    }


class ThresholdAuditTest(unittest.TestCase):
    def test_recommends_highest_threshold_that_recovers_all_train_val(self) -> None:
        with tempfile.TemporaryDirectory(prefix="threshold-audit-") as temporary:
            fixture = build_fixture(Path(temporary))
            detector = FakeDetector(
                fixture["model"],
                scores=[0.18, 0.12],
            )

            report = audit_thresholds(
                data_root=fixture["data_root"],
                baseline_report_path=fixture["report"],
                model_path=fixture["model"],
                thresholds=(0.20, 0.15, 0.10),
                detector=detector,
            )

            self.assertTrue(report["selection_eligible"])
            self.assertEqual(
                report["recommended_threshold_for_full_rerun"],
                0.10,
            )
            self.assertFalse(
                report["split_policy"]["test_used_for_threshold_selection"]
            )
            self.assertEqual(
                [
                    item["recovered_images"]
                    for item in report["threshold_results"]
                ],
                [0, 1, 2],
            )
            self.assertEqual(detector.calls, 2)

    def test_test_zero_blocks_recommendation_and_is_not_inferred(self) -> None:
        with tempfile.TemporaryDirectory(prefix="threshold-audit-") as temporary:
            fixture = build_fixture(
                Path(temporary),
                include_test_zero=True,
            )
            detector = FakeDetector(
                fixture["model"],
                scores=[0.18, 0.16],
            )

            report = audit_thresholds(
                data_root=fixture["data_root"],
                baseline_report_path=fixture["report"],
                model_path=fixture["model"],
                thresholds=(0.20, 0.15, 0.10),
                detector=detector,
            )

            self.assertFalse(report["selection_eligible"])
            self.assertIsNone(
                report["recommended_threshold_for_full_rerun"]
            )
            self.assertEqual(
                report["split_policy"]["blocked_test_or_other_images"],
                1,
            )
            self.assertEqual(detector.calls, 2)

    def test_rejects_tampered_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory(prefix="threshold-audit-") as temporary:
            fixture = build_fixture(Path(temporary))
            fixture["checkpoint"].write_text("tampered\n", encoding="utf-8")
            detector = FakeDetector(fixture["model"], scores=[0.2, 0.2])

            with self.assertRaisesRegex(ValueError, "checkpoint SHA-256"):
                audit_thresholds(
                    data_root=fixture["data_root"],
                    baseline_report_path=fixture["report"],
                    model_path=fixture["model"],
                    thresholds=(0.20, 0.15),
                    detector=detector,
                )

    def test_rejects_baseline_or_invalid_thresholds(self) -> None:
        with tempfile.TemporaryDirectory(prefix="threshold-audit-") as temporary:
            fixture = build_fixture(Path(temporary))
            detector = FakeDetector(fixture["model"], scores=[0.2, 0.2])
            for thresholds in ((0.25,), (0.0,), (float("nan"),)):
                with self.subTest(thresholds=thresholds):
                    with self.assertRaisesRegex(ValueError, "候选阈值"):
                        audit_thresholds(
                            data_root=fixture["data_root"],
                            baseline_report_path=fixture["report"],
                            model_path=fixture["model"],
                            thresholds=thresholds,
                            detector=detector,
                        )


if __name__ == "__main__":
    unittest.main()
