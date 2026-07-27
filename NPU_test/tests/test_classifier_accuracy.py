from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.classifier_accuracy import (
    confusion_metrics,
    evaluate_classifier,
    sha256_file,
    verify_preparation_report,
)


MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "fall_mobilenetv3_small_v1"
    / "fall_classifier_fp32.onnx"
)


class ClassifierAccuracyTests(unittest.TestCase):
    def test_混淆矩阵指标(self) -> None:
        confusion = np.asarray(
            [
                [2, 0, 0, 0, 0],
                [0, 1, 1, 0, 0],
                [0, 0, 2, 0, 0],
                [0, 0, 0, 2, 0],
                [0, 0, 0, 1, 1],
            ],
            dtype=np.int64,
        )
        metrics = confusion_metrics(confusion)
        self.assertEqual(metrics["accuracy"], 0.8)
        self.assertLess(metrics["accuracy_ci95"]["lower"], 0.8)
        self.assertGreater(metrics["accuracy_ci95"]["upper"], 0.8)
        self.assertEqual(metrics["classes"][4]["support"], 2)
        self.assertEqual(metrics["classes"][4]["recall"], 0.5)
        self.assertEqual(
            metrics["classes"][4]["recall_ci95"]["method"],
            "Wilson score",
        )

    def test_真实模型生成带哈希的复测报告(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-accuracy-") as temporary:
            root = Path(temporary)
            frames = root / "frames" / "test"
            frames.mkdir(parents=True)
            image_path = frames / "sample.jpg"
            image = np.full((224, 224, 3), 127, dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(image_path), image))
            manifest = root / "test_manifest.csv"
            with manifest.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=("image", "class_index"))
                writer.writeheader()
                writer.writerow({"image": "test/sample.jpg", "class_index": "0"})
            source_report = root / "source.json"
            source_report.write_text(
                json.dumps(
                    {
                        "test": {
                            "accuracy": 1.0,
                            "confusion_matrix": [
                                [1, 0, 0, 0, 0],
                                [0, 0, 0, 0, 0],
                                [0, 0, 0, 0, 0],
                                [0, 0, 0, 0, 0],
                                [0, 0, 0, 0, 0],
                            ],
                        }
                    }
                ),
                encoding="utf-8",
            )
            preparation_report = root / "preparation_report.json"
            preparation_report.write_text(
                json.dumps(
                    {
                        "schema_version": "phasefall-omnifall-preparation-v1",
                        "dataset": {
                            "archive": {
                                "path": "sample.tar",
                                "size_bytes": 1024,
                                "sha256": "b" * 64,
                            },
                            "metadata": [],
                        },
                        "splits": {
                            "test": {
                                "manifest": manifest.name,
                                "manifest_sha256": sha256_file(manifest),
                                "selected_segments": 1,
                                "written_samples": 1,
                                "failures": 0,
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )

            report = evaluate_classifier(
                root,
                manifest,
                MODEL_PATH,
                dataset_kind="other",
                source_report=source_report,
                preparation_report=preparation_report,
            )

            self.assertEqual(report["dataset"]["evaluated_samples"], 1)
            self.assertEqual(len(report["model"]["sha256"]), 64)
            self.assertEqual(len(report["dataset"]["manifest_sha256"]), 64)
            self.assertTrue(
                report["source_report_comparison"]["sample_count_matches"]
            )
            self.assertTrue(report["dataset_preparation"]["manifest_verified"])
            self.assertFalse(report["dataset_preparation"]["coverage_verified"])
            self.assertEqual(report["dataset_preparation"]["split"], "test")

    def test_准备报告与当前清单哈希不一致时拒绝复测(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-preparation-") as temporary:
            root = Path(temporary)
            manifest = root / "test_manifest.csv"
            manifest.write_text("image,class_index\ntest/a.jpg,0\n", encoding="utf-8")
            preparation_report = root / "preparation_report.json"
            preparation_report.write_text(
                json.dumps(
                    {
                        "schema_version": "phasefall-omnifall-preparation-v1",
                        "dataset": {
                            "archive": {"sha256": "c" * 64},
                            "metadata": [],
                        },
                        "splits": {
                            "test": {
                                "manifest": manifest.name,
                                "manifest_sha256": "d" * 64,
                                "selected_segments": 1,
                                "written_samples": 1,
                                "failures": 0,
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "manifest SHA-256"):
                verify_preparation_report(
                    preparation_report,
                    manifest,
                    sha256_file(manifest),
                    1,
                )

    def test_准备报告验证普通类与稀缺类覆盖(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-coverage-") as temporary:
            root = Path(temporary)
            manifest = root / "test_manifest.csv"
            manifest.write_text(
                "image,class_index\n"
                + "".join(
                    f"test/{class_index}-{sample}.jpg,{class_index}\n"
                    for class_index, count in enumerate((2, 1, 2, 2, 2))
                    for sample in range(count)
                ),
                encoding="utf-8",
            )
            coverage = {}
            for class_name, count in zip(
                ("standing", "bending", "sitting", "lying", "falling"),
                (2, 1, 2, 2, 2),
            ):
                low_support = class_name == "bending"
                coverage[class_name] = {
                    "available_segments": 1 if low_support else 3,
                    "selected_segments": count,
                    "written_samples": count,
                    "unique_videos": count,
                    "target_max": 2,
                    "coverage_status": "LOW_SUPPORT" if low_support else "PASS",
                    "low_support_expected_available": 1 if low_support else None,
                }
            preparation_report = root / "preparation_report.json"
            preparation_report.write_text(
                json.dumps(
                    {
                        "schema_version": "phasefall-omnifall-preparation-v1",
                        "dataset": {"archive": {"sha256": "a" * 64}},
                        "configuration": {
                            "low_support_exceptions": {
                                "bending": {"train": 1, "val": 1, "test": 1}
                            }
                        },
                        "splits": {
                            "test": {
                                "manifest": manifest.name,
                                "manifest_sha256": sha256_file(manifest),
                                "selected_segments": 9,
                                "written_samples": 9,
                                "failures": 0,
                                "class_coverage": coverage,
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )

            verified = verify_preparation_report(
                preparation_report,
                manifest,
                sha256_file(manifest),
                9,
                {
                    "standing": 2,
                    "bending": 1,
                    "sitting": 2,
                    "lying": 2,
                    "falling": 2,
                },
            )

            self.assertTrue(verified["coverage_verified"])
            self.assertEqual(
                verified["class_coverage"]["bending"]["coverage_status"],
                "LOW_SUPPORT",
            )
            self.assertEqual(
                verified["low_support_exceptions"]["bending"]["test"],
                1,
            )

            coverage["bending"]["written_samples"] = 2
            preparation_report.write_text(
                json.dumps(
                    {
                        "schema_version": "phasefall-omnifall-preparation-v1",
                        "dataset": {"archive": {"sha256": "a" * 64}},
                        "configuration": {
                            "low_support_exceptions": {
                                "bending": {"train": 1, "val": 1, "test": 1}
                            }
                        },
                        "splits": {
                            "test": {
                                "manifest": manifest.name,
                                "manifest_sha256": sha256_file(manifest),
                                "selected_segments": 9,
                                "written_samples": 9,
                                "failures": 0,
                                "class_coverage": coverage,
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "覆盖数量不一致"):
                verify_preparation_report(
                    preparation_report,
                    manifest,
                    sha256_file(manifest),
                    9,
                )


if __name__ == "__main__":
    unittest.main()
