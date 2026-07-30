from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.classifier_accuracy import (
    confusion_metrics,
    evaluate_classifier,
    sha256_file,
    validate_preparation_kind,
    verify_preparation_report,
)
from training.image_artifacts import write_jpeg_verified
from training.omnifall_archive import (
    OFFICIAL_ARCHIVE_SHA256,
    OFFICIAL_ARCHIVE_SIZE_BYTES,
    OFFICIAL_METADATA_REVISION,
    OFFICIAL_METADATA_SHA256,
)


MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "fall_mobilenetv3_small_v1"
    / "fall_classifier_fp32.onnx"
)


def _formal_dataset() -> dict:
    path_set_hash = "e" * 64
    return {
        "formal_eligible": True,
        "revision": OFFICIAL_METADATA_REVISION,
        "archive": {
            "size_bytes": OFFICIAL_ARCHIVE_SIZE_BYTES,
            "sha256": OFFICIAL_ARCHIVE_SHA256,
            "video_count": 12_000,
            "official_size_verified": True,
            "official_sha256_verified": True,
            "formal_eligible": True,
            "metadata_coverage": {
                "complete": True,
                "expected_video_count": 12_000,
                "matched_video_count": 12_000,
                "path_set_sha256_match": True,
                "expected_video_paths_sha256": path_set_hash,
                "archive_video_paths_sha256": path_set_hash,
            },
            "metadata_contract": {
                "verified": True,
                "total_video_count": 12_000,
                "split_video_counts": {
                    "train": 9_600,
                    "val": 1_200,
                    "test": 1_200,
                },
            },
        },
        "metadata": [
            {
                "path": path,
                "sha256": digest,
                "expected_sha256": digest,
                "official_sha256_verified": True,
            }
            for path, digest in OFFICIAL_METADATA_SHA256.items()
        ],
    }


class ClassifierAccuracyTests(unittest.TestCase):
    def test_全帧与ROI准备报告不能互换口径(self) -> None:
        with self.assertRaisesRegex(ValueError, "full-frame 必须使用"):
            validate_preparation_kind(
                "full-frame",
                "phasefall-omnifall-roi-preparation-v1",
            )
        with self.assertRaisesRegex(ValueError, "roi 必须使用"):
            validate_preparation_kind(
                "roi",
                "phasefall-omnifall-preparation-v1",
            )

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
            image_path = frames / "sample.jpg.bin"
            image = np.full((224, 224, 3), 127, dtype=np.uint8)
            write_jpeg_verified(image_path, image, 90)
            manifest = root / "test_manifest.csv"
            with manifest.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=("image", "class_index"))
                writer.writeheader()
                writer.writerow({"image": "test/sample.jpg.bin", "class_index": "0"})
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
            manifest.write_text(
                "image,class_index\ntest/a.jpg.bin,0\n",
                encoding="utf-8",
            )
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
                    f"test/{class_index}-{sample}.jpg.bin,{class_index}\n"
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
                        "dataset": _formal_dataset(),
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
                        "dataset": _formal_dataset(),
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

    def test_非官方归档不能进入正式准确率(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-nonofficial-") as temporary:
            root = Path(temporary)
            manifest = root / "test_manifest.csv"
            manifest.write_text(
                "image,class_index\ntest/a.jpg.bin,0\n",
                encoding="utf-8",
            )
            preparation_report = root / "preparation_report.json"
            preparation_report.write_text(
                json.dumps(
                    {
                        "schema_version": "phasefall-omnifall-preparation-v1",
                        "dataset": {
                            "formal_eligible": False,
                            "archive": {
                                "sha256": "a" * 64,
                                "formal_eligible": False,
                            },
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

            with self.assertRaisesRegex(ValueError, "正式门禁"):
                verify_preparation_report(
                    preparation_report,
                    manifest,
                    sha256_file(manifest),
                    1,
                )

    def test_测试图片哈希与manifest不一致时拒绝推理(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-image-hash-") as temporary:
            root = Path(temporary)
            image_path = root / "frames/test/a.jpg.bin"
            image_path.parent.mkdir(parents=True)
            write_jpeg_verified(
                image_path,
                np.full((32, 32, 3), 127, dtype=np.uint8),
                90,
            )
            manifest = root / "test_manifest.csv"
            manifest.write_text(
                "image,image_sha256,class_index\n"
                f"test/a.jpg.bin,{'0' * 64},0\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "测试图片 SHA-256"):
                evaluate_classifier(
                    root,
                    manifest,
                    MODEL_PATH,
                    dataset_kind="other",
                )

    def test_正式口径缺少准备报告时拒绝复测(self) -> None:
        with tempfile.TemporaryDirectory(
            prefix="fallguard-formal-preparation-"
        ) as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(
                ValueError,
                "必须提供 preparation report",
            ):
                evaluate_classifier(
                    root,
                    root / "test_manifest.csv",
                    MODEL_PATH,
                    dataset_kind="full-frame",
                )

    def test_正式全帧与ROI复测拒绝limit抽样(self) -> None:
        with tempfile.TemporaryDirectory(
            prefix="fallguard-formal-limit-"
        ) as temporary:
            root = Path(temporary)
            for dataset_kind in ("full-frame", "roi"):
                with self.subTest(dataset_kind=dataset_kind):
                    with self.assertRaisesRegex(
                        ValueError,
                        "正式.*禁止使用 limit",
                    ):
                        evaluate_classifier(
                            root,
                            root / "test_manifest.csv",
                            MODEL_PATH,
                            dataset_kind=dataset_kind,
                            limit=1,
                            preparation_report=root / "preparation_report.json",
                        )

    def test_无正式报告的开发口径保留limit抽样能力(self) -> None:
        with tempfile.TemporaryDirectory(
            prefix="fallguard-development-limit-"
        ) as temporary:
            root = Path(temporary)
            image_path = root / "frames/test/sample.jpg.bin"
            image = np.full((32, 32, 3), 127, dtype=np.uint8)
            image_hash = write_jpeg_verified(image_path, image, 90)
            manifest = root / "test_manifest.csv"
            manifest.write_text(
                "image,image_sha256,class_index\n"
                f"test/sample.jpg.bin,{image_hash},0\n",
                encoding="utf-8",
            )
            probabilities = np.asarray(
                [0.9, 0.025, 0.025, 0.025, 0.025],
                dtype=np.float32,
            )
            with patch(
                "evaluation.classifier_accuracy.OpenCvOnnxReviewBackend"
            ) as backend_type:
                backend_type.return_value.infer.return_value = probabilities
                report = evaluate_classifier(
                    root,
                    manifest,
                    MODEL_PATH,
                    dataset_kind="other",
                    limit=1,
                    inference_profile="edge-dual-view",
                )

            self.assertTrue(report["dataset"]["limited"])
            self.assertEqual(report["dataset"]["evaluated_samples"], 1)
            self.assertNotIn("dataset_preparation", report)
            self.assertEqual(
                report["model"]["inference_profile"],
                "edge-dual-view",
            )

    def test_非跌倒策略与原始模型指标同时保留(self) -> None:
        with tempfile.TemporaryDirectory(
            prefix="fallguard-nonfall-policy-report-"
        ) as temporary:
            root = Path(temporary)
            rows = []
            for index, class_index in enumerate((0, 4)):
                image_path = root / f"frames/test/sample-{index}.jpg.bin"
                image_hash = write_jpeg_verified(
                    image_path,
                    np.full((32, 32, 3), 64 + index, dtype=np.uint8),
                    90,
                )
                rows.append((f"test/sample-{index}.jpg.bin", image_hash, class_index))
            manifest = root / "test_manifest.csv"
            manifest.write_text(
                "image,image_sha256,class_index\n"
                + "".join(f"{image},{digest},{label}\n" for image, digest, label in rows),
                encoding="utf-8",
            )
            policy = root / "policy.json"
            policy.write_text(
                json.dumps(
                    {
                        "schema_version": "fallguard-nonfall-rejection-policy-v1",
                        "selection_split": "validation",
                        "inference_profile": "edge-dual-view",
                        "source_model": {"sha256": sha256_file(MODEL_PATH)},
                        "nonfall_threshold": 0.85,
                        "minimum_validation_falling_recall": 0.9,
                    }
                ),
                encoding="utf-8",
            )
            probabilities = (
                np.asarray((0.90, 0.02, 0.02, 0.01, 0.05), dtype=np.float32),
                np.asarray((0.40, 0.20, 0.10, 0.10, 0.20), dtype=np.float32),
            )
            with patch(
                "evaluation.classifier_accuracy.OpenCvOnnxReviewBackend"
            ) as backend_type:
                backend_type.return_value.infer.side_effect = probabilities
                report = evaluate_classifier(
                    root,
                    manifest,
                    MODEL_PATH,
                    dataset_kind="other",
                    inference_profile="edge-dual-view",
                    decision_policy=policy,
                )

            self.assertEqual(report["raw_model_metrics"]["accuracy"], 0.5)
            self.assertEqual(report["metrics"]["accuracy"], 1.0)
            self.assertEqual(report["decision_policy"]["selection_split"], "validation")

    def test_图片路径别名与反斜杠在计数前被拒绝(self) -> None:
        invalid_manifests = (
            "image,class_index\ntest/a.jpg.bin,0\ntest/./a.jpg.bin,0\n",
            "image,class_index\ntest/a.jpg.bin,0\ntest\\\\a.jpg.bin,0\n",
            "image,class_index\ntest/a.jpg.bin,0\ntest//a.jpg.bin,0\n",
            "image,class_index\ntest/A.jpg.bin,0\ntest/a.jpg.bin,0\n",
        )
        for content in invalid_manifests:
            with self.subTest(content=content):
                with tempfile.TemporaryDirectory(
                    prefix="fallguard-image-alias-"
                ) as temporary:
                    root = Path(temporary)
                    manifest = root / "test_manifest.csv"
                    manifest.write_text(content, encoding="utf-8")
                    with self.assertRaisesRegex(
                        ValueError,
                        "别名|无效|规范化后重复",
                    ):
                        evaluate_classifier(
                            root,
                            manifest,
                            MODEL_PATH,
                            dataset_kind="other",
                        )

    def test_拒绝Windows特殊路径形成图片别名(self) -> None:
        invalid_paths = (
            "test/a.jpg.bin:payload",
            "test/a.jpg.bin.",
            "test /a.jpg.bin",
            "test/a.jpg.bin ",
            "test/CON.jpg.bin",
            "test/com1.jpg.bin",
            "NUL/valid.jpg.bin",
        )
        for image in invalid_paths:
            with self.subTest(image=image):
                with tempfile.TemporaryDirectory(
                    prefix="fallguard-windows-path-"
                ) as temporary:
                    root = Path(temporary)
                    manifest = root / "test_manifest.csv"
                    manifest.write_text(
                        f"image,class_index\n{image},0\n",
                        encoding="utf-8",
                    )
                    with self.assertRaisesRegex(
                        ValueError,
                        "ADS|尾随点或空格|保留设备名|无效",
                    ):
                        evaluate_classifier(
                            root,
                            manifest,
                            MODEL_PATH,
                            dataset_kind="other",
                        )


if __name__ == "__main__":
    unittest.main()
