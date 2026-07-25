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

from evaluation.classifier_accuracy import confusion_metrics, evaluate_classifier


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
        self.assertEqual(metrics["classes"][4]["support"], 2)
        self.assertEqual(metrics["classes"][4]["recall"], 0.5)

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

            report = evaluate_classifier(
                root,
                manifest,
                MODEL_PATH,
                dataset_kind="other",
                source_report=source_report,
            )

            self.assertEqual(report["dataset"]["evaluated_samples"], 1)
            self.assertEqual(len(report["model"]["sha256"]), 64)
            self.assertEqual(len(report["dataset"]["manifest_sha256"]), 64)
            self.assertTrue(
                report["source_report_comparison"]["sample_count_matches"]
            )


if __name__ == "__main__":
    unittest.main()
