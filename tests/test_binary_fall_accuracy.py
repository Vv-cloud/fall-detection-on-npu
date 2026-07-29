from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.binary_fall_accuracy import (
    aggregate_video_predictions,
    binary_confusion_metrics,
    load_video_labels,
)


class BinaryFallAccuracyTests(unittest.TestCase):
    def test_聚合规则和二分类指标(self) -> None:
        probabilities = [
            [0.70, 0.10, 0.05, 0.05, 0.10],
            [0.15, 0.10, 0.05, 0.05, 0.65],
            [0.50, 0.10, 0.10, 0.20, 0.10],
        ]
        aggregate = aggregate_video_predictions(probabilities, threshold=0.5)
        self.assertEqual(aggregate["max_falling_probability"], 0.65)
        self.assertTrue(aggregate["threshold_prediction"])
        self.assertTrue(aggregate["argmax_any"])

        metrics = binary_confusion_metrics(
            [False, False, True, True],
            [False, True, False, True],
        )
        self.assertEqual(metrics["confusion_matrix"], [[1, 1], [1, 1]])
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["f1"], 0.5)

    def test_缺少视频级标签时拒绝评测(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phasefall-binary-labels-") as temporary:
            metadata = Path(temporary) / "ground_truth.json"
            metadata.write_text(
                json.dumps(
                    [
                        {
                            "vid_id": "sample",
                            "n_frames": 3,
                        }
                    ]
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "has_fall"):
                load_video_labels(metadata)


if __name__ == "__main__":
    unittest.main()
