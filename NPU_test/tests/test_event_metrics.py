from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.event_metrics import EvaluationConfig, evaluate_dataset


class EventMetricsTest(unittest.TestCase):
    def test_matching_cooldown_and_metrics(self) -> None:
        ground_truth = {
            "videos": [
                {
                    "video_id": "rgb-room-01",
                    "duration_s": 3600.0,
                    "domain": "rgb",
                    "events": [
                        {
                            "event_id": "gt-1",
                            "start_s": 10.0,
                            "end_s": 12.0,
                            "track_id": "person-1",
                        },
                        {
                            "event_id": "gt-2",
                            "start_s": 30.0,
                            "end_s": 31.0,
                            "track_id": "person-1",
                        },
                    ],
                }
            ]
        }
        predictions = {
            "videos": [
                {
                    "video_id": "rgb-room-01",
                    "events": [
                        {
                            "event_id": "pred-1",
                            "alarm_s": 10.8,
                            "track_id": "person-1",
                            "confidence": 0.8,
                        },
                        {
                            "event_id": "pred-duplicate",
                            "alarm_s": 11.2,
                            "track_id": "person-1",
                            "confidence": 0.9,
                        },
                        {
                            "event_id": "pred-false",
                            "alarm_s": 50.0,
                            "track_id": "person-1",
                            "confidence": 0.7,
                        },
                    ],
                }
            ]
        }

        result = evaluate_dataset(
            ground_truth,
            predictions,
            EvaluationConfig(cooldown_s=2.0, tolerance_after_s=1.0),
        )
        overall = result["overall"]

        self.assertEqual(overall["counts"]["tp"], 1)
        self.assertEqual(overall["counts"]["fp"], 1)
        self.assertEqual(overall["counts"]["fn"], 1)
        self.assertEqual(overall["metrics"]["precision"], 0.5)
        self.assertEqual(overall["metrics"]["recall"], 0.5)
        self.assertEqual(overall["metrics"]["f1"], 0.5)
        self.assertEqual(overall["metrics"]["false_alarms_per_hour"], 1.0)
        self.assertAlmostEqual(overall["metrics"]["ttd_median_s"], 0.8)
        self.assertEqual(result["by_domain"]["rgb"]["counts"]["tp"], 1)

    def test_track_mismatch_does_not_match(self) -> None:
        ground_truth = {
            "videos": [
                {
                    "video_id": "multi-person",
                    "duration_s": 60.0,
                    "domain": "ir",
                    "events": [
                        {
                            "event_id": "gt-1",
                            "start_s": 5.0,
                            "end_s": 8.0,
                            "track_id": "person-a",
                        }
                    ],
                }
            ]
        }
        predictions = {
            "videos": [
                {
                    "video_id": "multi-person",
                    "events": [
                        {
                            "event_id": "pred-1",
                            "trigger_time_s": 6.0,
                            "track_id": "person-b",
                            "final_state": "CONFIRMED",
                        }
                    ],
                }
            ]
        }

        result = evaluate_dataset(ground_truth, predictions)
        self.assertEqual(result["overall"]["counts"]["tp"], 0)
        self.assertEqual(result["overall"]["counts"]["fp"], 1)
        self.assertEqual(result["overall"]["counts"]["fn"], 1)

    def test_rejects_unknown_prediction_video(self) -> None:
        ground_truth = {
            "videos": [
                {
                    "video_id": "known",
                    "duration_s": 10.0,
                    "events": [],
                }
            ]
        }
        predictions = {
            "videos": [
                {
                    "video_id": "unknown",
                    "events": [],
                }
            ]
        }

        with self.assertRaisesRegex(ValueError, "未知视频"):
            evaluate_dataset(ground_truth, predictions)


if __name__ == "__main__":
    unittest.main()
