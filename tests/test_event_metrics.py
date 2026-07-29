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
                    "duration_s": 60.0,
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
                },
                {
                    "video_id": "rgb-negative-01",
                    "duration_s": 3600.0,
                    "domain": "rgb",
                    "events": [],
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
                },
                {
                    "video_id": "rgb-negative-01",
                    "events": [
                        {
                            "event_id": "pred-negative-false",
                            "alarm_s": 50.0,
                            "track_id": "person-2",
                            "confidence": 0.7,
                        }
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
        self.assertEqual(overall["counts"]["fp"], 2)
        self.assertEqual(overall["counts"]["fn"], 1)
        self.assertEqual(overall["counts"]["negative_videos"], 1)
        self.assertEqual(overall["counts"]["false_alarms_on_negative_videos"], 1)
        self.assertEqual(overall["metrics"]["precision"], 0.333333)
        self.assertEqual(overall["metrics"]["recall"], 0.5)
        self.assertEqual(overall["metrics"]["f1"], 0.4)
        self.assertEqual(overall["metrics"]["false_alarms_per_hour"], 1.0)
        self.assertEqual(overall["metrics"]["negative_duration_s"], 3600.0)
        self.assertAlmostEqual(overall["metrics"]["ttd_median_s"], 0.8)
        self.assertEqual(result["by_domain"]["rgb"]["counts"]["tp"], 1)
        self.assertEqual(result["schema_version"], "fallguard-event-accuracy-v1")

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

    def test_没有纯负视频时不伪造误报率(self) -> None:
        ground_truth = {
            "videos": [
                {
                    "video_id": "fall-only",
                    "duration_s": 30.0,
                    "events": [{"start_s": 5.0, "end_s": 8.0}],
                }
            ]
        }
        predictions = {
            "videos": [
                {
                    "video_id": "fall-only",
                    "events": [{"alarm_s": 20.0}],
                }
            ]
        }

        result = evaluate_dataset(ground_truth, predictions)

        self.assertEqual(result["overall"]["counts"]["fp"], 1)
        self.assertIsNone(result["overall"]["metrics"]["false_alarms_per_hour"])
        self.assertEqual(
            result["overall"]["metrics"]["false_alarms_per_total_hour"],
            120.0,
        )

    def test_拒绝重复真实视频和非法时间(self) -> None:
        duplicate = {
            "videos": [
                {"video_id": "same", "duration_s": 10.0, "events": []},
                {"video_id": "same", "duration_s": 10.0, "events": []},
            ]
        }
        with self.assertRaisesRegex(ValueError, "重复 video_id"):
            evaluate_dataset(duplicate, {"videos": []})

        invalid_time = {
            "videos": [
                {
                    "video_id": "bad-time",
                    "duration_s": 10.0,
                    "events": [{"start_s": 5.0, "end_s": 11.0}],
                }
            ]
        }
        with self.assertRaisesRegex(ValueError, "视频时长范围"):
            evaluate_dataset(invalid_time, {"videos": []})


if __name__ == "__main__":
    unittest.main()
