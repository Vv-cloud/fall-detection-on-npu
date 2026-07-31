from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from evaluation.evaluate_candidate import _npu_evidence, _video_performance


class CandidatePerformanceTests(unittest.TestCase):
    def test_only_1080p_samples_enter_performance_summary(self) -> None:
        predictions = {
            "videos": [
                {
                    "source": {"width": 1920, "height": 1080},
                    "runtime": {
                        "execution_provider": "VitisAIExecutionProvider",
                        "end_to_end_latency": {"samples_ms": [10.0, 20.0, 30.0]},
                    },
                },
                {
                    "source": {"width": 1280, "height": 720},
                    "runtime": {
                        "end_to_end_latency": {"samples_ms": [999.0]},
                    },
                },
            ]
        }

        report = _video_performance(predictions)

        self.assertEqual(report["eligible_videos"], 1)
        self.assertEqual(report["measured_frames"], 3)
        self.assertEqual(report["mean_ms"], 20.0)
        self.assertFalse(report["formal_npu_claim"])

    def test_missing_npu_and_profiler_evidence_remains_blocked(self) -> None:
        performance = {
            "eligible_videos": 0,
            "measured_frames": 0,
            "p95_ms": None,
            "formal_npu_claim": False,
        }

        result = _npu_evidence("a" * 64, None, None, performance)

        self.assertEqual(result["status"], "BLOCKED")
        self.assertFalse(performance["formal_npu_claim"])

    def test_strict_npu_and_vendor_profiler_can_pass(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-candidate-") as temporary:
            root = Path(temporary)
            model_sha = "a" * 64
            strict_path = root / "strict.json"
            strict_path.write_text(
                json.dumps(
                    {
                        "status": "completed",
                        "cpu_fallback_allowed": False,
                        "model": {"sha256": model_sha},
                        "operator_assignment": {
                            "cpu_node_events": 0,
                            "npu_node_events": 10,
                        },
                    }
                ),
                encoding="utf-8",
            )
            profiler_path = root / "profiler.json"
            profiler_path.write_text(
                json.dumps(
                    {
                        "schema_version": "fallguard-npu-profiler-v1",
                        "model_sha256": model_sha,
                        "input_resolution": "1920x1080",
                        "warmup_runs": 20,
                        "measured_runs": 200,
                        "end_to_end_p95_ms": 50.0,
                        "npu_peak_storage_bytes": 10_000_000,
                    }
                ),
                encoding="utf-8",
            )
            performance = {
                "eligible_videos": 1,
                "measured_frames": 200,
                "p95_ms": 50.0,
                "formal_npu_claim": False,
                "session_execution_providers": ["VitisAIExecutionProvider"],
            }

            result = _npu_evidence(
                model_sha,
                strict_path,
                profiler_path,
                performance,
            )

            self.assertEqual(result["status"], "PASS")
            self.assertTrue(performance["formal_npu_claim"])


if __name__ == "__main__":
    unittest.main()
