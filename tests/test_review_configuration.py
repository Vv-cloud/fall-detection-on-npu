from __future__ import annotations

import unittest
from unittest.mock import patch

from app import review_settings
from fallguard.processor import VideoProcessor


class ReviewConfigurationTests(unittest.TestCase):
    def test_web_review_settings_allow_unconfigured_demo_fallback(self) -> None:
        self.assertEqual(review_settings({}), (None, "single", None))

    def test_web_review_settings_require_complete_selected_policy(self) -> None:
        with self.assertRaisesRegex(ValueError, "FALL_REVIEW_POLICY"):
            review_settings(
                {
                    "FALL_ONNX_MODEL": "candidate.onnx",
                    "FALL_REVIEW_INFERENCE_PROFILE": "edge-dual-view",
                }
            )

    def test_web_review_settings_return_complete_selected_policy(self) -> None:
        self.assertEqual(
            review_settings(
                {
                    "FALL_ONNX_MODEL": "candidate.onnx",
                    "FALL_REVIEW_INFERENCE_PROFILE": "edge-dual-view",
                    "FALL_REVIEW_POLICY": "policy.json",
                }
            ),
            (
                "candidate.onnx",
                "edge-dual-view",
                "policy.json",
            ),
        )

    def test_video_processor_passes_selected_policy_to_backend(self) -> None:
        processor = VideoProcessor(
            model_path="candidate.onnx",
            review_inference_profile="edge-dual-view",
            review_policy="policy.json",
        )
        sentinel = object()
        with patch("fallguard.processor.create_review_backend", return_value=sentinel) as create:
            self.assertIs(processor._create_review_backend(), sentinel)
        create.assert_called_once_with("candidate.onnx", "edge-dual-view", "policy.json")


if __name__ == "__main__":
    unittest.main()
