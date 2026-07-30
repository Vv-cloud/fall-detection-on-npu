from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fall_detection_mvp import (
    NonfallRejectionReviewBackend,
    ReviewBackend,
    SkeletonFeatures,
    apply_nonfall_rejection_policy,
    load_nonfall_rejection_policy,
    nonfall_rejection_prediction,
    sha256_file,
)
from training.calibrate_nonfall_policy import (
    falling_metrics,
    policy_predictions,
    select_nonfall_threshold,
)


class _FixedBackend(ReviewBackend):
    def __init__(self, probabilities: np.ndarray) -> None:
        self.probabilities = probabilities
        self.warmup_calls = 0

    def warmup(self, roi_size: int, iterations: int = 10) -> None:
        self.warmup_calls += 1

    def infer(self, roi: np.ndarray, features: SkeletonFeatures) -> np.ndarray:
        return self.probabilities.copy()


class NonfallPolicyTests(unittest.TestCase):
    def test_prediction_requires_strong_nonfall_evidence(self) -> None:
        self.assertEqual(
            nonfall_rejection_prediction((0.40, 0.20, 0.10, 0.10, 0.20), 0.85),
            4,
        )
        self.assertEqual(
            nonfall_rejection_prediction((0.70, 0.10, 0.05, 0.05, 0.10), 0.85),
            0,
        )

    def test_runtime_mapping_uses_half_as_policy_boundary(self) -> None:
        below = apply_nonfall_rejection_policy(
            (0.30, 0.20, 0.15, 0.14, 0.21),
            0.80,
        )
        above = apply_nonfall_rejection_policy(
            (0.35, 0.20, 0.15, 0.11, 0.19),
            0.80,
        )
        self.assertGreater(float(below[4]), 0.5)
        self.assertLess(float(above[4]), 0.5)
        self.assertAlmostEqual(float(below.sum()), 1.0, places=6)
        self.assertAlmostEqual(float(above.sum()), 1.0, places=6)
        boundary = apply_nonfall_rejection_policy(
            (0.25, 0.25, 0.125, 0.125, 0.25),
            0.75,
        )
        self.assertLess(float(boundary[4]), 0.5)

    def test_threshold_selection_meets_recall_then_maximizes_accuracy(self) -> None:
        probabilities = np.asarray(
            [
                (0.70, 0.10, 0.05, 0.05, 0.10),
                (0.10, 0.70, 0.05, 0.05, 0.10),
                (0.15, 0.10, 0.05, 0.40, 0.30),
                (0.10, 0.10, 0.05, 0.20, 0.55),
                (0.15, 0.10, 0.05, 0.45, 0.25),
                (0.10, 0.10, 0.05, 0.15, 0.60),
            ],
            dtype=np.float32,
        )
        labels = np.asarray((0, 1, 4, 4, 4, 4), dtype=np.int64)
        threshold, metrics = select_nonfall_threshold(
            probabilities,
            labels,
            0.75,
        )
        predictions = policy_predictions(probabilities, threshold)
        self.assertGreaterEqual(float(falling_metrics(metrics)["recall"]), 0.75)
        self.assertGreaterEqual(int(np.sum(predictions[labels == 4] == 4)), 3)

    def test_policy_loader_binds_validation_model_and_profile(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model.onnx"
            model.write_bytes(b"model")
            policy = root / "policy.json"
            payload = {
                "schema_version": "fallguard-nonfall-rejection-policy-v1",
                "selection_split": "validation",
                "inference_profile": "edge-dual-view",
                "source_model": {"sha256": sha256_file(model)},
                "nonfall_threshold": 0.88,
            }
            policy.write_text(json.dumps(payload), encoding="utf-8")
            loaded = load_nonfall_rejection_policy(
                policy,
                model,
                "edge-dual-view",
            )
            self.assertEqual(loaded["nonfall_threshold"], 0.88)
            with self.assertRaisesRegex(ValueError, "profile"):
                load_nonfall_rejection_policy(policy, model, "single")

    def test_backend_wrapper_applies_policy_and_delegates_warmup(self) -> None:
        base = _FixedBackend(
            np.asarray((0.30, 0.20, 0.15, 0.14, 0.21), dtype=np.float32)
        )
        backend = NonfallRejectionReviewBackend(base, 0.80)
        backend.warmup(224, 3)
        adjusted = backend.infer(
            np.zeros((16, 16, 3), dtype=np.uint8),
            SkeletonFeatures(),
        )
        self.assertEqual(base.warmup_calls, 1)
        self.assertGreater(float(adjusted[4]), 0.5)


if __name__ == "__main__":
    unittest.main()
