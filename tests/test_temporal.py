from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fall_detection_mvp import SkeletonFeatures
from fallguard.temporal import (
    TEMPORAL_CONTRACT_VERSION,
    TEMPORAL_FEATURE_DIM,
    CallableTemporalBackend,
    FixedFeatureWindow,
    HeuristicTemporalBackend,
    TemporalJudge,
    TemporalWindowSpec,
    WindowNotReadyError,
    encode_skeleton_features,
    validate_temporal_tensor,
)


def _features(value: float = 0.0) -> SkeletonFeatures:
    return SkeletonFeatures(
        torso_angle_deg=value,
        torso_angle_delta=value,
        bbox_ratio=value,
        center_drop=value,
        hip_velocity_y=value,
        height_loss=value,
        low_duration_s=value,
        mean_keypoint_confidence=value,
        visible_joint_ratio=value,
        motion_score=value,
    )


class TemporalContractTests(unittest.TestCase):
    def test_固定特征顺序与归一化(self) -> None:
        vector = encode_skeleton_features(
            SkeletonFeatures(
                torso_angle_deg=45.0,
                torso_angle_delta=90.0,
                bbox_ratio=1.0,
                center_drop=0.5,
                hip_velocity_y=1.0,
                height_loss=0.5,
                low_duration_s=1.5,
                mean_keypoint_confidence=0.8,
                visible_joint_ratio=0.7,
                motion_score=0.6,
            )
        )

        self.assertEqual(TEMPORAL_CONTRACT_VERSION, "fallguard-temporal-v1")
        self.assertEqual(vector.shape, (TEMPORAL_FEATURE_DIM,))
        self.assertEqual(vector.dtype, np.float32)
        np.testing.assert_allclose(
            vector,
            np.asarray((0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.8, 0.7, 0.6)),
            atol=1e-6,
        )

    def test_维度与非法数值被拒绝(self) -> None:
        with self.assertRaisesRegex(ValueError, "维度"):
            encode_skeleton_features([0.0] * (TEMPORAL_FEATURE_DIM - 1))
        with self.assertRaisesRegex(ValueError, "有限数值"):
            encode_skeleton_features([0.0] * 9 + [float("nan")])

        spec = TemporalWindowSpec(window_size=4, stride=1)
        with self.assertRaisesRegex(ValueError, "形状"):
            validate_temporal_tensor(
                np.zeros((1, 3, TEMPORAL_FEATURE_DIM), dtype=np.float32),
                spec,
            )
        with self.assertRaisesRegex(ValueError, "float32"):
            validate_temporal_tensor(
                np.zeros(spec.input_shape, dtype=np.float64),
                spec,
            )

    def test_窗口边界与时间顺序(self) -> None:
        spec = TemporalWindowSpec(window_size=4, stride=2, normalize=False)
        window = FixedFeatureWindow(spec)
        for index in range(3):
            window.append(float(index), [float(index)] * TEMPORAL_FEATURE_DIM)

        self.assertFalse(window.ready)
        self.assertFalse(window.should_infer)
        with self.assertRaisesRegex(WindowNotReadyError, "当前只有 3 帧"):
            window.tensor()

        window.append(3.0, [3.0] * TEMPORAL_FEATURE_DIM)
        self.assertTrue(window.ready)
        self.assertTrue(window.should_infer)
        np.testing.assert_array_equal(
            window.tensor()[0, :, 0],
            np.asarray((0.0, 1.0, 2.0, 3.0), dtype=np.float32),
        )

        window.append(4.0, [4.0] * TEMPORAL_FEATURE_DIM)
        self.assertFalse(window.should_infer)
        window.append(5.0, [5.0] * TEMPORAL_FEATURE_DIM)
        self.assertTrue(window.should_infer)
        np.testing.assert_array_equal(
            window.tensor()[0, :, 0],
            np.asarray((2.0, 3.0, 4.0, 5.0), dtype=np.float32),
        )
        np.testing.assert_array_equal(window.timestamps(), (2.0, 3.0, 4.0, 5.0))

        with self.assertRaisesRegex(ValueError, "严格递增"):
            window.append(5.0, [0.0] * TEMPORAL_FEATURE_DIM)

    def test_大量追加仍保持固定内存(self) -> None:
        spec = TemporalWindowSpec(window_size=8, stride=2)
        window = FixedFeatureWindow(spec)
        allocated = window.allocated_bytes

        for index in range(1_000):
            window.append(float(index), _features(0.2))

        self.assertEqual(len(window), spec.window_size)
        self.assertEqual(window.total_samples, 1_000)
        self.assertEqual(window.allocated_bytes, allocated)
        self.assertEqual(
            allocated,
            spec.window_size * (TEMPORAL_FEATURE_DIM * 4 + 8),
        )


class TemporalBackendTests(unittest.TestCase):
    def test_可调用正式后端输出统一判定(self) -> None:
        spec = TemporalWindowSpec(window_size=4, stride=1)
        captured: list[tuple[int, ...]] = []

        def predictor(tensor: np.ndarray) -> np.ndarray:
            captured.append(tensor.shape)
            return np.asarray([[0.0, 2.0]], dtype=np.float32)

        backend = CallableTemporalBackend(
            predictor,
            name="fake-npu-temporal",
            threshold=0.6,
        )
        tensor = np.zeros(spec.input_shape, dtype=np.float32)
        decision = backend.infer(tensor, spec)

        self.assertEqual(captured, [spec.input_shape])
        self.assertEqual(decision.backend_name, "fake-npu-temporal")
        self.assertFalse(decision.is_fallback)
        self.assertTrue(decision.predicted_fall)
        self.assertGreater(decision.fall_probability, 0.8)
        self.assertAlmostEqual(sum(decision.probabilities), 1.0)

    def test_正式后端拒绝错误输出维度(self) -> None:
        spec = TemporalWindowSpec(window_size=4, stride=1)
        backend = CallableTemporalBackend(
            lambda _: np.zeros(3, dtype=np.float32),
        )
        with self.assertRaisesRegex(ValueError, "模型输出形状"):
            backend.infer(np.zeros(spec.input_shape, dtype=np.float32), spec)

    def test_启发式后端明确标记为回退(self) -> None:
        spec = TemporalWindowSpec(window_size=4, stride=1)
        risky = encode_skeleton_features(
            SkeletonFeatures(
                torso_angle_deg=90.0,
                torso_angle_delta=180.0,
                bbox_ratio=2.0,
                center_drop=1.0,
                hip_velocity_y=2.0,
                height_loss=1.0,
                low_duration_s=3.0,
                mean_keypoint_confidence=1.0,
                visible_joint_ratio=1.0,
                motion_score=1.0,
            )
        )
        tensor = np.repeat(risky[np.newaxis, np.newaxis, :], 4, axis=1)
        decision = HeuristicTemporalBackend().infer(tensor, spec)

        self.assertTrue(decision.is_fallback)
        self.assertEqual(decision.backend_name, "heuristic-temporal-fallback")
        self.assertTrue(decision.predicted_fall)
        self.assertGreater(decision.fall_probability, 0.9)

    def test_会话只在窗口和步长边界执行后端(self) -> None:
        spec = TemporalWindowSpec(window_size=3, stride=2)
        calls = 0

        def predictor(_: np.ndarray) -> np.ndarray:
            nonlocal calls
            calls += 1
            return np.asarray((0.7, 0.3), dtype=np.float32)

        judge = TemporalJudge(CallableTemporalBackend(predictor), spec)
        outputs = [
            judge.update(float(index), _features(0.2))
            for index in range(6)
        ]

        self.assertIsNone(outputs[0])
        self.assertIsNone(outputs[1])
        self.assertIsNotNone(outputs[2])
        self.assertIsNone(outputs[3])
        self.assertIsNotNone(outputs[4])
        self.assertIsNone(outputs[5])
        self.assertEqual(calls, 2)


if __name__ == "__main__":
    unittest.main()

