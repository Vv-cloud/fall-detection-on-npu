from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fall_detection_mvp import (
    BufferedSample,
    CandidateEvent,
    Config,
    EventLogger,
    EventState,
    FallStateMachine,
    ReviewResult,
    SkeletonFeatures,
    TemporalAggregator,
)
from fallguard.temporal import (
    CallableTemporalBackend,
    HeuristicTemporalBackend,
    TemporalJudge,
    TemporalWindowSpec,
)
from fallguard.temporal_adapter import EventTemporalAdapter


def _fall_features() -> SkeletonFeatures:
    return SkeletonFeatures(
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


def _event(
    event_id: str = "event-1",
    *,
    reviewed_indices: tuple[int, ...] = (0, 1, 2),
) -> CandidateEvent:
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    event = CandidateEvent(event_id, 1, 0.0)
    probabilities = np.asarray((0.0, 0.98, 0.005, 0.005, 0.01), dtype=np.float32)
    for index in range(3):
        event.frames.append(
            BufferedSample(
                timestamp_s=float(index),
                roi=image.copy(),
                features=_fall_features(),
            )
        )
        if index in reviewed_indices:
            event.results[index] = ReviewResult(
                event_id,
                index,
                probabilities.copy(),
                1.0,
            )
    return event


class TemporalMvpIntegrationTests(unittest.TestCase):
    def test_默认状态机继续使用原聚合结果(self) -> None:
        event = _event()
        expected = TemporalAggregator().compute(event)

        changes = FallStateMachine(Config()).update(event, 0.4)

        self.assertAlmostEqual(event.confidence, expected)
        self.assertEqual(changes, [])
        self.assertEqual(event.state, EventState.SUSPECTED)
        self.assertIsNone(event.temporal_decision)

    def test_正式后端窗口就绪后覆盖事件置信度(self) -> None:
        backend = CallableTemporalBackend(
            lambda _: np.asarray((0.05, 0.95), dtype=np.float32),
            name="formal-temporal-test",
        )
        adapter = EventTemporalAdapter(
            TemporalJudge(backend, TemporalWindowSpec(window_size=3, stride=1))
        )
        event = _event()

        changes = FallStateMachine(Config(), adapter).update(event, 0.4)

        self.assertIn(EventState.PRE_ALARM, changes)
        self.assertAlmostEqual(event.confidence, 0.95)
        self.assertEqual(
            event.temporal_decision,
            {
                "backend_name": "formal-temporal-test",
                "is_fallback": False,
                "fall_probability": 0.95,
                "applied_to_state_machine": True,
            },
        )

    def test_启发式时序高风险也不覆盖原聚合结果(self) -> None:
        adapter = EventTemporalAdapter(
            TemporalJudge(
                HeuristicTemporalBackend(),
                TemporalWindowSpec(window_size=3, stride=1),
            )
        )
        event = _event()
        expected = TemporalAggregator().compute(event)

        changes = FallStateMachine(Config(), adapter).update(event, 0.4)

        self.assertEqual(changes, [])
        self.assertAlmostEqual(event.confidence, expected)
        self.assertIsNotNone(event.temporal_decision)
        assert event.temporal_decision is not None
        self.assertTrue(event.temporal_decision["is_fallback"])
        self.assertFalse(event.temporal_decision["applied_to_state_machine"])
        self.assertGreater(event.temporal_decision["fall_probability"], 0.9)

    def test_乱序复核结果等待连续前缀后再送入窗口(self) -> None:
        calls = 0

        def predictor(_: np.ndarray) -> np.ndarray:
            nonlocal calls
            calls += 1
            return np.asarray((0.6, 0.4), dtype=np.float32)

        adapter = EventTemporalAdapter(
            TemporalJudge(
                CallableTemporalBackend(predictor),
                TemporalWindowSpec(window_size=3, stride=1),
            )
        )
        event = _event(reviewed_indices=(1, 2))

        self.assertIsNone(adapter.evaluate(event))
        self.assertEqual(adapter.processed_samples, 0)
        self.assertEqual(calls, 0)

        event.results[0] = ReviewResult(
            event.event_id,
            0,
            np.asarray((0.0, 0.98, 0.005, 0.005, 0.01), dtype=np.float32),
            1.0,
        )
        decision = adapter.evaluate(event)

        self.assertIsNotNone(decision)
        self.assertEqual(adapter.processed_samples, 3)
        self.assertEqual(calls, 1)

    def test_事件编号变化会重置时序窗口(self) -> None:
        calls = 0

        def predictor(_: np.ndarray) -> np.ndarray:
            nonlocal calls
            calls += 1
            return np.asarray((0.6, 0.4), dtype=np.float32)

        adapter = EventTemporalAdapter(
            TemporalJudge(
                CallableTemporalBackend(predictor),
                TemporalWindowSpec(window_size=3, stride=1),
            )
        )

        self.assertIsNotNone(adapter.evaluate(_event("event-1")))
        self.assertIsNotNone(adapter.evaluate(_event("event-2")))
        self.assertEqual(adapter.processed_samples, 3)
        self.assertEqual(calls, 2)

    def test_重复时间戳被去重而不破坏严格窗口契约(self) -> None:
        calls = 0

        def predictor(_: np.ndarray) -> np.ndarray:
            nonlocal calls
            calls += 1
            return np.asarray((0.6, 0.4), dtype=np.float32)

        adapter = EventTemporalAdapter(
            TemporalJudge(
                CallableTemporalBackend(predictor),
                TemporalWindowSpec(window_size=2, stride=1),
            )
        )
        event = _event()
        event.frames[1].timestamp_s = event.frames[0].timestamp_s

        decision = adapter.evaluate(event)

        self.assertIsNotNone(decision)
        self.assertEqual(adapter.processed_samples, 3)
        self.assertEqual(adapter.judge.window.total_samples, 2)
        self.assertEqual(calls, 1)

    def test_未注入时事件日志不增加时序字段(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            event = _event()
            path = EventLogger(Path(temp_dir), False).finalize(event)
            payload = json.loads(path.read_text(encoding="utf-8"))

        self.assertNotIn("temporal_decision", payload)


if __name__ == "__main__":
    unittest.main()
