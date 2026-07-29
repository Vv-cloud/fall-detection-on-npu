from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fallguard.person_frontend import (
    PERSON_FRONTEND_CONTRACT_VERSION,
    CallablePersonFrontend,
    FrontendBackendAudit,
    FrontendFrame,
    FrontendKind,
    FrontendResult,
    NormalizedBBox,
    NormalizedKeypoint,
    PersonObservation,
    normalize_track_id,
)


def _formal_backend() -> FrontendBackendAudit:
    return FrontendBackendAudit(
        backend_name="unit-test-pose",
        backend_version="1.0.0",
        provider="UnitTestExecutionProvider",
        model_sha256="AB" * 32,
        frontend_kind=FrontendKind.DETECTOR_POSE,
        is_fallback=False,
    )


def _person(track_id: str | int = 1) -> PersonObservation:
    return PersonObservation(
        track_id=track_id,
        bbox=NormalizedBBox(0.1, 0.2, 0.7, 0.9),
        detection_confidence=0.9,
        keypoints=(
            NormalizedKeypoint("nose", 0.4, 0.3, 0.95),
            NormalizedKeypoint("left_hip", 0.35, 0.7, 0.8),
        ),
    )


class PersonFrontendValueTests(unittest.TestCase):
    def test_像素坐标和轨迹号被归一化(self) -> None:
        bbox = NormalizedBBox.from_pixels(
            20,
            10,
            180,
            90,
            frame_width=200,
            frame_height=100,
        )
        point = NormalizedKeypoint.from_pixels(
            "nose",
            100,
            25,
            0.75,
            frame_width=200,
            frame_height=100,
        )

        self.assertEqual(bbox.as_xywh(), (0.1, 0.1, 0.8, 0.8))
        self.assertEqual((point.x, point.y), (0.5, 0.25))
        self.assertEqual(normalize_track_id(7), "7")
        self.assertEqual(normalize_track_id("  person-7  "), "person-7")

    def test_非法人体框被拒绝而不是静默裁剪(self) -> None:
        for values in (
            (-0.1, 0.0, 0.5, 0.5),
            (0.1, 0.1, 0.1, 0.5),
            (0.1, 0.8, 0.5, 0.2),
            (0.1, 0.1, float("nan"), 0.5),
        ):
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    NormalizedBBox(*values)

    def test_非法概率和重复关键点被拒绝(self) -> None:
        with self.assertRaisesRegex(ValueError, r"\[0, 1\]"):
            PersonObservation(
                track_id=1,
                bbox=NormalizedBBox(0.1, 0.1, 0.5, 0.5),
                detection_confidence=1.01,
            )
        with self.assertRaisesRegex(ValueError, "有限数值"):
            NormalizedKeypoint("nose", 0.5, 0.5, float("inf"))
        with self.assertRaisesRegex(ValueError, "重复关键点"):
            PersonObservation(
                track_id=1,
                bbox=NormalizedBBox(0.1, 0.1, 0.5, 0.5),
                detection_confidence=0.8,
                keypoints=(
                    NormalizedKeypoint("nose", 0.5, 0.2, 0.8),
                    NormalizedKeypoint("nose", 0.6, 0.2, 0.7),
                ),
            )

    def test_重复轨迹号在整帧输出中被拒绝(self) -> None:
        with self.assertRaisesRegex(ValueError, "重复 track_id"):
            FrontendResult(
                source_id="camera-1",
                frame_index=0,
                timestamp_s=0.0,
                frame_width=320,
                frame_height=240,
                persons=(_person(1), _person("1")),
                backend=_formal_backend(),
            )

    def test_轨迹号必须机器可读(self) -> None:
        for value in (True, -1, "", "person 1", "人物-1"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    normalize_track_id(value)


class FrontendAuditTests(unittest.TestCase):
    def test_正式前端审计字段完整且哈希转为小写(self) -> None:
        backend = _formal_backend()
        record = backend.as_dict()

        self.assertEqual(
            record["contract_version"],
            PERSON_FRONTEND_CONTRACT_VERSION,
        )
        self.assertEqual(record["frontend_kind"], "detector_pose")
        self.assertFalse(record["is_fallback"])
        self.assertEqual(record["model_sha256"], ("ab" * 32))

    def test_正式模型缺少或使用非法哈希时被拒绝(self) -> None:
        for model_hash in (None, "", "abc", "g" * 64):
            with self.subTest(model_hash=model_hash):
                with self.assertRaisesRegex(ValueError, "model_sha256"):
                    FrontendBackendAudit(
                        backend_name="pose",
                        backend_version="1",
                        provider="provider",
                        model_sha256=model_hash,
                        frontend_kind=FrontendKind.DETECTOR_POSE,
                        is_fallback=False,
                    )

    def test_运动框回退具有机器可区分标识(self) -> None:
        backend = FrontendBackendAudit(
            backend_name="motion-box",
            backend_version="opencv-4",
            provider="OpenCV-MOG2",
            model_sha256=None,
            frontend_kind=FrontendKind.MOTION_BBOX_FALLBACK,
            is_fallback=True,
        )

        self.assertTrue(backend.is_fallback)
        self.assertEqual(
            backend.frontend_kind,
            FrontendKind.MOTION_BBOX_FALLBACK,
        )
        self.assertIsNone(backend.model_sha256)

        with self.assertRaisesRegex(ValueError, "不一致"):
            FrontendBackendAudit(
                backend_name="motion-box",
                backend_version="opencv-4",
                provider="OpenCV-MOG2",
                model_sha256=None,
                frontend_kind=FrontendKind.MOTION_BBOX_FALLBACK,
                is_fallback=False,
            )
        with self.assertRaisesRegex(ValueError, "不得伪造"):
            FrontendBackendAudit(
                backend_name="motion-box",
                backend_version="opencv-4",
                provider="OpenCV-MOG2",
                model_sha256="a" * 64,
                frontend_kind=FrontendKind.MOTION_BBOX_FALLBACK,
                is_fallback=True,
            )


class CallablePersonFrontendTests(unittest.TestCase):
    def test_可调用适配器返回统一输入输出和审计字段(self) -> None:
        captured: list[tuple[str, int, tuple[int, ...]]] = []

        def predictor(frame: FrontendFrame) -> tuple[PersonObservation, ...]:
            captured.append(
                (frame.source_id, frame.frame_index, frame.image.shape)
            )
            return (_person("person-1"),)

        frontend = CallablePersonFrontend(
            predictor,
            backend=_formal_backend(),
        )
        frame = FrontendFrame(
            np.zeros((120, 160, 3), dtype=np.uint8),
            frame_index=5,
            timestamp_s=0.2,
            source_id="camera-1",
        )
        result = frontend.infer(frame)

        self.assertEqual(captured, [("camera-1", 5, (120, 160, 3))])
        self.assertEqual((result.frame_width, result.frame_height), (160, 120))
        self.assertEqual(result.persons[0].track_id, "person-1")
        self.assertFalse(result.is_fallback)
        self.assertEqual(result.backend.model_sha256, "ab" * 32)

    def test_适配器仍拒绝预测器产生的重复轨迹号(self) -> None:
        frontend = CallablePersonFrontend(
            lambda _: (_person(3), _person("3")),
            backend=_formal_backend(),
        )
        frame = FrontendFrame(
            np.zeros((32, 32, 3), dtype=np.uint8),
            frame_index=0,
            timestamp_s=0.0,
        )

        with self.assertRaisesRegex(ValueError, "重复 track_id"):
            frontend.infer(frame)

    def test_输入图像和关闭状态被校验(self) -> None:
        with self.assertRaisesRegex(ValueError, r"BGR uint8"):
            FrontendFrame(
                np.zeros((32, 32), dtype=np.uint8),
                frame_index=0,
                timestamp_s=0.0,
            )

        closed: list[bool] = []
        frontend = CallablePersonFrontend(
            lambda _: (),
            backend=_formal_backend(),
            closer=lambda: closed.append(True),
        )
        frame = FrontendFrame(
            np.zeros((32, 32, 3), dtype=np.uint8),
            frame_index=0,
            timestamp_s=0.0,
        )
        frontend.close()
        frontend.close()

        self.assertEqual(closed, [True])
        with self.assertRaisesRegex(RuntimeError, "已关闭"):
            frontend.infer(frame)


if __name__ == "__main__":
    unittest.main()
