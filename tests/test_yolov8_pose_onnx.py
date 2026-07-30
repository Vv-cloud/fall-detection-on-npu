from __future__ import annotations

import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.yolov8_pose_onnx import (
    INPUT_SIZE,
    POSE_FEATURE_COUNT,
    POSE_PREDICTION_COUNT,
    YoloV8PoseOnnxDetector,
    decode_yolov8_pose,
    letterbox_bgr,
)


def _empty_output(*, transposed: bool = False) -> np.ndarray:
    shape = (
        (1, POSE_PREDICTION_COUNT, POSE_FEATURE_COUNT)
        if transposed
        else (1, POSE_FEATURE_COUNT, POSE_PREDICTION_COUNT)
    )
    return np.zeros(shape, dtype=np.float32)


def _set_prediction(
    output: np.ndarray,
    index: int,
    values: tuple[float, float, float, float, float],
) -> None:
    if output.shape[1] == POSE_FEATURE_COUNT:
        output[0, :5, index] = values
    else:
        output[0, index, :5] = values


@dataclass
class _TensorMeta:
    name: str
    shape: list[Any]


@dataclass
class _ModelMeta:
    custom_metadata_map: dict[str, str]


class _FakeSession:
    def __init__(
        self,
        output: np.ndarray,
        *,
        input_shape: list[Any] | None = None,
        output_shape: list[Any] | None = None,
        custom_metadata: dict[str, str] | None = None,
    ) -> None:
        self.output = output
        self.input_shape = input_shape or [1, 3, INPUT_SIZE, INPUT_SIZE]
        self.output_shape = output_shape or list(output.shape)
        self.custom_metadata = custom_metadata
        self.calls: list[tuple[list[str], dict[str, np.ndarray]]] = []

    def get_inputs(self) -> list[_TensorMeta]:
        return [_TensorMeta("images", self.input_shape)]

    def get_outputs(self) -> list[_TensorMeta]:
        return [_TensorMeta("output0", self.output_shape)]

    def get_providers(self) -> list[str]:
        return ["FakeExecutionProvider"]

    def get_modelmeta(self) -> _ModelMeta:
        if self.custom_metadata is None:
            raise RuntimeError("测试会话未提供模型元数据")
        return _ModelMeta(self.custom_metadata)

    def run(
        self,
        output_names: list[str],
        feed: dict[str, np.ndarray],
    ) -> list[np.ndarray]:
        self.calls.append((output_names, feed))
        return [self.output]


class LetterboxTests(unittest.TestCase):
    def test_宽图居中填充并转换为RGB_NCHW(self) -> None:
        image = np.full((100, 200, 3), (10, 20, 30), dtype=np.uint8)

        tensor, info = letterbox_bgr(image)

        self.assertEqual(tensor.shape, (1, 3, 640, 640))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertTrue(tensor.flags.c_contiguous)
        self.assertEqual(
            (
                info.resized_width,
                info.resized_height,
                info.pad_left,
                info.pad_top,
            ),
            (640, 320, 0, 160),
        )
        np.testing.assert_allclose(
            tensor[0, :, 320, 320],
            np.array([30, 20, 10], dtype=np.float32) / 255.0,
        )
        np.testing.assert_allclose(
            tensor[0, :, 0, 0],
            np.full(3, 114, dtype=np.float32) / 255.0,
        )

    def test_非法图像被拒绝(self) -> None:
        invalid_images = (
            np.zeros((10, 10), dtype=np.uint8),
            np.zeros((10, 10, 4), dtype=np.uint8),
            np.zeros((10, 10, 3), dtype=np.float32),
            np.zeros((0, 10, 3), dtype=np.uint8),
        )
        for image in invalid_images:
            with self.subTest(shape=image.shape, dtype=image.dtype):
                with self.assertRaisesRegex(ValueError, "BGR uint8"):
                    letterbox_bgr(image)


class PoseDecodeTests(unittest.TestCase):
    def setUp(self) -> None:
        _, self.info = letterbox_bgr(
            np.zeros((100, 200, 3), dtype=np.uint8)
        )

    def test_还原坐标执行NMS并保持确定性排序(self) -> None:
        output = _empty_output()
        # 原图框 (20, 10, 180, 90)，映射后中心 (320, 320)、宽高 (512, 256)。
        _set_prediction(output, 7, (320, 320, 512, 256, 0.95))
        _set_prediction(output, 9, (323, 320, 512, 256, 0.80))
        # 与主框不重叠的左上角小框。
        _set_prediction(output, 11, (32, 192, 64, 64, 0.80))

        detections = decode_yolov8_pose(
            output,
            self.info,
            score_threshold=0.5,
            iou_threshold=0.5,
        )

        self.assertEqual(len(detections), 2)
        np.testing.assert_allclose(
            detections[0].xyxy,
            (20.0, 10.0, 180.0, 90.0),
        )
        np.testing.assert_allclose(
            detections[1].xyxy,
            (0.0, 0.0, 20.0, 20.0),
        )
        self.assertAlmostEqual(detections[0].confidence, 0.95, places=6)
        self.assertAlmostEqual(detections[1].confidence, 0.80, places=6)

    def test_支持转置输出并裁剪越界框(self) -> None:
        output = _empty_output(transposed=True)
        # 映射回原图后为 (-10, -10, 210, 110)，应裁剪到完整图像。
        _set_prediction(output, 3, (320, 320, 704, 384, 0.9))

        detections = decode_yolov8_pose(
            output,
            self.info,
            score_threshold=0.5,
        )

        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0].xyxy, (0.0, 0.0, 200.0, 100.0))

    def test_同分框按坐标稳定排序(self) -> None:
        output = _empty_output()
        _set_prediction(output, 100, (480, 320, 64, 64, 0.8))
        _set_prediction(output, 10, (160, 320, 64, 64, 0.8))

        detections = decode_yolov8_pose(
            output,
            self.info,
            score_threshold=0.5,
        )

        self.assertEqual(len(detections), 2)
        self.assertLess(detections[0].x1, detections[1].x1)

    def test_完全落在原图外的框被丢弃(self) -> None:
        output = _empty_output()
        _set_prediction(output, 0, (-100, -100, 20, 20, 0.9))

        detections = decode_yolov8_pose(
            output,
            self.info,
            score_threshold=0.5,
        )

        self.assertEqual(detections, ())

    def test_非有限输出非法分数和退化框被拒绝(self) -> None:
        cases: list[tuple[np.ndarray, str]] = []
        non_finite = _empty_output()
        non_finite[0, 0, 0] = np.nan
        cases.append((non_finite, "NaN"))
        invalid_score = _empty_output()
        invalid_score[0, 4, 0] = 1.01
        cases.append((invalid_score, r"\[0, 1\]"))
        degenerate = _empty_output()
        _set_prediction(degenerate, 0, (320, 320, -10, 50, 0.9))
        cases.append((degenerate, "宽和高"))

        for output, pattern in cases:
            with self.subTest(pattern=pattern):
                with self.assertRaisesRegex(ValueError, pattern):
                    decode_yolov8_pose(
                        output,
                        self.info,
                        score_threshold=0.5,
                    )

    def test_错误输出形状被拒绝(self) -> None:
        with self.assertRaisesRegex(ValueError, "输出形状"):
            decode_yolov8_pose(
                np.zeros((1, 57, 8400), dtype=np.float32),
                self.info,
            )

    def test_可选解析十七个关键点并裁剪坐标(self) -> None:
        output = _empty_output()
        _set_prediction(output, 0, (320, 320, 64, 64, 0.9))
        for keypoint_index in range(17):
            offset = 5 + keypoint_index * 3
            output[0, offset : offset + 3, 0] = (
                -10.0 if keypoint_index == 0 else 320.0,
                700.0 if keypoint_index == 0 else 320.0,
                0.75,
            )

        detections = decode_yolov8_pose(
            output,
            self.info,
            score_threshold=0.5,
            include_keypoints=True,
        )

        self.assertEqual(len(detections[0].keypoints), 17)
        first = detections[0].keypoints[0]
        self.assertEqual((first.x, first.y), (0.0, 100.0))
        self.assertEqual(first.confidence, 0.75)


class DetectorSessionTests(unittest.TestCase):
    def test_推理器校验固定形状并向会话传入标准张量(self) -> None:
        output = _empty_output()
        _set_prediction(output, 0, (320, 320, 64, 64, 0.9))
        session = _FakeSession(output)
        detector = YoloV8PoseOnnxDetector(
            session=session,
            confidence_threshold=0.5,
        )

        detections = detector.detect(
            np.zeros((100, 200, 3), dtype=np.uint8)
        )

        self.assertEqual(len(detections), 1)
        self.assertEqual(detector.providers, ("FakeExecutionProvider",))
        self.assertIsNone(detector.model_sha256)
        self.assertEqual(detector.model_metadata["input_size"], 640)
        self.assertEqual(
            detector.runtime_metadata["providers"],
            ["FakeExecutionProvider"],
        )
        self.assertEqual(session.calls[0][0], ["output0"])
        feed = session.calls[0][1]
        self.assertEqual(tuple(feed), ("images",))
        self.assertEqual(feed["images"].shape, (1, 3, 640, 640))

    def test_安全读取Ultralytics模型元数据并给出opset线索(self) -> None:
        session = _FakeSession(
            _empty_output(),
            custom_metadata={
                "version": "8.4.102",
                "task": "pose",
                "license": "AGPL-3.0",
                "stride": "32",
                "imgsz": "[640, 640]",
                "kpt_shape": "[17, 3]",
                "names": "{0: 'person'}",
                "args": "{'opset': 19, 'dynamic': False}",
                "untrusted": "__import__('os').system('echo unsafe')",
            },
        )
        detector = YoloV8PoseOnnxDetector(session=session)

        metadata = detector.model_metadata

        self.assertEqual(
            metadata["detector_name"],
            "ultralytics-yolov8-pose-onnx",
        )
        self.assertEqual(metadata["version"], "8.4.102")
        self.assertEqual(metadata["task"], "pose")
        self.assertEqual(metadata["license"], "AGPL-3.0")
        self.assertEqual(metadata["stride"], 32)
        self.assertEqual(metadata["imgsz"], [640, 640])
        self.assertEqual(metadata["kpt_shape"], [17, 3])
        self.assertEqual(metadata["names"], {"0": "person"})
        self.assertEqual(metadata["opset_hint"], 19)
        self.assertEqual(
            metadata["custom_metadata"]["untrusted"],
            "__import__('os').system('echo unsafe')",
        )

    def test_zero_detection_uses_lower_fallback_without_second_inference(self) -> None:
        output = _empty_output()
        _set_prediction(output, 0, (320, 320, 64, 64, 0.08))
        session = _FakeSession(output)
        detector = YoloV8PoseOnnxDetector(
            session=session,
            confidence_threshold=0.25,
            fallback_confidence_threshold=0.05,
        )

        detections = detector.detect(
            np.zeros((100, 200, 3), dtype=np.uint8)
        )

        self.assertEqual(len(detections), 1)
        self.assertAlmostEqual(detections[0].confidence, 0.08, places=6)
        self.assertEqual(len(session.calls), 1)

    def test_fallback_threshold_must_be_lower_than_primary(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be lower"):
            YoloV8PoseOnnxDetector(
                session=_FakeSession(_empty_output()),
                confidence_threshold=0.25,
                fallback_confidence_threshold=0.25,
            )

    def test_动态输出元数据可由实际输出继续严格校验(self) -> None:
        session = _FakeSession(
            _empty_output(transposed=True),
            output_shape=[1, "anchors", 56],
        )
        detector = YoloV8PoseOnnxDetector(session=session)

        self.assertEqual(
            detector.infer(np.zeros((32, 32, 3), dtype=np.uint8)),
            (),
        )

    def test_非固定输入和错误静态输出元数据被拒绝(self) -> None:
        invalid_input = _FakeSession(
            _empty_output(),
            input_shape=[1, 3, "height", "width"],
        )
        with self.assertRaisesRegex(ValueError, "输入形状"):
            YoloV8PoseOnnxDetector(session=invalid_input)

        invalid_output = _FakeSession(
            _empty_output(),
            output_shape=[1, 57, 8400],
        )
        with self.assertRaisesRegex(ValueError, "输出形状"):
            YoloV8PoseOnnxDetector(session=invalid_output)

        with self.assertRaisesRegex(ValueError, "input_size"):
            YoloV8PoseOnnxDetector(
                session=_FakeSession(_empty_output()),
                input_size=320,
            )


if __name__ == "__main__":
    unittest.main()
