"""YOLOv8 Pose ONNX 的固定输入人体检测后端。

本模块只依赖 NumPy、OpenCV 和 ONNX Runtime。它面向固定导出的
``[1, 3, 640, 640]`` 输入模型，并支持 YOLOv8 Pose 常见的
``[1, 56, 8400]`` 与 ``[1, 8400, 56]`` 输出排列。当前流水线只消费人体
边界框；关键点解析保留为可选能力，避免 bbox 数据准备与姿态业务强耦合。
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import onnxruntime as ort


INPUT_SIZE = 640
POSE_FEATURE_COUNT = 56
POSE_PREDICTION_COUNT = 8400
POSE_KEYPOINT_COUNT = 17
DEFAULT_SCORE_THRESHOLD = 0.25
DEFAULT_IOU_THRESHOLD = 0.45
DEFAULT_MAX_DETECTIONS = 100


def _finite_number(value: Any, field_name: str) -> float:
    """把数值转为有限浮点数，并拒绝布尔值和非有限值。"""

    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{field_name} 必须是有限数值")
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} 必须是有限数值") from exc
    if not math.isfinite(normalized):
        raise ValueError(f"{field_name} 必须是有限数值")
    return normalized


def _probability(value: Any, field_name: str) -> float:
    normalized = _finite_number(value, field_name)
    if not 0.0 <= normalized <= 1.0:
        raise ValueError(f"{field_name} 必须位于 [0, 1]")
    return normalized


def _positive_integer(value: Any, field_name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (int, np.integer),
    ):
        raise ValueError(f"{field_name} 必须是正整数")
    normalized = int(value)
    if normalized <= 0:
        raise ValueError(f"{field_name} 必须是正整数")
    return normalized


@dataclass(frozen=True, slots=True)
class LetterboxInfo:
    """一次 letterbox 变换的可逆几何信息。"""

    source_width: int
    source_height: int
    resized_width: int
    resized_height: int
    pad_left: int
    pad_top: int
    scale_x: float
    scale_y: float

    def __post_init__(self) -> None:
        for name in (
            "source_width",
            "source_height",
            "resized_width",
            "resized_height",
        ):
            _positive_integer(getattr(self, name), name)
        if self.resized_width > INPUT_SIZE or self.resized_height > INPUT_SIZE:
            raise ValueError("letterbox 缩放尺寸不能超过模型输入尺寸")
        if (
            isinstance(self.pad_left, (bool, np.bool_))
            or isinstance(self.pad_top, (bool, np.bool_))
            or not isinstance(self.pad_left, (int, np.integer))
            or not isinstance(self.pad_top, (int, np.integer))
            or self.pad_left < 0
            or self.pad_top < 0
        ):
            raise ValueError("letterbox 填充量必须是非负整数")
        if self.pad_left + self.resized_width > INPUT_SIZE:
            raise ValueError("letterbox 水平几何信息越界")
        if self.pad_top + self.resized_height > INPUT_SIZE:
            raise ValueError("letterbox 垂直几何信息越界")
        if _finite_number(self.scale_x, "scale_x") <= 0.0:
            raise ValueError("scale_x 必须大于 0")
        if _finite_number(self.scale_y, "scale_y") <= 0.0:
            raise ValueError("scale_y 必须大于 0")


@dataclass(frozen=True, slots=True)
class PoseKeypoint:
    """映射回原图的单个关键点，坐标单位为像素。"""

    x: float
    y: float
    confidence: float

    def __post_init__(self) -> None:
        x = _finite_number(self.x, "keypoint.x")
        y = _finite_number(self.y, "keypoint.y")
        confidence = _probability(self.confidence, "keypoint.confidence")
        if x < 0.0 or y < 0.0:
            raise ValueError("关键点像素坐标不能小于 0")
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "confidence", confidence)


@dataclass(frozen=True, slots=True)
class PersonDetection:
    """单个人体检测结果，边界框使用原图像素 ``xyxy`` 坐标。"""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    keypoints: tuple[PoseKeypoint, ...] = ()

    def __post_init__(self) -> None:
        coordinates = tuple(
            _finite_number(value, field_name)
            for value, field_name in (
                (self.x1, "bbox.x1"),
                (self.y1, "bbox.y1"),
                (self.x2, "bbox.x2"),
                (self.y2, "bbox.y2"),
            )
        )
        if coordinates[0] < 0.0 or coordinates[1] < 0.0:
            raise ValueError("人体框像素坐标不能小于 0")
        if coordinates[0] >= coordinates[2] or coordinates[1] >= coordinates[3]:
            raise ValueError("人体框必须满足 x1 < x2 且 y1 < y2")
        confidence = _probability(self.confidence, "confidence")
        keypoints = tuple(self.keypoints)
        if any(not isinstance(point, PoseKeypoint) for point in keypoints):
            raise TypeError("keypoints 必须全部是 PoseKeypoint")
        if keypoints and len(keypoints) != POSE_KEYPOINT_COUNT:
            raise ValueError(f"关键点数量必须是 {POSE_KEYPOINT_COUNT}")
        for field_name, value in zip(
            ("x1", "y1", "x2", "y2"),
            coordinates,
            strict=True,
        ):
            object.__setattr__(self, field_name, value)
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "keypoints", keypoints)

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        """返回便于写入检测清单的 ``(x1, y1, x2, y2)``。"""

        return self.x1, self.y1, self.x2, self.y2


def letterbox_bgr(image: np.ndarray) -> tuple[np.ndarray, LetterboxInfo]:
    """把 BGR ``uint8`` 原图按比例缩放并居中填充到 640×640。

    返回的张量采用模型所需的 RGB、NCHW、``float32`` 和 ``[0, 1]`` 范围。
    几何信息记录实际取整后的横纵缩放率，确保坐标能精确映射回原图。
    """

    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or image.shape[0] <= 0
        or image.shape[1] <= 0
    ):
        raise ValueError("输入图像必须是非空 H×W×3 BGR uint8 数组")

    source_height, source_width = image.shape[:2]
    ratio = min(INPUT_SIZE / source_width, INPUT_SIZE / source_height)
    resized_width = max(1, min(INPUT_SIZE, int(round(source_width * ratio))))
    resized_height = max(1, min(INPUT_SIZE, int(round(source_height * ratio))))
    resized = cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=cv2.INTER_LINEAR,
    )

    horizontal_padding = INPUT_SIZE - resized_width
    vertical_padding = INPUT_SIZE - resized_height
    pad_left = horizontal_padding // 2
    pad_right = horizontal_padding - pad_left
    pad_top = vertical_padding // 2
    pad_bottom = vertical_padding - pad_top
    padded = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    if padded.shape != (INPUT_SIZE, INPUT_SIZE, 3):
        raise RuntimeError(f"letterbox 产生了异常尺寸：{padded.shape}")

    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = np.ascontiguousarray(
        rgb.transpose(2, 0, 1)[np.newaxis],
        dtype=np.float32,
    )
    tensor /= np.float32(255.0)
    info = LetterboxInfo(
        source_width=source_width,
        source_height=source_height,
        resized_width=resized_width,
        resized_height=resized_height,
        pad_left=pad_left,
        pad_top=pad_top,
        scale_x=resized_width / source_width,
        scale_y=resized_height / source_height,
    )
    return tensor, info


def _prediction_matrix(output: np.ndarray) -> np.ndarray:
    """把两种受支持的输出排列统一为 ``[8400, 56]``。"""

    array = np.asarray(output)
    if array.shape == (1, POSE_FEATURE_COUNT, POSE_PREDICTION_COUNT):
        matrix = array[0].T
    elif array.shape == (1, POSE_PREDICTION_COUNT, POSE_FEATURE_COUNT):
        matrix = array[0]
    else:
        raise ValueError(
            "YOLOv8 Pose 输出形状必须是 "
            f"[1, {POSE_FEATURE_COUNT}, {POSE_PREDICTION_COUNT}] 或 "
            f"[1, {POSE_PREDICTION_COUNT}, {POSE_FEATURE_COUNT}]，"
            f"实际为 {array.shape}"
        )
    if (
        not np.issubdtype(matrix.dtype, np.number)
        or np.issubdtype(matrix.dtype, np.bool_)
    ):
        raise ValueError("YOLOv8 Pose 输出必须是数值数组")
    matrix = np.asarray(matrix, dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError("YOLOv8 Pose 输出包含 NaN 或无穷值")
    scores = matrix[:, 4]
    if np.any(scores < 0.0) or np.any(scores > 1.0):
        raise ValueError("YOLOv8 Pose 人体置信度必须位于 [0, 1]")
    return matrix


def _restore_xyxy(
    raw_xywh: np.ndarray,
    info: LetterboxInfo,
) -> tuple[float, float, float, float] | None:
    """把模型输入坐标的 ``xywh`` 框还原并裁剪到原图范围。"""

    center_x, center_y, width, height = (
        float(value) for value in raw_xywh
    )
    if width <= 0.0 or height <= 0.0:
        raise ValueError("高置信度人体框的宽和高必须大于 0")

    input_x1 = center_x - width * 0.5
    input_y1 = center_y - height * 0.5
    input_x2 = center_x + width * 0.5
    input_y2 = center_y + height * 0.5
    x1 = (input_x1 - info.pad_left) / info.scale_x
    y1 = (input_y1 - info.pad_top) / info.scale_y
    x2 = (input_x2 - info.pad_left) / info.scale_x
    y2 = (input_y2 - info.pad_top) / info.scale_y

    x1 = min(float(info.source_width), max(0.0, x1))
    y1 = min(float(info.source_height), max(0.0, y1))
    x2 = min(float(info.source_width), max(0.0, x2))
    y2 = min(float(info.source_height), max(0.0, y2))
    if x1 >= x2 or y1 >= y2:
        return None
    return x1, y1, x2, y2


def _iou_against(
    box: tuple[float, float, float, float],
    boxes: Sequence[tuple[float, float, float, float]],
) -> np.ndarray:
    """计算一个框与若干框的 IoU。"""

    if not boxes:
        return np.empty((0,), dtype=np.float64)
    other = np.asarray(boxes, dtype=np.float64)
    intersection_x1 = np.maximum(box[0], other[:, 0])
    intersection_y1 = np.maximum(box[1], other[:, 1])
    intersection_x2 = np.minimum(box[2], other[:, 2])
    intersection_y2 = np.minimum(box[3], other[:, 3])
    intersection_width = np.maximum(0.0, intersection_x2 - intersection_x1)
    intersection_height = np.maximum(0.0, intersection_y2 - intersection_y1)
    intersection = intersection_width * intersection_height
    box_area = (box[2] - box[0]) * (box[3] - box[1])
    other_area = (other[:, 2] - other[:, 0]) * (
        other[:, 3] - other[:, 1]
    )
    union = box_area + other_area - intersection
    return np.divide(
        intersection,
        union,
        out=np.zeros_like(intersection),
        where=union > 0.0,
    )


def _decode_keypoints(
    raw_prediction: np.ndarray,
    info: LetterboxInfo,
) -> tuple[PoseKeypoint, ...]:
    keypoint_values = raw_prediction[5:]
    if keypoint_values.size != POSE_KEYPOINT_COUNT * 3:
        raise ValueError("YOLOv8 Pose 关键点特征数量异常")
    points: list[PoseKeypoint] = []
    for index in range(POSE_KEYPOINT_COUNT):
        input_x, input_y, raw_confidence = keypoint_values[
            index * 3 : index * 3 + 3
        ]
        confidence = _probability(
            raw_confidence,
            f"keypoint[{index}].confidence",
        )
        x = (float(input_x) - info.pad_left) / info.scale_x
        y = (float(input_y) - info.pad_top) / info.scale_y
        points.append(
            PoseKeypoint(
                x=min(float(info.source_width), max(0.0, x)),
                y=min(float(info.source_height), max(0.0, y)),
                confidence=confidence,
            )
        )
    return tuple(points)


def decode_yolov8_pose(
    output: np.ndarray,
    info: LetterboxInfo,
    *,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    max_detections: int = DEFAULT_MAX_DETECTIONS,
    include_keypoints: bool = False,
) -> tuple[PersonDetection, ...]:
    """解析、还原并 NMS 筛选 YOLOv8 Pose 人体结果。

    排序键依次为置信度降序、框坐标升序和原始预测序号，因此相同输入在不同
    平台上仍可得到稳定顺序。落在图像外的框会被裁剪；裁剪后没有有效面积的
    框会被丢弃，绝不会向下游泄漏越界或退化坐标。
    """

    if not isinstance(info, LetterboxInfo):
        raise TypeError("info 必须是 LetterboxInfo")
    score_threshold = _probability(score_threshold, "score_threshold")
    iou_threshold = _probability(iou_threshold, "iou_threshold")
    max_detections = _positive_integer(max_detections, "max_detections")
    if not isinstance(include_keypoints, (bool, np.bool_)):
        raise ValueError("include_keypoints 必须是布尔值")

    matrix = _prediction_matrix(output)
    candidate_indexes = np.flatnonzero(matrix[:, 4] >= score_threshold)
    candidates: list[
        tuple[
            float,
            tuple[float, float, float, float],
            int,
        ]
    ] = []
    for prediction_index in candidate_indexes.tolist():
        box = _restore_xyxy(matrix[prediction_index, :4], info)
        if box is None:
            continue
        candidates.append(
            (
                float(matrix[prediction_index, 4]),
                box,
                prediction_index,
            )
        )

    candidates.sort(
        key=lambda item: (
            -item[0],
            item[1][0],
            item[1][1],
            item[1][2],
            item[1][3],
            item[2],
        )
    )
    kept: list[
        tuple[
            float,
            tuple[float, float, float, float],
            int,
        ]
    ] = []
    remaining = candidates
    while remaining and len(kept) < max_detections:
        current = remaining[0]
        kept.append(current)
        if len(remaining) == 1:
            break
        overlaps = _iou_against(
            current[1],
            [candidate[1] for candidate in remaining[1:]],
        )
        remaining = [
            candidate
            for candidate, overlap in zip(
                remaining[1:],
                overlaps,
                strict=True,
            )
            if overlap <= iou_threshold
        ]

    detections: list[PersonDetection] = []
    for confidence, box, prediction_index in kept:
        keypoints = (
            _decode_keypoints(matrix[prediction_index], info)
            if include_keypoints
            else ()
        )
        detections.append(
            PersonDetection(
                x1=box[0],
                y1=box[1],
                x2=box[2],
                y2=box[3],
                confidence=confidence,
                keypoints=keypoints,
            )
        )
    return tuple(detections)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _static_shape(shape: Sequence[Any]) -> tuple[int, ...] | None:
    """返回完全静态的形状；动态维度交给实际推理结果继续校验。"""

    dimensions: list[int] = []
    for dimension in shape:
        if isinstance(dimension, (bool, np.bool_)) or not isinstance(
            dimension,
            (int, np.integer),
        ):
            return None
        dimensions.append(int(dimension))
    return tuple(dimensions)


def _safe_custom_metadata(session: Any) -> dict[str, str]:
    """容错读取 ONNX custom metadata，不信任也不执行其中的文本。"""

    get_modelmeta = getattr(session, "get_modelmeta", None)
    if not callable(get_modelmeta):
        return {}
    try:
        modelmeta = get_modelmeta()
        metadata = getattr(modelmeta, "custom_metadata_map", {})
    except Exception:
        return {}
    if not isinstance(metadata, Mapping):
        return {}

    normalized: dict[str, str] = {}
    for raw_key, raw_value in metadata.items():
        if not isinstance(raw_key, str) or not isinstance(raw_value, str):
            continue
        key = raw_key.strip()
        if not key or len(key) > 128:
            continue
        # 元数据来自模型文件，设置长度上限可避免异常模型污染审计报告。
        normalized[key] = raw_value[:65536]
    return dict(sorted(normalized.items()))


def _json_compatible_metadata_value(value: str | None) -> Any:
    """安全解析 Ultralytics 写入的标量、列表或字典文本。"""

    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return ""
    if len(stripped) > 65536:
        return stripped
    parsed: Any
    try:
        parsed = json.loads(stripped)
    except (json.JSONDecodeError, TypeError):
        try:
            # Ultralytics 常把 Python 列表/字典的 repr 写入 ONNX 元数据。
            # literal_eval 只解析字面量，不会执行函数、导入或任意代码。
            parsed = ast.literal_eval(stripped)
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            return stripped
    return _normalize_json_value(parsed)


def _normalize_json_value(value: Any, *, depth: int = 0) -> Any:
    if depth > 16:
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [
            _normalize_json_value(item, depth=depth + 1)
            for item in value
        ]
    if isinstance(value, Mapping):
        return {
            str(key): _normalize_json_value(item, depth=depth + 1)
            for key, item in value.items()
        }
    return str(value)


class YoloV8PoseOnnxDetector:
    """固定 640 输入的 YOLOv8 Pose ONNX Runtime 人体检测器。"""

    def __init__(
        self,
        model_path: str | Path | None = None,
        confidence_threshold: float = DEFAULT_SCORE_THRESHOLD,
        fallback_confidence_threshold: float | None = None,
        nms_iou_threshold: float = DEFAULT_IOU_THRESHOLD,
        provider: str = "CPUExecutionProvider",
        input_size: int = INPUT_SIZE,
        *,
        max_detections: int = DEFAULT_MAX_DETECTIONS,
        include_keypoints: bool = False,
        session_options: ort.SessionOptions | None = None,
        session: Any | None = None,
    ) -> None:
        if (
            isinstance(input_size, (bool, np.bool_))
            or not isinstance(input_size, (int, np.integer))
            or int(input_size) != INPUT_SIZE
        ):
            raise ValueError(f"input_size 固定为 {INPUT_SIZE}")
        if not isinstance(provider, str) or not provider.strip():
            raise ValueError("provider 必须是非空字符串")
        self.input_size = INPUT_SIZE
        self.confidence_threshold = _probability(
            confidence_threshold,
            "confidence_threshold",
        )
        self.fallback_confidence_threshold = (
            None
            if fallback_confidence_threshold is None
            else _probability(
                fallback_confidence_threshold,
                "fallback_confidence_threshold",
            )
        )
        if (
            self.fallback_confidence_threshold is not None
            and self.fallback_confidence_threshold >= self.confidence_threshold
        ):
            raise ValueError(
                "fallback_confidence_threshold must be lower than confidence_threshold"
            )
        self.nms_iou_threshold = _probability(
            nms_iou_threshold,
            "nms_iou_threshold",
        )
        # 保留内部常用短名称，便于纯解码函数与后端使用同一套参数。
        self.score_threshold = self.confidence_threshold
        self.iou_threshold = self.nms_iou_threshold
        self.max_detections = _positive_integer(
            max_detections,
            "max_detections",
        )
        if not isinstance(include_keypoints, (bool, np.bool_)):
            raise ValueError("include_keypoints 必须是布尔值")
        self.include_keypoints = bool(include_keypoints)

        resolved_model: Path | None = None
        if model_path is not None:
            resolved_model = Path(model_path).expanduser().resolve()
            if not resolved_model.is_file():
                raise FileNotFoundError(f"ONNX 模型不存在：{resolved_model}")

        if session is None:
            if resolved_model is None:
                raise ValueError("未注入 session 时必须提供 model_path")
            session = ort.InferenceSession(
                str(resolved_model),
                sess_options=session_options,
                providers=[provider.strip()],
            )
        elif session_options is not None:
            raise ValueError("注入 session 时不得再传 session_options")

        inputs = tuple(session.get_inputs())
        outputs = tuple(session.get_outputs())
        if len(inputs) != 1:
            raise ValueError(f"模型必须只有一个输入，实际为 {len(inputs)}")
        if not outputs:
            raise ValueError("模型必须至少有一个输出")
        input_shape = _static_shape(inputs[0].shape)
        if input_shape != (1, 3, INPUT_SIZE, INPUT_SIZE):
            raise ValueError(
                "模型输入形状必须固定为 "
                f"[1, 3, {INPUT_SIZE}, {INPUT_SIZE}]，实际为 "
                f"{inputs[0].shape}"
            )
        output_shape = _static_shape(outputs[0].shape)
        supported_output_shapes = {
            (1, POSE_FEATURE_COUNT, POSE_PREDICTION_COUNT),
            (1, POSE_PREDICTION_COUNT, POSE_FEATURE_COUNT),
        }
        if (
            output_shape is not None
            and output_shape not in supported_output_shapes
        ):
            raise ValueError(f"模型输出形状不受支持：{outputs[0].shape}")

        self._session = session
        self._input_name = str(inputs[0].name)
        self._output_name = str(outputs[0].name)
        self._input_shape = tuple(inputs[0].shape)
        self._output_shape = tuple(outputs[0].shape)
        self._custom_metadata = _safe_custom_metadata(session)
        self.model_path = resolved_model
        self.model_sha256 = (
            _sha256_file(resolved_model) if resolved_model is not None else None
        )

    @property
    def providers(self) -> tuple[str, ...]:
        """返回 ONNX Runtime 实际启用的执行 Provider。"""

        return tuple(str(provider) for provider in self._session.get_providers())

    @property
    def model_metadata(self) -> dict[str, Any]:
        """返回可直接写入 JSON 审计记录的模型元数据副本。"""

        custom = self._custom_metadata
        exported_arguments = _json_compatible_metadata_value(
            custom.get("args")
        )
        opset_hint = next(
            (
                _json_compatible_metadata_value(custom[key])
                for key in ("opset", "opset_version", "onnx_opset")
                if key in custom
            ),
            None,
        )
        if (
            opset_hint is None
            and isinstance(exported_arguments, Mapping)
            and "opset" in exported_arguments
        ):
            opset_hint = exported_arguments["opset"]
        model_stem = (
            self.model_path.stem.casefold()
            if self.model_path is not None
            else "yolov8-pose"
        )
        return {
            "detector_name": f"ultralytics-{model_stem}-onnx",
            "architecture": "YOLOv8 Pose",
            "version": custom.get("version"),
            "task": custom.get("task"),
            "license": custom.get("license"),
            "stride": _json_compatible_metadata_value(custom.get("stride")),
            "imgsz": _json_compatible_metadata_value(custom.get("imgsz")),
            "kpt_shape": _json_compatible_metadata_value(
                custom.get("kpt_shape")
            ),
            "names": _json_compatible_metadata_value(custom.get("names")),
            "opset_hint": opset_hint,
            "model_path": (
                str(self.model_path) if self.model_path is not None else None
            ),
            "model_sha256": self.model_sha256,
            "input_shape": list(self._input_shape),
            "output_shape": list(self._output_shape),
            "input_size": self.input_size,
            "custom_metadata": dict(custom),
        }

    @property
    def runtime_metadata(self) -> dict[str, Any]:
        """返回可直接写入 JSON 审计记录的运行时元数据副本。"""

        return {
            "runtime": "onnxruntime",
            "runtime_version": ort.__version__,
            "providers": list(self.providers),
        }

    def detect(self, frame_bgr: np.ndarray) -> tuple[PersonDetection, ...]:
        """对一张 BGR 图像执行人体检测，并返回原图像素坐标结果。"""

        tensor, info = letterbox_bgr(frame_bgr)
        outputs = self._session.run(
            [self._output_name],
            {self._input_name: tensor},
        )
        if not isinstance(outputs, (list, tuple)) or len(outputs) != 1:
            raise RuntimeError("ONNX Runtime 未返回预期的单个 Pose 输出")
        detections = decode_yolov8_pose(
            outputs[0],
            info,
            score_threshold=self.score_threshold,
            iou_threshold=self.iou_threshold,
            max_detections=self.max_detections,
            include_keypoints=self.include_keypoints,
        )
        if detections or self.fallback_confidence_threshold is None:
            return detections
        return decode_yolov8_pose(
            outputs[0],
            info,
            score_threshold=self.fallback_confidence_threshold,
            iou_threshold=self.iou_threshold,
            max_detections=self.max_detections,
            include_keypoints=self.include_keypoints,
        )

    def infer(self, image: np.ndarray) -> tuple[PersonDetection, ...]:
        """兼容推理命名的别名；新代码优先调用 :meth:`detect`。"""

        return self.detect(image)


__all__ = [
    "DEFAULT_IOU_THRESHOLD",
    "DEFAULT_MAX_DETECTIONS",
    "DEFAULT_SCORE_THRESHOLD",
    "INPUT_SIZE",
    "LetterboxInfo",
    "POSE_FEATURE_COUNT",
    "POSE_KEYPOINT_COUNT",
    "POSE_PREDICTION_COUNT",
    "PersonDetection",
    "PoseKeypoint",
    "YoloV8PoseOnnxDetector",
    "decode_yolov8_pose",
    "letterbox_bgr",
]
