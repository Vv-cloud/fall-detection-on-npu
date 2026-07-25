"""真实人体检测/姿态前端的版本化稳定契约。

该模块只定义前端边界，不绑定 YOLO、MediaPipe、ONNX Runtime 或具体 NPU
SDK。正式人体模型与运动框演示回退在审计元数据中使用不同的
``frontend_kind``，并由 ``is_fallback`` 一致性约束，防止回退结果被误记为
正式模型结果。

所有人体框和关键点均使用相对整帧宽高的归一化坐标。正式模型还必须携带
源模型 SHA-256；没有模型文件的运动框回退必须把该字段设为 ``None``。
"""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from enum import Enum
from numbers import Integral
from typing import Any

import numpy as np


PERSON_FRONTEND_CONTRACT_VERSION = "fallguard-person-frontend-v1"
_SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")
_TRACK_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")


class FrontendKind(str, Enum):
    """前端来源类型；值会原样写入评测审计记录。"""

    DETECTOR_POSE = "detector_pose"
    MOTION_BBOX_FALLBACK = "motion_bbox_fallback"


def _finite_float(value: Any, field_name: str) -> float:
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
    normalized = _finite_float(value, field_name)
    if not 0.0 <= normalized <= 1.0:
        raise ValueError(f"{field_name} 必须位于 [0, 1]")
    return normalized


def _nonempty_text(value: Any, field_name: str, *, max_length: int = 256) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} 必须是字符串")
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} 不能为空")
    if len(normalized) > max_length:
        raise ValueError(f"{field_name} 长度不能超过 {max_length}")
    if any(ord(character) < 32 for character in normalized):
        raise ValueError(f"{field_name} 不能包含控制字符")
    return normalized


def normalize_track_id(value: str | int) -> str:
    """把整数或机器可读字符串轨迹号归一化为稳定字符串。

    整数 ``1`` 与字符串 ``"1"`` 会得到同一个 ID，因此也会被帧级重复
    ID 检查识别。布尔值、负整数、空白和含空格的 ID 均会被拒绝。
    """

    if isinstance(value, (bool, np.bool_)):
        raise ValueError("track_id 不能是布尔值")
    if isinstance(value, Integral):
        if int(value) < 0:
            raise ValueError("track_id 整数不能小于 0")
        normalized = str(int(value))
    elif isinstance(value, str):
        normalized = value.strip()
    else:
        raise ValueError("track_id 必须是非负整数或机器可读字符串")

    if not _TRACK_ID_PATTERN.fullmatch(normalized):
        raise ValueError(
            "track_id 必须以字母或数字开头，且只能包含字母、数字、点、"
            "下划线、冒号或连字符"
        )
    return normalized


@dataclass(frozen=True, slots=True)
class NormalizedBBox:
    """相对整帧宽高的 ``xyxy`` 人体框，坐标范围为 ``[0, 1]``。"""

    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def __post_init__(self) -> None:
        values = tuple(
            _finite_float(value, name)
            for name, value in (
                ("bbox.x_min", self.x_min),
                ("bbox.y_min", self.y_min),
                ("bbox.x_max", self.x_max),
                ("bbox.y_max", self.y_max),
            )
        )
        if any(value < 0.0 or value > 1.0 for value in values):
            raise ValueError("归一化 bbox 坐标必须位于 [0, 1]")
        if values[0] >= values[2] or values[1] >= values[3]:
            raise ValueError("归一化 bbox 必须满足 x_min < x_max 且 y_min < y_max")
        for field_name, value in zip(
            ("x_min", "y_min", "x_max", "y_max"),
            values,
            strict=True,
        ):
            object.__setattr__(self, field_name, value)

    @classmethod
    def from_xywh(
        cls,
        x: float,
        y: float,
        width: float,
        height: float,
    ) -> "NormalizedBBox":
        """从归一化 ``xywh`` 构造严格 ``xyxy`` 人体框。"""

        x_value = _finite_float(x, "bbox.x")
        y_value = _finite_float(y, "bbox.y")
        width_value = _finite_float(width, "bbox.width")
        height_value = _finite_float(height, "bbox.height")
        return cls(
            x_value,
            y_value,
            x_value + width_value,
            y_value + height_value,
        )

    @classmethod
    def from_pixels(
        cls,
        x_min: float,
        y_min: float,
        x_max: float,
        y_max: float,
        *,
        frame_width: int,
        frame_height: int,
    ) -> "NormalizedBBox":
        """把像素 ``xyxy`` 坐标转换为相对整帧宽高的坐标。"""

        width = _positive_dimension(frame_width, "frame_width")
        height = _positive_dimension(frame_height, "frame_height")
        return cls(
            _finite_float(x_min, "bbox.x_min") / width,
            _finite_float(y_min, "bbox.y_min") / height,
            _finite_float(x_max, "bbox.x_max") / width,
            _finite_float(y_max, "bbox.y_max") / height,
        )

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        return self.y_max - self.y_min

    def as_xywh(self) -> tuple[float, float, float, float]:
        """返回归一化 ``(x, y, width, height)``。"""

        return self.x_min, self.y_min, self.width, self.height


@dataclass(frozen=True, slots=True)
class NormalizedKeypoint:
    """一个具名、相对整帧归一化的姿态关键点。"""

    name: str
    x: float
    y: float
    confidence: float

    def __post_init__(self) -> None:
        name = _nonempty_text(self.name, "关键点名称", max_length=64)
        if any(character.isspace() for character in name):
            raise ValueError("关键点名称不能包含空白字符")
        x = _finite_float(self.x, f"关键点 {name} 的 x")
        y = _finite_float(self.y, f"关键点 {name} 的 y")
        if not 0.0 <= x <= 1.0 or not 0.0 <= y <= 1.0:
            raise ValueError(f"关键点 {name} 的归一化坐标必须位于 [0, 1]")
        confidence = _probability(
            self.confidence,
            f"关键点 {name} 的 confidence",
        )
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "confidence", confidence)

    @classmethod
    def from_pixels(
        cls,
        name: str,
        x: float,
        y: float,
        confidence: float,
        *,
        frame_width: int,
        frame_height: int,
    ) -> "NormalizedKeypoint":
        """把像素关键点转换为相对整帧宽高的坐标。"""

        width = _positive_dimension(frame_width, "frame_width")
        height = _positive_dimension(frame_height, "frame_height")
        return cls(
            name,
            _finite_float(x, f"关键点 {name} 的 x") / width,
            _finite_float(y, f"关键点 {name} 的 y") / height,
            confidence,
        )


@dataclass(frozen=True, slots=True)
class PersonObservation:
    """单个已跟踪人体的统一输出。"""

    track_id: str | int
    bbox: NormalizedBBox
    detection_confidence: float
    keypoints: Sequence[NormalizedKeypoint] = ()

    def __post_init__(self) -> None:
        track_id = normalize_track_id(self.track_id)
        if not isinstance(self.bbox, NormalizedBBox):
            raise TypeError("bbox 必须是 NormalizedBBox")
        confidence = _probability(
            self.detection_confidence,
            f"轨迹 {track_id} 的 detection_confidence",
        )
        keypoints = tuple(self.keypoints)
        if any(not isinstance(point, NormalizedKeypoint) for point in keypoints):
            raise TypeError("keypoints 必须全部是 NormalizedKeypoint")
        names = [point.name for point in keypoints]
        if len(names) != len(set(names)):
            raise ValueError(f"轨迹 {track_id} 包含重复关键点名称")

        object.__setattr__(self, "track_id", track_id)
        object.__setattr__(self, "detection_confidence", confidence)
        object.__setattr__(self, "keypoints", keypoints)


@dataclass(frozen=True, slots=True)
class FrontendBackendAudit:
    """前端后端身份和模型来源审计字段。"""

    backend_name: str
    backend_version: str
    provider: str
    model_sha256: str | None
    frontend_kind: FrontendKind
    is_fallback: bool

    def __post_init__(self) -> None:
        backend_name = _nonempty_text(self.backend_name, "backend_name")
        backend_version = _nonempty_text(self.backend_version, "backend_version")
        provider = _nonempty_text(self.provider, "provider")
        try:
            frontend_kind = FrontendKind(self.frontend_kind)
        except ValueError as exc:
            raise ValueError(f"不支持的 frontend_kind：{self.frontend_kind!r}") from exc
        if not isinstance(self.is_fallback, (bool, np.bool_)):
            raise ValueError("is_fallback 必须是布尔值")
        is_fallback = bool(self.is_fallback)

        expected_fallback = frontend_kind is FrontendKind.MOTION_BBOX_FALLBACK
        if is_fallback != expected_fallback:
            raise ValueError("frontend_kind 与 is_fallback 不一致")

        if self.model_sha256 is None:
            model_sha256 = None
        elif isinstance(self.model_sha256, str) and _SHA256_PATTERN.fullmatch(
            self.model_sha256
        ):
            model_sha256 = self.model_sha256.lower()
        else:
            raise ValueError("model_sha256 必须是 64 位十六进制 SHA-256")

        if frontend_kind is FrontendKind.DETECTOR_POSE and model_sha256 is None:
            raise ValueError("正式 detector_pose 前端必须提供 model_sha256")
        if (
            frontend_kind is FrontendKind.MOTION_BBOX_FALLBACK
            and model_sha256 is not None
        ):
            raise ValueError("无模型的运动框 fallback 不得伪造 model_sha256")

        object.__setattr__(self, "backend_name", backend_name)
        object.__setattr__(self, "backend_version", backend_version)
        object.__setattr__(self, "provider", provider)
        object.__setattr__(self, "model_sha256", model_sha256)
        object.__setattr__(self, "frontend_kind", frontend_kind)
        object.__setattr__(self, "is_fallback", is_fallback)

    def as_dict(self) -> dict[str, str | bool | None]:
        """返回可直接写入 JSON 的审计字典。"""

        return {
            "contract_version": PERSON_FRONTEND_CONTRACT_VERSION,
            "backend_name": self.backend_name,
            "backend_version": self.backend_version,
            "provider": self.provider,
            "model_sha256": self.model_sha256,
            "frontend_kind": self.frontend_kind.value,
            "is_fallback": self.is_fallback,
        }


def _positive_dimension(value: Any, field_name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{field_name} 必须是正整数")
    normalized = int(value)
    if normalized <= 0:
        raise ValueError(f"{field_name} 必须是正整数")
    return normalized


@dataclass(frozen=True, slots=True)
class FrontendFrame:
    """统一前端输入：一帧 BGR ``uint8`` 图像及其稳定时间身份。"""

    image: np.ndarray
    frame_index: int
    timestamp_s: float
    source_id: str = "default"

    def __post_init__(self) -> None:
        if not isinstance(self.image, np.ndarray):
            raise TypeError("image 必须是 numpy.ndarray")
        if (
            self.image.dtype != np.uint8
            or self.image.ndim != 3
            or self.image.shape[2] != 3
            or self.image.shape[0] <= 0
            or self.image.shape[1] <= 0
        ):
            raise ValueError("image 必须是非空 BGR uint8[H,W,3] 图像")
        if isinstance(self.frame_index, (bool, np.bool_)) or not isinstance(
            self.frame_index,
            Integral,
        ):
            raise ValueError("frame_index 必须是非负整数")
        frame_index = int(self.frame_index)
        if frame_index < 0:
            raise ValueError("frame_index 必须是非负整数")
        timestamp = _finite_float(self.timestamp_s, "timestamp_s")
        if timestamp < 0.0:
            raise ValueError("timestamp_s 不能小于 0")
        source_id = _nonempty_text(self.source_id, "source_id", max_length=256)

        object.__setattr__(self, "image", np.ascontiguousarray(self.image))
        object.__setattr__(self, "frame_index", frame_index)
        object.__setattr__(self, "timestamp_s", timestamp)
        object.__setattr__(self, "source_id", source_id)

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        return int(self.image.shape[0])


@dataclass(frozen=True, slots=True)
class FrontendResult:
    """一帧人体前端输出及其可审计后端身份。"""

    source_id: str
    frame_index: int
    timestamp_s: float
    frame_width: int
    frame_height: int
    persons: Sequence[PersonObservation]
    backend: FrontendBackendAudit

    def __post_init__(self) -> None:
        source_id = _nonempty_text(self.source_id, "source_id", max_length=256)
        if isinstance(self.frame_index, (bool, np.bool_)) or not isinstance(
            self.frame_index,
            Integral,
        ):
            raise ValueError("frame_index 必须是非负整数")
        frame_index = int(self.frame_index)
        if frame_index < 0:
            raise ValueError("frame_index 必须是非负整数")
        timestamp = _finite_float(self.timestamp_s, "timestamp_s")
        if timestamp < 0.0:
            raise ValueError("timestamp_s 不能小于 0")
        width = _positive_dimension(self.frame_width, "frame_width")
        height = _positive_dimension(self.frame_height, "frame_height")
        persons = tuple(self.persons)
        if any(not isinstance(person, PersonObservation) for person in persons):
            raise TypeError("persons 必须全部是 PersonObservation")
        track_ids = [person.track_id for person in persons]
        if len(track_ids) != len(set(track_ids)):
            raise ValueError("同一帧不能包含重复 track_id")
        if not isinstance(self.backend, FrontendBackendAudit):
            raise TypeError("backend 必须是 FrontendBackendAudit")

        object.__setattr__(self, "source_id", source_id)
        object.__setattr__(self, "frame_index", frame_index)
        object.__setattr__(self, "timestamp_s", timestamp)
        object.__setattr__(self, "frame_width", width)
        object.__setattr__(self, "frame_height", height)
        object.__setattr__(self, "persons", persons)

    @property
    def is_fallback(self) -> bool:
        """便捷返回本帧是否来自显式回退前端。"""

        return self.backend.is_fallback


class PersonFrontend(ABC):
    """可插拔人体检测/姿态前端接口。"""

    @property
    @abstractmethod
    def backend(self) -> FrontendBackendAudit:
        """返回不可缺失的后端审计元数据。"""

        raise NotImplementedError

    @abstractmethod
    def infer(self, frame: FrontendFrame) -> FrontendResult:
        """处理一帧并返回统一人体观测。"""

        raise NotImplementedError

    def close(self) -> None:
        """释放可选运行时资源。"""

        return None


class CallablePersonFrontend(PersonFrontend):
    """把任意 Python 推理函数封装为稳定人体前端。

    ``predictor`` 接收完整 ``FrontendFrame``，并返回
    ``Iterable[PersonObservation]``。适配器不推断后端身份、不裁剪非法坐标，
    也不自动切换到 CPU 或运动框；所有输出都会经过契约校验。
    """

    def __init__(
        self,
        predictor: Callable[[FrontendFrame], Iterable[PersonObservation]],
        *,
        backend: FrontendBackendAudit,
        closer: Callable[[], None] | None = None,
    ) -> None:
        if not callable(predictor):
            raise TypeError("predictor 必须可调用")
        if not isinstance(backend, FrontendBackendAudit):
            raise TypeError("backend 必须是 FrontendBackendAudit")
        if closer is not None and not callable(closer):
            raise TypeError("closer 必须可调用或为 None")
        self._predictor = predictor
        self._backend = backend
        self._closer = closer
        self._closed = False

    @property
    def backend(self) -> FrontendBackendAudit:
        return self._backend

    def infer(self, frame: FrontendFrame) -> FrontendResult:
        if self._closed:
            raise RuntimeError("人体前端已关闭")
        if not isinstance(frame, FrontendFrame):
            raise TypeError("frame 必须是 FrontendFrame")
        raw_persons = self._predictor(frame)
        if raw_persons is None:
            raise TypeError("predictor 必须返回 PersonObservation 可迭代对象")
        try:
            persons = tuple(raw_persons)
        except TypeError as exc:
            raise TypeError(
                "predictor 必须返回 PersonObservation 可迭代对象"
            ) from exc
        return FrontendResult(
            source_id=frame.source_id,
            frame_index=frame.frame_index,
            timestamp_s=frame.timestamp_s,
            frame_width=frame.width,
            frame_height=frame.height,
            persons=persons,
            backend=self.backend,
        )

    def close(self) -> None:
        if self._closed:
            return
        if self._closer is not None:
            self._closer()
        self._closed = True
