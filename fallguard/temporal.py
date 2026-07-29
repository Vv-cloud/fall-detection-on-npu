"""固定窗口短时序特征契约与可插拔判定后端。

本模块只负责把 ``SkeletonFeatures`` 一类的单帧特征整理为稳定的
``[batch, time, feature]`` 张量，并将时序模型输出转换为统一判定结果。
它不依赖具体姿态模型或 NPU SDK，便于后续分别接入 ONNX Runtime、厂商
NPU 运行时或训练框架。

``HeuristicTemporalBackend`` 仅用于模型缺失时维持演示链路，不应作为
竞赛准确率结论。运动框同样只应位于姿态前端的降级路径。
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


TEMPORAL_CONTRACT_VERSION = "fallguard-temporal-v1"
TEMPORAL_FEATURE_NAMES = (
    "torso_angle_deg",
    "torso_angle_delta",
    "bbox_ratio",
    "center_drop",
    "hip_velocity_y",
    "height_loss",
    "low_duration_s",
    "mean_keypoint_confidence",
    "visible_joint_ratio",
    "motion_score",
)
TEMPORAL_FEATURE_DIM = len(TEMPORAL_FEATURE_NAMES)

# 每个分母对应一项可解释的工程上限；开启归一化时，模型输入被裁剪到 [0, 1]。
_FEATURE_SCALES = np.asarray(
    (90.0, 180.0, 2.0, 1.0, 2.0, 1.0, 3.0, 1.0, 1.0, 1.0),
    dtype=np.float32,
)


class WindowNotReadyError(RuntimeError):
    """固定窗口尚未收满时抛出的异常。"""


@dataclass(frozen=True, slots=True)
class TemporalWindowSpec:
    """时序窗口输入规范。

    ``window_size`` 是模型每次接收的帧数，``stride`` 是窗口收满后两次
    判定之间新增的样本数。特征顺序属于版本化契约，不允许调用方重排。
    """

    window_size: int = 16
    stride: int = 4
    normalize: bool = True
    feature_names: tuple[str, ...] = TEMPORAL_FEATURE_NAMES

    def __post_init__(self) -> None:
        if self.window_size <= 0:
            raise ValueError("窗口长度必须为正整数")
        if self.stride <= 0 or self.stride > self.window_size:
            raise ValueError("窗口步长必须位于 [1, window_size] 范围内")
        if tuple(self.feature_names) != TEMPORAL_FEATURE_NAMES:
            raise ValueError(
                f"特征顺序必须符合 {TEMPORAL_CONTRACT_VERSION}："
                f"{TEMPORAL_FEATURE_NAMES}"
            )

    @property
    def input_shape(self) -> tuple[int, int, int]:
        """返回单样本模型输入形状 ``(1, T, F)``。"""

        return (1, self.window_size, TEMPORAL_FEATURE_DIM)


@dataclass(frozen=True, slots=True)
class TemporalDecision:
    """统一的二分类时序判定结果。"""

    probabilities: tuple[float, float]
    backend_name: str
    is_fallback: bool
    threshold: float = 0.5

    def __post_init__(self) -> None:
        if len(self.probabilities) != 2:
            raise ValueError("时序后端必须输出 [非跌倒, 跌倒] 两个概率")
        values = np.asarray(self.probabilities, dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError("时序后端输出必须是有限数值")
        if np.any(values < 0.0) or np.any(values > 1.0):
            raise ValueError("时序后端概率必须位于 [0, 1]")
        if not math.isclose(float(values.sum()), 1.0, abs_tol=1e-5):
            raise ValueError("时序后端概率之和必须为 1")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("判定阈值必须位于 [0, 1]")
        if not self.backend_name.strip():
            raise ValueError("时序后端名称不能为空")

    @property
    def fall_probability(self) -> float:
        """返回跌倒类别概率。"""

        return self.probabilities[1]

    @property
    def predicted_fall(self) -> bool:
        """按当前阈值返回二分类判定。"""

        return self.fall_probability >= self.threshold


def encode_skeleton_features(
    features: object | Mapping[str, float] | Sequence[float] | np.ndarray,
    *,
    normalize: bool = True,
) -> np.ndarray:
    """按固定顺序编码一帧骨架特征。

    参数既可为现有 ``SkeletonFeatures`` 对象，也可为同名映射或已经按
    契约排序的一维序列。返回值始终是长度为 10 的 ``float32`` 数组。
    """

    if isinstance(features, Mapping):
        missing = [name for name in TEMPORAL_FEATURE_NAMES if name not in features]
        if missing:
            raise ValueError(f"骨架特征缺少字段：{missing}")
        raw = [features[name] for name in TEMPORAL_FEATURE_NAMES]
    elif isinstance(features, np.ndarray) or (
        isinstance(features, Sequence) and not isinstance(features, (str, bytes))
    ):
        raw = features
    else:
        missing = [name for name in TEMPORAL_FEATURE_NAMES if not hasattr(features, name)]
        if missing:
            raise ValueError(f"骨架特征对象缺少属性：{missing}")
        raw = [getattr(features, name) for name in TEMPORAL_FEATURE_NAMES]

    vector = np.asarray(raw, dtype=np.float32)
    if vector.ndim != 1 or vector.shape[0] != TEMPORAL_FEATURE_DIM:
        raise ValueError(
            f"骨架特征维度必须为 ({TEMPORAL_FEATURE_DIM},)，实际为 {vector.shape}"
        )
    if not np.all(np.isfinite(vector)):
        raise ValueError("骨架特征必须全部为有限数值")
    if normalize:
        vector = np.clip(vector / _FEATURE_SCALES, 0.0, 1.0)
    return np.ascontiguousarray(vector, dtype=np.float32)


def validate_temporal_tensor(
    tensor: np.ndarray,
    spec: TemporalWindowSpec,
) -> np.ndarray:
    """校验后端输入的形状、类型与数值范围。"""

    array = np.asarray(tensor)
    if array.shape != spec.input_shape:
        raise ValueError(f"时序输入形状必须为 {spec.input_shape}，实际为 {array.shape}")
    if array.dtype != np.float32:
        raise ValueError(f"时序输入类型必须为 float32，实际为 {array.dtype}")
    if not np.all(np.isfinite(array)):
        raise ValueError("时序输入必须全部为有限数值")
    if spec.normalize and (np.any(array < 0.0) or np.any(array > 1.0)):
        raise ValueError("归一化时序输入必须位于 [0, 1]")
    return np.ascontiguousarray(array)


class FixedFeatureWindow:
    """使用预分配环形数组维护单目标固定长度窗口。

    追加样本不会扩大底层数组；``allocated_bytes`` 在整个生命周期保持
    不变。快照按时间从旧到新排列，并返回独立副本，避免后端修改缓冲区。
    """

    def __init__(self, spec: TemporalWindowSpec) -> None:
        self.spec = spec
        self._values = np.zeros(
            (spec.window_size, TEMPORAL_FEATURE_DIM),
            dtype=np.float32,
        )
        self._timestamps = np.zeros(spec.window_size, dtype=np.float64)
        self._write_index = 0
        self._count = 0
        self._total_samples = 0
        self._last_timestamp = -math.inf

    def __len__(self) -> int:
        return self._count

    @property
    def ready(self) -> bool:
        """窗口是否已收满。"""

        return self._count == self.spec.window_size

    @property
    def total_samples(self) -> int:
        """返回自上次清空以来接收的样本总数。"""

        return self._total_samples

    @property
    def allocated_bytes(self) -> int:
        """返回固定预分配数组占用的字节数。"""

        return self._values.nbytes + self._timestamps.nbytes

    @property
    def should_infer(self) -> bool:
        """窗口收满且到达配置步长边界时返回 ``True``。"""

        if not self.ready:
            return False
        return (self._total_samples - self.spec.window_size) % self.spec.stride == 0

    def append(
        self,
        timestamp_s: float,
        features: object | Mapping[str, float] | Sequence[float] | np.ndarray,
    ) -> None:
        """追加一帧；时间戳必须严格递增。"""

        timestamp = float(timestamp_s)
        if not math.isfinite(timestamp):
            raise ValueError("时间戳必须是有限数值")
        if timestamp <= self._last_timestamp:
            raise ValueError("时间戳必须严格递增")
        vector = encode_skeleton_features(features, normalize=self.spec.normalize)

        self._values[self._write_index] = vector
        self._timestamps[self._write_index] = timestamp
        self._write_index = (self._write_index + 1) % self.spec.window_size
        self._count = min(self._count + 1, self.spec.window_size)
        self._total_samples += 1
        self._last_timestamp = timestamp

    def _ordered_indices(self) -> np.ndarray:
        if not self.ready:
            raise WindowNotReadyError(
                f"固定窗口需要 {self.spec.window_size} 帧，当前只有 {self._count} 帧"
            )
        return (
            np.arange(self.spec.window_size, dtype=np.int64) + self._write_index
        ) % self.spec.window_size

    def tensor(self) -> np.ndarray:
        """返回形状为 ``(1, T, F)`` 的时间正序副本。"""

        ordered = self._values[self._ordered_indices()].copy()
        return ordered[np.newaxis, ...]

    def timestamps(self) -> np.ndarray:
        """返回与张量时间轴对应的时间戳副本。"""

        return self._timestamps[self._ordered_indices()].copy()

    def clear(self) -> None:
        """清空逻辑状态但保留预分配内存。"""

        self._write_index = 0
        self._count = 0
        self._total_samples = 0
        self._last_timestamp = -math.inf


class TemporalBackend(ABC):
    """可插拔短时序二分类后端接口。"""

    @property
    @abstractmethod
    def name(self) -> str:
        """返回可审计的后端名称。"""

        raise NotImplementedError

    @property
    def is_fallback(self) -> bool:
        """正式模型默认不是回退后端。"""

        return False

    @abstractmethod
    def infer(
        self,
        tensor: np.ndarray,
        spec: TemporalWindowSpec,
    ) -> TemporalDecision:
        """接收固定形状张量并返回统一判定。"""

        raise NotImplementedError


def _probabilities_from_output(output: Any) -> tuple[float, float]:
    """把模型的两个概率或 logits 转换为稳定概率。"""

    values = np.asarray(output, dtype=np.float64)
    if values.shape == (1, 2):
        values = values[0]
    if values.shape != (2,):
        raise ValueError(f"模型输出形状必须为 (2,) 或 (1, 2)，实际为 {values.shape}")
    if not np.all(np.isfinite(values)):
        raise ValueError("模型输出必须全部为有限数值")

    if np.all(values >= 0.0) and math.isclose(float(values.sum()), 1.0, abs_tol=0.02):
        probabilities = values / max(float(values.sum()), 1e-12)
    else:
        shifted = values - float(np.max(values))
        exponentials = np.exp(shifted)
        probabilities = exponentials / float(exponentials.sum())
    return float(probabilities[0]), float(probabilities[1])


class CallableTemporalBackend(TemporalBackend):
    """将任意张量推理函数适配为正式时序后端。

    ``predictor`` 可封装 PyTorch、ONNX Runtime 或厂商 NPU SDK；其输入严格
    为 ``float32[1,T,10]``，输出严格为 ``[非跌倒, 跌倒]`` 两个概率或
    logits。该适配器不会自动进行 CPU 回退。
    """

    def __init__(
        self,
        predictor: Callable[[np.ndarray], Any],
        *,
        name: str = "temporal-model",
        threshold: float = 0.5,
    ) -> None:
        if not callable(predictor):
            raise TypeError("predictor 必须可调用")
        if not name.strip():
            raise ValueError("时序后端名称不能为空")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("判定阈值必须位于 [0, 1]")
        self._predictor = predictor
        self._name = name
        self._threshold = float(threshold)

    @property
    def name(self) -> str:
        return self._name

    def infer(
        self,
        tensor: np.ndarray,
        spec: TemporalWindowSpec,
    ) -> TemporalDecision:
        validated = validate_temporal_tensor(tensor, spec)
        probabilities = _probabilities_from_output(self._predictor(validated))
        return TemporalDecision(
            probabilities=probabilities,
            backend_name=self.name,
            is_fallback=False,
            threshold=self._threshold,
        )


class HeuristicTemporalBackend(TemporalBackend):
    """仅供无时序模型时演示链路使用的回退判定器。

    此实现利用快速下降、姿态转横和低位持续三个工程特征给出粗略风险，
    没有训练数据校准，不得作为正式准确率、消融或 NPU 验收结果。
    """

    def __init__(self, threshold: float = 0.5) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("判定阈值必须位于 [0, 1]")
        self._threshold = float(threshold)

    @property
    def name(self) -> str:
        return "heuristic-temporal-fallback"

    @property
    def is_fallback(self) -> bool:
        return True

    def infer(
        self,
        tensor: np.ndarray,
        spec: TemporalWindowSpec,
    ) -> TemporalDecision:
        sequence = validate_temporal_tensor(tensor, spec)[0]
        if not spec.normalize:
            sequence = np.clip(sequence / _FEATURE_SCALES, 0.0, 1.0)

        recent_count = max(1, min(4, spec.window_size))
        rapid_drop = float(
            np.max(
                sequence[
                    :,
                    (
                        TEMPORAL_FEATURE_NAMES.index("torso_angle_delta"),
                        TEMPORAL_FEATURE_NAMES.index("center_drop"),
                        TEMPORAL_FEATURE_NAMES.index("hip_velocity_y"),
                        TEMPORAL_FEATURE_NAMES.index("height_loss"),
                    ),
                ]
            )
        )
        low_posture = float(
            np.mean(
                np.max(
                    sequence[
                        -recent_count:,
                        (
                            TEMPORAL_FEATURE_NAMES.index("torso_angle_deg"),
                            TEMPORAL_FEATURE_NAMES.index("bbox_ratio"),
                            TEMPORAL_FEATURE_NAMES.index("low_duration_s"),
                        ),
                    ],
                    axis=1,
                )
            )
        )
        quality = float(
            np.mean(
                sequence[
                    -recent_count:,
                    (
                        TEMPORAL_FEATURE_NAMES.index("mean_keypoint_confidence"),
                        TEMPORAL_FEATURE_NAMES.index("visible_joint_ratio"),
                    ),
                ]
            )
        )
        motion = float(
            np.max(sequence[:, TEMPORAL_FEATURE_NAMES.index("motion_score")])
        )
        risk = np.clip(
            (0.45 * rapid_drop + 0.45 * low_posture + 0.10 * motion)
            * (0.60 + 0.40 * quality),
            0.0,
            1.0,
        )
        return TemporalDecision(
            probabilities=(1.0 - float(risk), float(risk)),
            backend_name=self.name,
            is_fallback=True,
            threshold=self._threshold,
        )


class TemporalJudge:
    """组合固定窗口与任意时序后端的轻量会话。"""

    def __init__(
        self,
        backend: TemporalBackend,
        spec: TemporalWindowSpec | None = None,
    ) -> None:
        self.spec = spec or TemporalWindowSpec()
        self.backend = backend
        self.window = FixedFeatureWindow(self.spec)

    def update(
        self,
        timestamp_s: float,
        features: object | Mapping[str, float] | Sequence[float] | np.ndarray,
    ) -> TemporalDecision | None:
        """追加特征；未到窗口/步长边界时返回 ``None``。"""

        self.window.append(timestamp_s, features)
        if not self.window.should_infer:
            return None
        return self.backend.infer(self.window.tensor(), self.spec)

    def reset(self) -> None:
        """开始新的独立事件前清空窗口状态。"""

        self.window.clear()
