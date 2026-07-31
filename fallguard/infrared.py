from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class InfraredConfig:
    encoding: str = "monochrome"
    lower_percentile: float = 1.0
    upper_percentile: float = 99.0
    sensor_min: float | None = None
    sensor_max: float | None = None
    clahe_clip_limit: float = 2.0
    clahe_tile_size: int = 8

    def validate(self) -> None:
        if self.encoding not in {"monochrome", "pseudocolor"}:
            raise ValueError("IR encoding must be 'monochrome' or 'pseudocolor'")
        if not 0.0 <= self.lower_percentile < self.upper_percentile <= 100.0:
            raise ValueError("IR percentiles must satisfy 0 <= lower < upper <= 100")
        if (self.sensor_min is None) != (self.sensor_max is None):
            raise ValueError("IR sensor_min and sensor_max must be provided together")
        if self.sensor_min is not None and self.sensor_min >= self.sensor_max:
            raise ValueError("IR sensor_min must be smaller than sensor_max")
        if self.clahe_clip_limit < 0:
            raise ValueError("IR CLAHE clip limit cannot be negative")
        if self.clahe_tile_size <= 0:
            raise ValueError("IR CLAHE tile size must be positive")


def config_from_mapping(payload: dict[str, Any] | None) -> InfraredConfig:
    payload = payload or {}
    allowed = {
        "encoding",
        "lower_percentile",
        "upper_percentile",
        "sensor_min",
        "sensor_max",
        "clahe_clip_limit",
        "clahe_tile_size",
    }
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError(f"Unknown IR preprocessing options: {unknown}")
    config = InfraredConfig(**{key: payload[key] for key in allowed if key in payload})
    config.validate()
    return config


class InfraredFrameAdapter:
    """Convert real IR frames to the three-channel uint8 contract used by the pipeline."""

    def __init__(self, config: InfraredConfig | None = None) -> None:
        self.config = config or InfraredConfig()
        self.config.validate()
        self._clahe = (
            cv2.createCLAHE(
                clipLimit=self.config.clahe_clip_limit,
                tileGridSize=(self.config.clahe_tile_size, self.config.clahe_tile_size),
            )
            if self.config.clahe_clip_limit > 0
            else None
        )
        self._observed: dict[tuple[str, int], int] = {}
        self._mapping_methods: set[str] = set()

    @staticmethod
    def _channels(frame: np.ndarray) -> int:
        if frame.ndim == 2:
            return 1
        if frame.ndim == 3 and frame.shape[2] in {1, 3, 4}:
            return int(frame.shape[2])
        raise ValueError(f"Unsupported IR frame shape: {frame.shape}")

    @staticmethod
    def _to_gray(frame: np.ndarray, channels: int) -> np.ndarray:
        if channels == 1:
            return frame if frame.ndim == 2 else frame[:, :, 0]
        code = cv2.COLOR_BGRA2GRAY if channels == 4 else cv2.COLOR_BGR2GRAY
        return cv2.cvtColor(frame, code)

    def _scale_to_uint8(self, image: np.ndarray) -> tuple[np.ndarray, str]:
        if image.dtype == np.uint8:
            return image, "identity_uint8"
        if image.dtype.kind not in {"u", "i", "f"}:
            raise ValueError(f"Unsupported IR dtype: {image.dtype}")
        values = image.astype(np.float32, copy=False)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            raise ValueError("IR frame contains no finite values")
        if self.config.sensor_min is not None:
            lower = float(self.config.sensor_min)
            upper = float(self.config.sensor_max)
            method = "declared_sensor_range"
        else:
            lower, upper = np.percentile(
                finite,
                [self.config.lower_percentile, self.config.upper_percentile],
            ).astype(float)
            method = "per_frame_percentile"
        if upper <= lower:
            return np.zeros(image.shape, dtype=np.uint8), f"{method}_constant"
        scaled = np.clip((values - lower) * (255.0 / (upper - lower)), 0.0, 255.0)
        return scaled.astype(np.uint8), method

    def apply(self, frame: np.ndarray) -> np.ndarray:
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("IR frame must be a non-empty numpy array")
        channels = self._channels(frame)
        self._observed[(str(frame.dtype), channels)] = (
            self._observed.get((str(frame.dtype), channels), 0) + 1
        )

        if self.config.encoding == "pseudocolor" and channels in {3, 4}:
            color = frame[:, :, :3]
            output, method = self._scale_to_uint8(color)
            self._mapping_methods.add(f"pseudocolor_{method}")
            return np.ascontiguousarray(output)

        gray = self._to_gray(frame, channels)
        gray8, method = self._scale_to_uint8(gray)
        if self._clahe is not None:
            gray8 = self._clahe.apply(gray8)
            method = f"{method}+clahe"
        self._mapping_methods.add(method)
        return cv2.cvtColor(gray8, cv2.COLOR_GRAY2BGR)

    def metadata(self) -> dict[str, Any]:
        return {
            "domain": "ir",
            "output_contract": "uint8_bgr_3ch",
            "config": asdict(self.config),
            "observed_inputs": [
                {
                    "dtype": dtype,
                    "bit_depth": np.dtype(dtype).itemsize * 8,
                    "channels": channels,
                    "frames": count,
                }
                for (dtype, channels), count in sorted(self._observed.items())
            ],
            "mapping_methods": sorted(self._mapping_methods),
        }
