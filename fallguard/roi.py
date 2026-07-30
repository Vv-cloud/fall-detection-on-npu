from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


ROI_POLICY_VERSION = "fallguard-roi-v2"
DEFAULT_ROI_MARGIN = 0.10
ROI_PADDING_BGR = (104, 116, 124)


@dataclass(slots=True)
class BBox:
    """使用归一化坐标表示的人体框。"""

    x: float
    y: float
    w: float
    h: float

    @property
    def center_x(self) -> float:
        return self.x + self.w * 0.5

    @property
    def center_y(self) -> float:
        return self.y + self.h * 0.5

    @property
    def aspect_ratio(self) -> float:
        return self.w / max(self.h, 1e-6)

    @property
    def area(self) -> float:
        return max(0.0, self.w) * max(0.0, self.h)

    def contains_center_of(self, other: "BBox", margin: float = 0.15) -> bool:
        return (
            self.x - margin * self.w
            <= other.center_x
            <= self.x + (1.0 + margin) * self.w
            and self.y - margin * self.h
            <= other.center_y
            <= self.y + (1.0 + margin) * self.h
        )

    def clipped(self) -> "BBox":
        x1 = min(1.0, max(0.0, float(self.x)))
        y1 = min(1.0, max(0.0, float(self.y)))
        x2 = min(1.0, max(0.0, float(self.x + self.w)))
        y2 = min(1.0, max(0.0, float(self.y + self.h)))
        return BBox(
            x1,
            y1,
            max(1e-6, x2 - x1),
            max(1e-6, y2 - y1),
        )

    def expanded(self, margin: float = DEFAULT_ROI_MARGIN) -> "BBox":
        if margin < 0:
            raise ValueError("ROI 扩边比例不能小于 0")
        margin_x = self.w * margin
        margin_y = self.h * margin
        return BBox(
            self.x - margin_x,
            self.y - margin_y,
            self.w + 2.0 * margin_x,
            self.h + 2.0 * margin_y,
        ).clipped()

    def pixels(
        self,
        frame: np.ndarray,
        margin: float = DEFAULT_ROI_MARGIN,
    ) -> Tuple[int, int, int, int]:
        if frame.ndim < 2 or frame.shape[0] <= 0 or frame.shape[1] <= 0:
            raise ValueError("输入帧尺寸无效")
        height, width = frame.shape[:2]
        expanded = self.expanded(margin)
        x1 = int(expanded.x * width)
        y1 = int(expanded.y * height)
        x2 = max(x1 + 1, int((expanded.x + expanded.w) * width))
        y2 = max(y1 + 1, int((expanded.y + expanded.h) * height))
        return x1, y1, min(width, x2), min(height, y2)


def crop_person_roi(
    frame: np.ndarray,
    bbox: BBox,
    size: int,
    margin: float = DEFAULT_ROI_MARGIN,
) -> np.ndarray:
    """Crop a person and letterbox it without changing body aspect ratio."""

    if size <= 0:
        raise ValueError("ROI 输出尺寸必须大于 0")
    x1, y1, x2, y2 = bbox.pixels(frame, margin)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        channels = frame.shape[2] if frame.ndim == 3 else 1
        shape = (size, size, channels) if channels > 1 else (size, size)
        return np.zeros(shape, dtype=frame.dtype)
    crop_height, crop_width = crop.shape[:2]
    scale = min(size / crop_width, size / crop_height)
    resized_width = max(1, min(size, int(round(crop_width * scale))))
    resized_height = max(1, min(size, int(round(crop_height * scale))))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(
        crop,
        (resized_width, resized_height),
        interpolation=interpolation,
    )
    left = (size - resized_width) // 2
    top = (size - resized_height) // 2
    if frame.ndim == 3:
        channels = frame.shape[2]
        fill = ROI_PADDING_BGR if channels == 3 else 0
        canvas = np.full((size, size, channels), fill, dtype=frame.dtype)
    else:
        canvas = np.full((size, size), 114, dtype=frame.dtype)
    canvas[
        top : top + resized_height,
        left : left + resized_width,
    ] = resized
    return canvas
