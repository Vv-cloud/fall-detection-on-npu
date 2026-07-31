#!/usr/bin/env python3
"""Single-file CPU-NPU cascade fall-detection MVP.

Examples:
    python fall_detection_mvp.py --self-test
    python fall_detection_mvp.py --source 0
    python fall_detection_mvp.py --source demo.mp4 --no-display --output annotated.mp4
    python fall_detection_mvp.py --source demo.mp4 --model fall_classifier.onnx

The default runtime uses a motion-based pose fallback and a heuristic review
backend so the complete pipeline works without external model files. Install
MediaPipe to enable real CPU landmarks, or pass a five-class ONNX model for the
review stage. Supported ONNX Runtime NPU providers are selected at runtime;
platforms without an ORT provider can add a native ReviewBackend adapter.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import queue
import sys
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Deque, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from fallguard.roi import BBox, DEFAULT_ROI_MARGIN, crop_person_roi
from fallguard.temporal_adapter import EventTemporalAdapter
from fallguard.infrared import InfraredConfig, InfraredFrameAdapter


LOG = logging.getLogger("fall-mvp")


SKELETON_EDGES = (
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
)

PRE_EVENT_OFFSETS = (-10.0, -8.0, -6.0, -4.0, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0)
POST_EVENT_OFFSETS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 10.0)
REVIEW_CLASSES = ("standing", "bending", "sitting", "lying", "falling")


class EventState(str, Enum):
    NORMAL = "NORMAL"
    SUSPECTED = "SUSPECTED"
    PRE_ALARM = "PRE_ALARM"
    CONFIRMED = "CONFIRMED"
    COOLDOWN = "COOLDOWN"


@dataclass(slots=True)
class Config:
    roi_size: int = 256
    roi_margin: float = DEFAULT_ROI_MARGIN
    pose_fps: float = 10.0
    buffer_fps: float = 2.0
    buffer_slots: int = 21
    high_threshold: float = 0.65
    low_threshold: float = 0.35
    high_frames: int = 3
    low_frames: int = 5
    low_confidence_threshold: float = 0.45
    motion_fallback_threshold: float = 0.65
    pre_alarm_threshold: float = 0.55
    confirm_threshold: float = 0.68
    confirm_after_s: float = 1.0
    dismiss_after_s: float = 3.0
    event_end_s: float = 10.0
    cooldown_s: float = 5.0
    max_tracks: int = 1


@dataclass(slots=True)
class Keypoint:
    x: float
    y: float
    confidence: float


@dataclass(slots=True)
class PoseDetection:
    track_id: int
    bbox: BBox
    keypoints: Dict[str, Keypoint]
    confidence: float
    motion_score: float = 0.0


@dataclass(slots=True)
class SkeletonFeatures:
    torso_angle_deg: float = 0.0
    torso_angle_delta: float = 0.0
    bbox_ratio: float = 0.0
    center_drop: float = 0.0
    hip_velocity_y: float = 0.0
    height_loss: float = 0.0
    low_duration_s: float = 0.0
    mean_keypoint_confidence: float = 0.0
    visible_joint_ratio: float = 0.0
    motion_score: float = 0.0


@dataclass(slots=True)
class BufferedSample:
    timestamp_s: float
    roi: np.ndarray
    features: SkeletonFeatures


@dataclass(slots=True)
class ReviewTask:
    event_id: str
    sample_index: int
    roi: np.ndarray
    features: SkeletonFeatures


@dataclass(slots=True)
class ReviewResult:
    event_id: str
    sample_index: int
    probabilities: np.ndarray
    latency_ms: float


@dataclass
class CandidateEvent:
    event_id: str
    track_id: int
    trigger_time_s: float
    frames: List[BufferedSample] = field(default_factory=list)
    results: Dict[int, ReviewResult] = field(default_factory=dict)
    next_post_index: int = 0
    state: EventState = EventState.SUSPECTED
    confidence: float = 0.0
    dismissed: bool = False
    capture_complete: bool = False
    alarm_sent: bool = False
    transitions: List[Dict[str, Union[str, float]]] = field(default_factory=list)
    temporal_decision: Optional[Dict[str, Union[str, float, bool]]] = None

    def transition(self, state: EventState, now_s: float, reason: str) -> bool:
        if self.state == state:
            return False
        self.state = state
        self.transitions.append(
            {
                "state": state.value,
                "offset_s": round(now_s - self.trigger_time_s, 3),
                "reason": reason,
            }
        )
        return True


def clamp01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def softmax(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    array = array - float(np.max(array))
    exp = np.exp(array)
    return exp / max(float(np.sum(exp)), 1e-9)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def nonfall_rejection_prediction(
    probabilities: Sequence[float],
    nonfall_threshold: float,
) -> int:
    """Reject a fall only when aggregate non-fall evidence is strong enough."""

    values = np.asarray(probabilities, dtype=np.float32).reshape(-1)
    if values.size != len(REVIEW_CLASSES) or not np.all(np.isfinite(values)):
        raise ValueError("Review probabilities must contain five finite values")
    if not 0.0 < nonfall_threshold < 1.0:
        raise ValueError("nonfall_threshold must be between zero and one")
    total = float(np.sum(values))
    if total <= 0.0:
        raise ValueError("Review probabilities must have a positive sum")
    values = values / total
    if float(np.sum(values[:-1])) < nonfall_threshold:
        return len(REVIEW_CLASSES) - 1
    return int(np.argmax(values[:-1]))


def apply_nonfall_rejection_policy(
    probabilities: Sequence[float],
    nonfall_threshold: float,
) -> np.ndarray:
    """Map the conservative rejection boundary to a 0.5 fall-risk boundary."""

    values = np.asarray(probabilities, dtype=np.float32).reshape(-1)
    if values.size != len(REVIEW_CLASSES) or not np.all(np.isfinite(values)):
        raise ValueError("Review probabilities must contain five finite values")
    if not 0.0 < nonfall_threshold < 1.0:
        raise ValueError("nonfall_threshold must be between zero and one")
    total = float(np.sum(values))
    if total <= 0.0:
        raise ValueError("Review probabilities must have a positive sum")
    values = values / total
    nonfall_probability = float(np.sum(values[:-1]))
    if nonfall_probability < nonfall_threshold:
        fall_risk = 0.5 + 0.5 * (
            nonfall_threshold - nonfall_probability
        ) / nonfall_threshold
    else:
        fall_risk = 0.5 * (1.0 - nonfall_probability) / (
            1.0 - nonfall_threshold
        )
        fall_risk = min(
            fall_risk,
            float(np.nextafter(np.float32(0.5), np.float32(0.0))),
        )
    fall_risk = clamp01(fall_risk)
    adjusted = np.zeros_like(values)
    if nonfall_probability > 0.0:
        adjusted[:-1] = values[:-1] * ((1.0 - fall_risk) / nonfall_probability)
    adjusted[-1] = fall_risk
    return adjusted


class PoseBackend(ABC):
    @abstractmethod
    def infer(self, frame: np.ndarray, timestamp_s: float) -> List[PoseDetection]:
        raise NotImplementedError

    def close(self) -> None:
        return None


class MotionBoxPoseBackend(PoseBackend):
    """Dependency-free fallback for static-camera demos.

    It estimates a pseudo skeleton from the largest moving foreground box. It
    is intentionally a pipeline fallback, not a replacement for a trained pose
    model in the final submission.
    """

    def __init__(self) -> None:
        self._background = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=32, detectShadows=False
        )
        self._frames_seen = 0
        self._last_detection: Optional[PoseDetection] = None
        self._last_seen_s = -1e9
        self.last_motion_score = 0.0

    @staticmethod
    def _pseudo_keypoints(bbox: BBox, horizontal: bool, confidence: float) -> Dict[str, Keypoint]:
        if horizontal:
            local = {
                "nose": (0.10, 0.50),
                "left_shoulder": (0.28, 0.36),
                "right_shoulder": (0.28, 0.64),
                "left_hip": (0.56, 0.40),
                "right_hip": (0.56, 0.60),
                "left_knee": (0.75, 0.42),
                "right_knee": (0.75, 0.58),
                "left_ankle": (0.93, 0.43),
                "right_ankle": (0.93, 0.57),
            }
        else:
            local = {
                "nose": (0.50, 0.08),
                "left_shoulder": (0.34, 0.24),
                "right_shoulder": (0.66, 0.24),
                "left_hip": (0.42, 0.55),
                "right_hip": (0.58, 0.55),
                "left_knee": (0.42, 0.76),
                "right_knee": (0.58, 0.76),
                "left_ankle": (0.40, 0.95),
                "right_ankle": (0.60, 0.95),
            }
        return {
            name: Keypoint(bbox.x + lx * bbox.w, bbox.y + ly * bbox.h, confidence)
            for name, (lx, ly) in local.items()
        }

    def infer(self, frame: np.ndarray, timestamp_s: float) -> List[PoseDetection]:
        self._frames_seen += 1
        mask = self._background.apply(frame)
        mask = cv2.medianBlur(mask, 5)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        foreground_ratio = float(np.count_nonzero(mask)) / float(mask.size)
        self.last_motion_score = clamp01(foreground_ratio / 0.12)

        if self._frames_seen < 20:
            return []

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        frame_area = float(frame.shape[0] * frame.shape[1])
        contours = [contour for contour in contours if cv2.contourArea(contour) >= frame_area * 0.01]
        if contours:
            contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(contour)
            bbox = BBox(x / frame.shape[1], y / frame.shape[0], w / frame.shape[1], h / frame.shape[0])
            # Once the foreground model adapts to a mostly static person, it
            # often returns only a thin moving edge. Preserve the previous
            # person extent when that edge is still inside the tracked box.
            if (
                self._last_detection is not None
                and bbox.area < self._last_detection.bbox.area * 0.45
                and self._last_detection.bbox.contains_center_of(bbox)
            ):
                bbox = self._last_detection.bbox
            confidence = clamp01(cv2.contourArea(contour) / max(w * h, 1) + 0.15)
            horizontal = bbox.aspect_ratio > 0.90
            detection = PoseDetection(
                track_id=1,
                bbox=bbox,
                keypoints=self._pseudo_keypoints(bbox, horizontal, confidence),
                confidence=confidence,
                motion_score=self.last_motion_score,
            )
            self._last_detection = detection
            self._last_seen_s = timestamp_s
            return [detection]

        if self._last_detection is not None and timestamp_s - self._last_seen_s <= 1.5:
            stale = self._last_detection
            decay = clamp01(1.0 - (timestamp_s - self._last_seen_s) / 1.5)
            return [
                PoseDetection(
                    track_id=stale.track_id,
                    bbox=stale.bbox,
                    keypoints={
                        name: Keypoint(point.x, point.y, point.confidence * decay)
                        for name, point in stale.keypoints.items()
                    },
                    confidence=stale.confidence * decay,
                    motion_score=self.last_motion_score,
                )
            ]
        return []


class MediaPipePoseBackend(PoseBackend):
    LANDMARKS = {
        "nose": 0,
        "left_shoulder": 11,
        "right_shoulder": 12,
        "left_hip": 23,
        "right_hip": 24,
        "left_knee": 25,
        "right_knee": 26,
        "left_ankle": 27,
        "right_ankle": 28,
    }

    def __init__(self) -> None:
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError(
                "MediaPipe is not installed. Use --pose-backend motion or install mediapipe."
            ) from exc
        self._pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=0,
            smooth_landmarks=True,
            min_detection_confidence=0.45,
            min_tracking_confidence=0.45,
        )

    def infer(self, frame: np.ndarray, timestamp_s: float) -> List[PoseDetection]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self._pose.process(rgb)
        if result.pose_landmarks is None:
            return []
        points: Dict[str, Keypoint] = {}
        for name, index in self.LANDMARKS.items():
            landmark = result.pose_landmarks.landmark[index]
            points[name] = Keypoint(
                clamp01(landmark.x), clamp01(landmark.y), clamp01(landmark.visibility)
            )
        visible = [point for point in points.values() if point.confidence >= 0.20]
        if not visible:
            return []
        xs = [point.x for point in visible]
        ys = [point.y for point in visible]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        bbox = BBox(x1, y1, max(0.05, x2 - x1), max(0.05, y2 - y1)).clipped()
        confidence = float(np.mean([point.confidence for point in points.values()]))
        return [PoseDetection(1, bbox, points, confidence, 0.0)]

    def close(self) -> None:
        self._pose.close()


class HybridPoseBackend(PoseBackend):
    def __init__(self, primary: PoseBackend, fallback: MotionBoxPoseBackend) -> None:
        self.primary = primary
        self.fallback = fallback

    def infer(self, frame: np.ndarray, timestamp_s: float) -> List[PoseDetection]:
        fallback_detections = self.fallback.infer(frame, timestamp_s)
        detections = self.primary.infer(frame, timestamp_s)
        if detections:
            for detection in detections:
                detection.motion_score = self.fallback.last_motion_score
            return detections
        return fallback_detections

    def close(self) -> None:
        self.primary.close()
        self.fallback.close()


class SkeletonFeatureExtractor:
    def __init__(self, pose_fps: float) -> None:
        self.pose_fps = pose_fps
        self.histories: Dict[int, Deque[Tuple[float, PoseDetection]]] = {}
        self.low_since: Dict[int, Optional[float]] = {}

    @staticmethod
    def _midpoint(a: Keypoint, b: Keypoint) -> Tuple[float, float]:
        return (a.x + b.x) * 0.5, (a.y + b.y) * 0.5

    @staticmethod
    def _torso_angle(detection: PoseDetection) -> float:
        points = detection.keypoints
        required = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
        if any(name not in points for name in required):
            return 0.0
        shoulder = SkeletonFeatureExtractor._midpoint(points["left_shoulder"], points["right_shoulder"])
        hip = SkeletonFeatureExtractor._midpoint(points["left_hip"], points["right_hip"])
        dx = abs(hip[0] - shoulder[0])
        dy = abs(hip[1] - shoulder[1])
        return math.degrees(math.atan2(dx, max(dy, 1e-6)))

    @staticmethod
    def _hip_y(detection: PoseDetection) -> float:
        left = detection.keypoints.get("left_hip")
        right = detection.keypoints.get("right_hip")
        if left and right:
            return (left.y + right.y) * 0.5
        return detection.bbox.center_y

    def update(self, detection: PoseDetection, timestamp_s: float) -> SkeletonFeatures:
        history = self.histories.setdefault(detection.track_id, deque(maxlen=max(20, int(self.pose_fps * 12))))
        torso_angle = self._torso_angle(detection)
        previous: Optional[Tuple[float, PoseDetection]] = None
        if history:
            target = timestamp_s - 1.0
            previous = min(history, key=lambda item: abs(item[0] - target))

        center_drop = 0.0
        hip_velocity = 0.0
        height_loss = 0.0
        torso_delta = 0.0
        if previous is not None:
            previous_time, previous_detection = previous
            dt = max(timestamp_s - previous_time, 1e-3)
            scale = max(previous_detection.bbox.h, 0.05)
            center_drop = max(0.0, (detection.bbox.center_y - previous_detection.bbox.center_y) / scale)
            hip_velocity = max(
                0.0,
                (self._hip_y(detection) - self._hip_y(previous_detection)) / scale / dt,
            )
            height_loss = max(
                0.0,
                (previous_detection.bbox.h - detection.bbox.h) / max(previous_detection.bbox.h, 1e-6),
            )
            torso_delta = max(0.0, (torso_angle - self._torso_angle(previous_detection)) / dt)

        low_condition = (
            torso_angle >= 55.0 and detection.bbox.aspect_ratio >= 0.80
        ) or self._hip_y(detection) >= 0.72
        if low_condition:
            if self.low_since.get(detection.track_id) is None:
                self.low_since[detection.track_id] = timestamp_s
        else:
            self.low_since[detection.track_id] = None
        low_start = self.low_since.get(detection.track_id)
        low_duration = timestamp_s - low_start if low_start is not None else 0.0

        confidences = [point.confidence for point in detection.keypoints.values()]
        mean_confidence = float(np.mean(confidences)) if confidences else detection.confidence
        visible_ratio = (
            float(np.mean([confidence >= 0.35 for confidence in confidences])) if confidences else 0.0
        )
        features = SkeletonFeatures(
            torso_angle_deg=torso_angle,
            torso_angle_delta=torso_delta,
            bbox_ratio=detection.bbox.aspect_ratio,
            center_drop=center_drop,
            hip_velocity_y=hip_velocity,
            height_loss=height_loss,
            low_duration_s=low_duration,
            mean_keypoint_confidence=mean_confidence,
            visible_joint_ratio=visible_ratio,
            motion_score=detection.motion_score,
        )
        history.append((timestamp_s, detection))
        return features


class TriggerScorer:
    def compute(self, features: SkeletonFeatures) -> float:
        angle = clamp01((features.torso_angle_deg - 20.0) / 50.0)
        speed = max(clamp01(features.center_drop / 0.25), clamp01(features.hip_velocity_y / 0.35))
        ratio = clamp01((features.bbox_ratio - 0.45) / 0.35)
        height = max(clamp01(features.height_loss / 0.35), clamp01(features.torso_angle_delta / 55.0))
        low = clamp01(features.low_duration_s / 1.0)
        return clamp01(0.25 * angle + 0.30 * speed + 0.15 * ratio + 0.20 * height + 0.10 * low)


class TriggerHysteresis:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.high_count = 0
        self.low_count = 0
        self.latched = False

    def update(self, score: float) -> bool:
        if not self.latched:
            self.high_count = self.high_count + 1 if score >= self.config.high_threshold else 0
            if self.high_count >= self.config.high_frames:
                self.latched = True
                self.low_count = 0
                return True
            return False

        self.low_count = self.low_count + 1 if score <= self.config.low_threshold else 0
        if self.low_count >= self.config.low_frames:
            self.latched = False
            self.high_count = 0
        return False


class EventRingBuffer:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.samples: Deque[BufferedSample] = deque(maxlen=config.buffer_slots)
        self.last_sample_s = -1e9

    def maybe_add(
        self,
        timestamp_s: float,
        frame: np.ndarray,
        detection: PoseDetection,
        features: SkeletonFeatures,
        force: bool = False,
    ) -> Optional[BufferedSample]:
        interval = 1.0 / max(self.config.buffer_fps, 1e-6)
        if not force and timestamp_s - self.last_sample_s < interval:
            return None
        sample = BufferedSample(
            timestamp_s=timestamp_s,
            roi=crop_person_roi(
                frame,
                detection.bbox,
                self.config.roi_size,
                self.config.roi_margin,
            ).copy(),
            features=features,
        )
        self.samples.append(sample)
        self.last_sample_s = timestamp_s
        return sample

    def select_pre_event(self, trigger_time_s: float) -> List[BufferedSample]:
        if not self.samples:
            return []
        selected: List[BufferedSample] = []
        used: set[int] = set()
        available = list(self.samples)
        for offset in PRE_EVENT_OFFSETS:
            target = trigger_time_s + offset
            index = min(range(len(available)), key=lambda i: abs(available[i].timestamp_s - target))
            if index not in used:
                selected.append(available[index])
                used.add(index)
        return sorted(selected, key=lambda sample: sample.timestamp_s)


class ReviewBackend(ABC):
    @abstractmethod
    def warmup(self, roi_size: int, iterations: int = 10) -> None:
        raise NotImplementedError

    @abstractmethod
    def infer(self, roi: np.ndarray, features: SkeletonFeatures) -> np.ndarray:
        raise NotImplementedError


def load_nonfall_rejection_policy(
    policy_path: Path,
    model_path: Path,
    inference_profile: str,
) -> dict[str, object]:
    payload = json.loads(policy_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Review policy must be a JSON object")
    if payload.get("schema_version") != "fallguard-nonfall-rejection-policy-v1":
        raise ValueError("Unsupported review-policy schema")
    if payload.get("selection_split") != "validation":
        raise ValueError("Review policy must be selected on validation data")
    if payload.get("inference_profile") != inference_profile:
        raise ValueError("Review policy inference profile does not match runtime")
    source_model = payload.get("source_model")
    if not isinstance(source_model, dict):
        raise ValueError("Review policy is missing source_model")
    expected_hash = source_model.get("sha256")
    if not isinstance(expected_hash, str) or sha256_file(model_path) != expected_hash:
        raise ValueError("Review policy model SHA-256 does not match runtime model")
    threshold = payload.get("nonfall_threshold")
    if (
        not isinstance(threshold, (int, float))
        or isinstance(threshold, bool)
        or not 0.0 < float(threshold) < 1.0
    ):
        raise ValueError("Review policy has an invalid nonfall_threshold")
    return payload


class NonfallRejectionReviewBackend(ReviewBackend):
    """Conservative wrapper that requires strong evidence to dismiss a fall."""

    def __init__(self, backend: ReviewBackend, threshold: float) -> None:
        if not 0.0 < threshold < 1.0:
            raise ValueError("Non-fall rejection threshold must be between zero and one")
        self.backend = backend
        self.nonfall_threshold = threshold
        self.runtime_name = (
            f"{getattr(backend, 'runtime_name', type(backend).__name__)}"
            "+nonfall-rejection"
        )

    def warmup(self, roi_size: int, iterations: int = 10) -> None:
        self.backend.warmup(roi_size, iterations)

    def infer(self, roi: np.ndarray, features: SkeletonFeatures) -> np.ndarray:
        return apply_nonfall_rejection_policy(
            self.backend.infer(roi, features),
            self.nonfall_threshold,
        )


class HeuristicReviewBackend(ReviewBackend):
    """Runs the complete event flow until a trained NPU model is available."""

    def warmup(self, roi_size: int, iterations: int = 10) -> None:
        dummy = np.zeros((roi_size, roi_size, 3), dtype=np.uint8)
        for _ in range(iterations):
            self.infer(dummy, SkeletonFeatures())

    def infer(self, roi: np.ndarray, features: SkeletonFeatures) -> np.ndarray:
        angle = clamp01((features.torso_angle_deg - 15.0) / 65.0)
        drop = max(clamp01(features.center_drop / 0.25), clamp01(features.hip_velocity_y / 0.35))
        ratio = clamp01((features.bbox_ratio - 0.40) / 0.60)
        low = clamp01(features.low_duration_s / 1.0)
        height = max(clamp01(features.height_loss / 0.35), clamp01(features.torso_angle_delta / 55.0))
        logits = np.array(
            [
                2.8 * (1.0 - angle) + 1.0 * (1.0 - ratio) - 1.5 * drop,
                1.4 * angle + 0.8 * (1.0 - ratio) - 0.5 * low,
                1.3 * (1.0 - drop) + 0.7 * low,
                2.0 * angle + 1.8 * ratio + 1.2 * low - 1.8 * drop,
                2.4 * angle + 2.8 * drop + 1.5 * height + 1.2 * low,
            ],
            dtype=np.float32,
        )
        return softmax(logits)


REVIEW_INFERENCE_PROFILES = ("single", "edge-dual-view", "edge-multiview")


def review_inference_views(profile: str) -> tuple[str, ...]:
    if profile == "single":
        return ("stretch",)
    if profile == "edge-dual-view":
        return ("stretch", "center-crop-flip")
    if profile == "edge-multiview":
        return ("center-crop", "stretch-flip", "center-crop-flip")
    raise ValueError(f"Unsupported review inference profile: {profile}")


class OpenCvOnnxReviewBackend(ReviewBackend):
    """CPU reference backend for a five-class ONNX model.

    Replace this class with a vendor SDK implementation on the target NPU.
    """

    def __init__(
        self,
        model_path: Path,
        input_size: int = 224,
        inference_profile: str = "single",
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {model_path}")
        self.net = cv2.dnn.readNetFromONNX(str(model_path))
        self.input_size = input_size
        self.inference_profile = inference_profile
        self.inference_views = review_inference_views(inference_profile)

    def warmup(self, roi_size: int, iterations: int = 10) -> None:
        dummy = np.zeros((roi_size, roi_size, 3), dtype=np.uint8)
        for _ in range(iterations):
            self.infer(dummy, SkeletonFeatures())

    def infer(self, roi: np.ndarray, features: SkeletonFeatures) -> np.ndarray:
        outputs = []
        for view in self.inference_views:
            self.net.setInput(preprocess_review_roi(roi, self.input_size, view))
            outputs.append(np.asarray(self.net.forward(), dtype=np.float32).reshape(-1))
        output = np.mean(outputs, axis=0, dtype=np.float32)
        if output.size != len(REVIEW_CLASSES):
            raise RuntimeError(
                f"Expected {len(REVIEW_CLASSES)} ONNX outputs, got {output.size}. "
                f"Class order must be {REVIEW_CLASSES}."
            )
        if np.all(output >= 0.0) and abs(float(np.sum(output)) - 1.0) <= 0.02:
            return output / max(float(np.sum(output)), 1e-9)
        return softmax(output)


def preprocess_review_roi(
    roi: np.ndarray,
    input_size: int = 224,
    view: str = "stretch",
) -> np.ndarray:
    if view in {"stretch", "stretch-flip"}:
        resized = cv2.resize(roi, (input_size, input_size), interpolation=cv2.INTER_AREA)
        if view == "stretch-flip":
            resized = cv2.flip(resized, 1)
    elif view in {"center-crop", "center-crop-flip"}:
        height, width = roi.shape[:2]
        if height <= 0 or width <= 0:
            raise ValueError("Review ROI must have positive dimensions")
        scale = input_size / min(height, width)
        scaled_width = max(input_size, int(round(width * scale)))
        scaled_height = max(input_size, int(round(height * scale)))
        scaled = cv2.resize(
            roi,
            (scaled_width, scaled_height),
            interpolation=cv2.INTER_AREA,
        )
        left = (scaled_width - input_size) // 2
        top = (scaled_height - input_size) // 2
        resized = scaled[top : top + input_size, left : left + input_size]
        if view == "center-crop-flip":
            resized = cv2.flip(resized, 1)
    else:
        raise ValueError(f"Unsupported review inference view: {view}")
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array((0.485, 0.456, 0.406), dtype=np.float32).reshape(1, 1, 3)
    std = np.array((0.229, 0.224, 0.225), dtype=np.float32).reshape(1, 1, 3)
    tensor = (rgb - mean) / std
    return np.ascontiguousarray(tensor.transpose(2, 0, 1)[None, ...])


NPU_PROVIDER_ALIASES = {
    "amd": "VitisAIExecutionProvider",
    "vitis": "VitisAIExecutionProvider",
    "vitisai": "VitisAIExecutionProvider",
    "intel": "OpenVINOExecutionProvider",
    "openvino": "OpenVINOExecutionProvider",
    "huawei": "CANNExecutionProvider",
    "ascend": "CANNExecutionProvider",
    "cann": "CANNExecutionProvider",
    "qualcomm": "QNNExecutionProvider",
    "qnn": "QNNExecutionProvider",
}
NPU_PROVIDER_PRIORITY = (
    "VitisAIExecutionProvider",
    "OpenVINOExecutionProvider",
    "CANNExecutionProvider",
    "QNNExecutionProvider",
)


def select_npu_provider(available: Sequence[str], requested: str = "auto") -> str:
    normalized = requested.strip()
    if normalized.lower() not in {"", "auto"}:
        provider = NPU_PROVIDER_ALIASES.get(normalized.lower(), normalized)
        if provider not in available:
            raise RuntimeError(
                f"Requested NPU provider {provider!r} is unavailable. "
                f"Available providers: {list(available)}"
            )
        return provider
    for provider in NPU_PROVIDER_PRIORITY:
        if provider in available:
            return provider
    raise RuntimeError(
        "No supported NPU execution provider is available. "
        f"Available providers: {list(available)}"
    )


def npu_provider_options(provider: str, model_path: Path) -> Dict[str, str]:
    options: Dict[str, str] = {}
    if provider == "VitisAIExecutionProvider":
        cache_dir = Path(
            os.getenv("FALL_NPU_CACHE", str(model_path.parent / "npu_cache"))
        ).resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        options.update(
            {
                "cache_dir": str(cache_dir),
                "cache_key": model_path.stem,
                "enable_cache_file_io_in_mem": "0",
            }
        )
        if "int8" in model_path.stem.lower():
            options["target"] = "X2"
    elif provider == "OpenVINOExecutionProvider":
        options["device_type"] = os.getenv("FALL_OPENVINO_DEVICE", "NPU")
    elif provider == "CANNExecutionProvider":
        options["device_id"] = os.getenv("FALL_CANN_DEVICE_ID", "0")
    elif provider == "QNNExecutionProvider":
        default_backend = "QnnHtp.dll" if sys.platform == "win32" else "libQnnHtp.so"
        options["backend_path"] = os.getenv("FALL_QNN_BACKEND", default_backend)

    raw_options = os.getenv("FALL_NPU_PROVIDER_OPTIONS", "").strip()
    if raw_options:
        try:
            overrides = json.loads(raw_options)
        except json.JSONDecodeError as exc:
            raise RuntimeError("FALL_NPU_PROVIDER_OPTIONS must be valid JSON") from exc
        if not isinstance(overrides, dict):
            raise RuntimeError("FALL_NPU_PROVIDER_OPTIONS must be a JSON object")
        options.update({str(key): str(value) for key, value in overrides.items()})
    return options


class OnnxRuntimeNpuReviewBackend(ReviewBackend):
    """Portable NPU backend using a selected ONNX Runtime execution provider."""

    def __init__(
        self,
        model_path: Path,
        requested_provider: str = "auto",
        inference_profile: str = "single",
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("ONNX Runtime is unavailable in this environment") from exc
        available = ort.get_available_providers()
        self.provider_name = select_npu_provider(available, requested_provider)
        self.provider_options = npu_provider_options(self.provider_name, model_path)
        session_options = ort.SessionOptions()
        strict = os.getenv("FALL_NPU_STRICT", "0").strip().lower() in {"1", "true", "yes"}
        providers = [self.provider_name]
        provider_options = [self.provider_options]
        if strict:
            session_options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        elif "CPUExecutionProvider" in available:
            providers.append("CPUExecutionProvider")
            provider_options.append({})
        try:
            self.session = ort.InferenceSession(
                str(model_path),
                sess_options=session_options,
                providers=providers,
                provider_options=provider_options,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize {self.provider_name}: {exc}"
            ) from exc
        input_meta = self.session.get_inputs()[0]
        self.input_name = input_meta.name
        self.input_size = int(input_meta.shape[-1]) if isinstance(input_meta.shape[-1], int) else 224
        self.inference_profile = inference_profile
        self.inference_views = review_inference_views(inference_profile)
        self.runtime_name = self.provider_name

    def warmup(self, roi_size: int, iterations: int = 10) -> None:
        dummy = np.zeros((roi_size, roi_size, 3), dtype=np.uint8)
        for _ in range(iterations):
            self.infer(dummy, SkeletonFeatures())

    def infer(self, roi: np.ndarray, features: SkeletonFeatures) -> np.ndarray:
        outputs = [
            np.asarray(
                self.session.run(
                    None,
                    {self.input_name: preprocess_review_roi(roi, self.input_size, view)},
                )[0],
                dtype=np.float32,
            ).reshape(-1)
            for view in self.inference_views
        ]
        output = np.mean(outputs, axis=0, dtype=np.float32)
        if output.size != len(REVIEW_CLASSES):
            raise RuntimeError(
                f"Expected {len(REVIEW_CLASSES)} NPU outputs, got {output.size}."
            )
        if np.all(output >= 0.0) and abs(float(np.sum(output)) - 1.0) <= 0.02:
            return output / max(float(np.sum(output)), 1e-9)
        return softmax(output)


class VitisAiNpuReviewBackend(OnnxRuntimeNpuReviewBackend):
    """Backward-compatible AMD Ryzen AI backend name."""

    def __init__(self, model_path: Path) -> None:
        super().__init__(model_path, "VitisAIExecutionProvider")


class NpuWorker:
    def __init__(self, backend: ReviewBackend, max_queue: int = 32) -> None:
        self.backend = backend
        self.tasks: "queue.Queue[Optional[ReviewTask]]" = queue.Queue(maxsize=max_queue)
        self.results: "queue.Queue[ReviewResult]" = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="review-worker", daemon=True)
        self._thread.start()

    def submit(self, task: ReviewTask) -> None:
        self.tasks.put(task, timeout=2.0)

    def _run(self) -> None:
        while True:
            task = self.tasks.get()
            try:
                if task is None:
                    return
                started = time.perf_counter()
                probabilities = self.backend.infer(task.roi, task.features)
                latency_ms = (time.perf_counter() - started) * 1000.0
                self.results.put(
                    ReviewResult(task.event_id, task.sample_index, probabilities, latency_ms)
                )
            except Exception:
                LOG.exception("Review inference failed")
            finally:
                self.tasks.task_done()

    def drain(self) -> Iterable[ReviewResult]:
        while True:
            try:
                yield self.results.get_nowait()
            except queue.Empty:
                return

    def wait(self) -> None:
        self.tasks.join()

    def close(self) -> None:
        self.tasks.put(None)
        self.tasks.join()
        self._thread.join(timeout=2.0)


class TemporalAggregator:
    def compute(self, event: CandidateEvent) -> float:
        if not event.results:
            return 0.0
        ordered = sorted(event.results.values(), key=lambda result: result.sample_index)
        fall_probs = np.array([result.probabilities[4] for result in ordered], dtype=np.float32)
        top_k = np.sort(fall_probs)[-min(3, fall_probs.size) :]
        top_mean = float(np.mean(top_k))

        reviewed_features = [event.frames[result.sample_index].features for result in ordered]
        rapid = max(
            max(clamp01(feature.center_drop / 0.25), clamp01(feature.torso_angle_delta / 55.0))
            for feature in reviewed_features
        )
        low = max(clamp01(feature.low_duration_s / 1.0) for feature in reviewed_features)
        normal = float(
            np.mean(
                [
                    max(result.probabilities[1], result.probabilities[2], result.probabilities[3])
                    for result in ordered
                ]
            )
        )
        return clamp01(0.55 * top_mean + 0.20 * rapid + 0.25 * low - 0.15 * normal)


class FallStateMachine:
    def __init__(
        self,
        config: Config,
        temporal_adapter: Optional[EventTemporalAdapter] = None,
    ) -> None:
        self.config = config
        self.temporal_adapter = temporal_adapter
        self.legacy_aggregator = TemporalAggregator()

    def _compute_confidence(self, event: CandidateEvent) -> float:
        """按显式策略融合原聚合器与可选时序后端。

        未注入适配器、窗口未就绪或后端属于 heuristic fallback 时，继续
        使用原有事件聚合结果。只有显式标记为非回退的后端能够覆盖置信度。
        """

        legacy_confidence = self.legacy_aggregator.compute(event)
        if self.temporal_adapter is None:
            return legacy_confidence

        decision = self.temporal_adapter.evaluate(event)
        if decision is None:
            return legacy_confidence

        applied = not decision.is_fallback
        event.temporal_decision = {
            "backend_name": decision.backend_name,
            "is_fallback": decision.is_fallback,
            "fall_probability": round(decision.fall_probability, 6),
            "applied_to_state_machine": applied,
        }
        return decision.fall_probability if applied else legacy_confidence

    def update(self, event: CandidateEvent, now_s: float) -> List[EventState]:
        changes: List[EventState] = []
        elapsed = now_s - event.trigger_time_s
        reviewed = len(event.results)
        event.confidence = self._compute_confidence(event)

        if (
            event.state == EventState.SUSPECTED
            and reviewed >= 3
            and event.confidence >= self.config.pre_alarm_threshold
        ):
            if event.transition(EventState.PRE_ALARM, now_s, "multi-frame review exceeded pre-alarm threshold"):
                changes.append(EventState.PRE_ALARM)

        if event.state == EventState.PRE_ALARM and elapsed >= self.config.confirm_after_s:
            fall_votes = sum(result.probabilities[4] >= 0.50 for result in event.results.values())
            low_duration = max((sample.features.low_duration_s for sample in event.frames), default=0.0)
            if (
                event.confidence >= self.config.confirm_threshold
                and (low_duration >= 0.60 or fall_votes >= 2)
            ):
                if event.transition(EventState.CONFIRMED, now_s, "fall process followed by persistent low state"):
                    changes.append(EventState.CONFIRMED)

        if (
            event.state == EventState.SUSPECTED
            and elapsed >= self.config.dismiss_after_s
            and reviewed >= 3
            and event.confidence < self.config.pre_alarm_threshold
        ):
            event.dismissed = True
            if event.transition(EventState.COOLDOWN, now_s, "review rejected candidate"):
                changes.append(EventState.COOLDOWN)
        return changes


class EventLogger:
    def __init__(self, output_dir: Path, save_frames: bool) -> None:
        self.output_dir = output_dir
        self.save_frames = save_frames

    def finalize(self, event: CandidateEvent) -> Path:
        event_dir = self.output_dir / event.event_id
        event_dir.mkdir(parents=True, exist_ok=True)
        latencies = [result.latency_ms for result in event.results.values()]
        frame_records = []
        for index, sample in enumerate(event.frames):
            result = event.results.get(index)
            record = {
                "index": index,
                "offset_s": round(sample.timestamp_s - event.trigger_time_s, 3),
                "features": asdict(sample.features),
                "review_probabilities": (
                    {name: float(result.probabilities[i]) for i, name in enumerate(REVIEW_CLASSES)}
                    if result is not None
                    else None
                ),
                "latency_ms": round(result.latency_ms, 3) if result is not None else None,
            }
            frame_records.append(record)
            if self.save_frames:
                cv2.imwrite(str(event_dir / f"frame-{index:02d}.jpg"), sample.roi)

        payload = {
            "event_id": event.event_id,
            "track_id": event.track_id,
            "trigger_time_s": event.trigger_time_s,
            "final_state": event.state.value,
            "dismissed": event.dismissed,
            "event_confidence": round(event.confidence, 5),
            "frame_count": len(event.frames),
            "reviewed_frame_count": len(event.results),
            "review_latency_ms": {
                "mean": round(float(np.mean(latencies)), 3) if latencies else None,
                "p95": round(float(np.percentile(latencies, 95)), 3) if latencies else None,
                "max": round(float(np.max(latencies)), 3) if latencies else None,
            },
            "transitions": event.transitions,
            "frames": frame_records,
        }
        if event.temporal_decision is not None:
            payload["temporal_decision"] = event.temporal_decision
        path = event_dir / "event.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path


class FallDetectionEngine:
    def __init__(
        self,
        config: Config,
        pose_backend: PoseBackend,
        review_backend: ReviewBackend,
        event_logger: EventLogger,
        temporal_adapter: Optional[EventTemporalAdapter] = None,
    ) -> None:
        self.config = config
        self.pose_backend = pose_backend
        self.extractor = SkeletonFeatureExtractor(config.pose_fps)
        self.scorer = TriggerScorer()
        self.trigger = TriggerHysteresis(config)
        self.ring = EventRingBuffer(config)
        self.review_worker = NpuWorker(review_backend)
        self.state_machine = FallStateMachine(config, temporal_adapter)
        self.event_logger = event_logger
        self.active_event: Optional[CandidateEvent] = None
        self.cooldown_until_s = -1e9
        self.last_detection: Optional[PoseDetection] = None
        self.last_features = SkeletonFeatures()
        self.last_trigger_score = 0.0
        self.last_pose_run_s = -1e9
        self.last_detection_seen_s = -1e9
        self.current_state = EventState.NORMAL
        self.last_event_path: Optional[Path] = None

    def _submit_sample(self, event: CandidateEvent, sample: BufferedSample) -> None:
        if len(event.frames) >= self.config.buffer_slots:
            return
        event.frames.append(sample)
        index = len(event.frames) - 1
        self.review_worker.submit(ReviewTask(event.event_id, index, sample.roi, sample.features))

    def _start_event(
        self,
        timestamp_s: float,
        frame: np.ndarray,
        detection: PoseDetection,
        features: SkeletonFeatures,
    ) -> None:
        self.ring.maybe_add(timestamp_s, frame, detection, features, force=True)
        event = CandidateEvent(
            event_id=f"fall-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}",
            track_id=detection.track_id,
            trigger_time_s=timestamp_s,
        )
        event.transitions.append({"state": EventState.SUSPECTED.value, "offset_s": 0.0, "reason": "CPU trigger"})
        for sample in self.ring.select_pre_event(timestamp_s):
            self._submit_sample(event, sample)
        self.active_event = event
        self.current_state = EventState.SUSPECTED
        LOG.warning("Candidate event %s triggered, history frames=%d", event.event_id, len(event.frames))

    def _collect_post_event(
        self,
        timestamp_s: float,
        frame: np.ndarray,
        detection: PoseDetection,
        features: SkeletonFeatures,
    ) -> None:
        event = self.active_event
        if event is None:
            return
        elapsed = timestamp_s - event.trigger_time_s
        if event.next_post_index < len(POST_EVENT_OFFSETS):
            target = POST_EVENT_OFFSETS[event.next_post_index]
            if elapsed >= target:
                sample = BufferedSample(
                    timestamp_s=timestamp_s,
                    roi=crop_person_roi(
                        frame,
                        detection.bbox,
                        self.config.roi_size,
                        self.config.roi_margin,
                    ).copy(),
                    features=features,
                )
                self._submit_sample(event, sample)
                event.next_post_index += 1
        if elapsed >= self.config.event_end_s and event.next_post_index >= len(POST_EVENT_OFFSETS):
            event.capture_complete = True

    def _drain_results(self, timestamp_s: float) -> None:
        event = self.active_event
        for result in self.review_worker.drain():
            if event is None or result.event_id != event.event_id:
                continue
            event.results[result.sample_index] = result
        if event is None:
            return
        changes = self.state_machine.update(event, timestamp_s)
        for state in changes:
            self.current_state = state
            if state == EventState.PRE_ALARM:
                LOG.warning("PRE-ALARM %s confidence=%.3f", event.event_id, event.confidence)
            elif state == EventState.CONFIRMED and not event.alarm_sent:
                event.alarm_sent = True
                LOG.error("CONFIRMED FALL %s confidence=%.3f", event.event_id, event.confidence)
            elif state == EventState.COOLDOWN:
                LOG.info("Candidate %s dismissed confidence=%.3f", event.event_id, event.confidence)

    def _try_finalize_event(self, timestamp_s: float, force: bool = False) -> None:
        event = self.active_event
        if event is None:
            return
        all_reviewed = len(event.results) >= len(event.frames)
        if not force and not (event.capture_complete and all_reviewed):
            return
        if event.state not in (EventState.CONFIRMED, EventState.COOLDOWN):
            event.dismissed = event.state != EventState.CONFIRMED
            event.transition(
                EventState.COOLDOWN,
                timestamp_s,
                "event window completed without confirmation",
            )
        path = self.event_logger.finalize(event)
        self.last_event_path = path
        LOG.info("Event archived: %s", path)
        self.active_event = None
        self.current_state = EventState.COOLDOWN
        self.cooldown_until_s = timestamp_s + self.config.cooldown_s

    def process(self, frame: np.ndarray, timestamp_s: float) -> np.ndarray:
        pose_interval = 1.0 / max(self.config.pose_fps, 1e-6)
        detection = self.last_detection
        features = self.last_features

        if timestamp_s - self.last_pose_run_s >= pose_interval:
            detections = self.pose_backend.infer(frame, timestamp_s)
            self.last_pose_run_s = timestamp_s
            fresh_detection = max(detections, key=lambda item: item.bbox.area) if detections else None
            if fresh_detection is not None:
                detection = fresh_detection
                self.last_detection = detection
                self.last_detection_seen_s = timestamp_s
                features = self.extractor.update(detection, timestamp_s)
                self.last_features = features
                self.last_trigger_score = self.scorer.compute(features)
                self.ring.maybe_add(timestamp_s, frame, detection, features)

                if self.active_event is None and timestamp_s >= self.cooldown_until_s:
                    fallback = (
                        features.mean_keypoint_confidence < self.config.low_confidence_threshold
                        and features.motion_score >= self.config.motion_fallback_threshold
                        and (features.center_drop >= 0.10 or features.bbox_ratio >= 0.90)
                    )
                    if self.trigger.update(self.last_trigger_score) or fallback:
                        self._start_event(timestamp_s, frame, detection, features)

                if self.active_event is not None:
                    self._collect_post_event(timestamp_s, frame, detection, features)
            elif self.active_event is not None and self.last_detection is not None:
                # A fallen person can become static and disappear from a
                # motion/pose backend. Keep sampling the last reliable ROI for
                # the bounded event window, but explicitly mark pose quality
                # as unavailable so downstream logic cannot treat it as fresh.
                detection = self.last_detection
                stale_for = max(0.0, timestamp_s - self.last_detection_seen_s)
                low_duration = self.last_features.low_duration_s
                if low_duration > 0.0:
                    low_duration += stale_for
                features = replace(
                    self.last_features,
                    low_duration_s=low_duration,
                    mean_keypoint_confidence=0.0,
                    visible_joint_ratio=0.0,
                    motion_score=0.0,
                )
                self._collect_post_event(timestamp_s, frame, detection, features)
            elif timestamp_s - self.last_detection_seen_s > 1.5:
                detection = None
                self.last_detection = None

        self._drain_results(timestamp_s)
        self._try_finalize_event(timestamp_s)
        if self.active_event is None and self.current_state == EventState.COOLDOWN:
            if timestamp_s >= self.cooldown_until_s:
                self.current_state = EventState.NORMAL
        return self.annotate(frame.copy(), detection, features)

    def annotate(
        self,
        frame: np.ndarray,
        detection: Optional[PoseDetection],
        features: SkeletonFeatures,
    ) -> np.ndarray:
        height, width = frame.shape[:2]
        state_color = {
            EventState.NORMAL: (50, 200, 50),
            EventState.SUSPECTED: (0, 215, 255),
            EventState.PRE_ALARM: (0, 140, 255),
            EventState.CONFIRMED: (0, 0, 255),
            EventState.COOLDOWN: (180, 180, 180),
        }[self.current_state]
        if detection is not None:
            x1, y1, x2, y2 = detection.bbox.pixels(frame, margin=0.0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), state_color, 2)
            for first, second in SKELETON_EDGES:
                if first not in detection.keypoints or second not in detection.keypoints:
                    continue
                a, b = detection.keypoints[first], detection.keypoints[second]
                if min(a.confidence, b.confidence) < 0.20:
                    continue
                cv2.line(
                    frame,
                    (int(a.x * width), int(a.y * height)),
                    (int(b.x * width), int(b.y * height)),
                    (255, 180, 40),
                    2,
                )
            for point in detection.keypoints.values():
                if point.confidence >= 0.20:
                    cv2.circle(frame, (int(point.x * width), int(point.y * height)), 3, (255, 255, 0), -1)

        panel_lines = [
            f"State: {self.current_state.value}",
            f"CPU score: {self.last_trigger_score:.3f}",
            f"Torso angle: {features.torso_angle_deg:.1f} deg",
            f"Drop: {features.center_drop:.2f}  Ratio: {features.bbox_ratio:.2f}",
            f"Low duration: {features.low_duration_s:.1f}s  Pose conf: {features.mean_keypoint_confidence:.2f}",
        ]
        if self.active_event is not None:
            panel_lines.append(
                f"Event: {len(self.active_event.results)}/{len(self.active_event.frames)} reviewed  "
                f"C={self.active_event.confidence:.3f}"
            )
        overlay = frame.copy()
        cv2.rectangle(overlay, (8, 8), (min(width - 8, 620), 28 + len(panel_lines) * 24), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0.0, frame)
        for index, line in enumerate(panel_lines):
            cv2.putText(
                frame,
                line,
                (18, 34 + index * 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                state_color if index == 0 else (235, 235, 235),
                1,
                cv2.LINE_AA,
            )
        return frame

    def flush(self, timestamp_s: float) -> None:
        self.review_worker.wait()
        self._drain_results(timestamp_s)
        self._try_finalize_event(timestamp_s, force=True)

    def close(self) -> None:
        self.review_worker.close()
        self.pose_backend.close()


def create_pose_backend(name: str) -> PoseBackend:
    motion = MotionBoxPoseBackend()
    if name == "motion":
        LOG.warning("Using motion-box pseudo pose backend; install MediaPipe for real landmarks")
        return motion
    if name == "mediapipe":
        return HybridPoseBackend(MediaPipePoseBackend(), motion)
    try:
        backend = MediaPipePoseBackend()
        LOG.info("Using MediaPipe CPU pose backend with motion fallback")
        return HybridPoseBackend(backend, motion)
    except RuntimeError:
        LOG.warning("MediaPipe unavailable; using motion-box pseudo pose backend")
        return motion


def create_review_backend(
    model: Optional[str],
    inference_profile: str = "single",
    policy: Optional[str] = None,
) -> ReviewBackend:
    if not model:
        if policy:
            raise ValueError("--review-policy requires --model")
        LOG.warning("No ONNX/NPU model supplied; using heuristic review backend")
        return HeuristicReviewBackend()

    path = Path(model).expanduser().resolve()
    device = os.getenv("FALL_REVIEW_DEVICE", "auto").strip().lower()
    configured_provider = os.getenv("FALL_NPU_PROVIDER", "auto").strip()
    provider_hint = (
        device if device not in {"auto", "npu", "cpu", "opencv"} else configured_provider
    )
    use_npu = device not in {"cpu", "opencv"}
    strict_request = device != "auto" or configured_provider.lower() not in {"", "auto"}
    backend: ReviewBackend | None = None
    if use_npu:
        try:
            npu_backend = OnnxRuntimeNpuReviewBackend(
                path,
                provider_hint,
                inference_profile,
            )
            LOG.info("Using NPU provider %s: %s", npu_backend.provider_name, path)
            backend = npu_backend
        except RuntimeError:
            if strict_request:
                raise
            LOG.info("NPU provider unavailable; using OpenCV reference backend")
    if backend is None:
        LOG.info("Using OpenCV ONNX reference review backend: %s", path)
        backend = OpenCvOnnxReviewBackend(
            path,
            inference_profile=inference_profile,
        )
    if policy:
        policy_path = Path(policy).expanduser().resolve()
        payload = load_nonfall_rejection_policy(
            policy_path,
            path,
            inference_profile,
        )
        threshold = float(payload["nonfall_threshold"])
        backend = NonfallRejectionReviewBackend(backend, threshold)
        LOG.info(
            "Using validation-selected non-fall rejection threshold %.6f: %s",
            threshold,
            policy_path,
        )
    return backend


def parse_source(value: str) -> Union[int, str]:
    return int(value) if value.isdigit() else value


def video_timestamp_s(capture: cv2.VideoCapture, is_camera: bool, started: float) -> float:
    if is_camera:
        return time.monotonic() - started
    timestamp_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
    if timestamp_ms > 0:
        return timestamp_ms / 1000.0
    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_index = capture.get(cv2.CAP_PROP_POS_FRAMES)
    return frame_index / fps if fps > 0 else time.monotonic() - started


def run_video(args: argparse.Namespace) -> int:
    config = Config()
    source = parse_source(args.source)
    is_camera = isinstance(source, int)
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        LOG.error("Unable to open source: %s", args.source)
        return 2
    ir_adapter = None
    if args.ir:
        ir_adapter = InfraredFrameAdapter(
            InfraredConfig(
                encoding=args.ir_encoding,
                sensor_min=args.ir_sensor_min,
                sensor_max=args.ir_sensor_max,
            )
        )

    pose_backend = create_pose_backend(args.pose_backend)
    review_backend = create_review_backend(
        args.model,
        args.review_inference_profile,
        args.review_policy,
    )
    started_warmup = time.perf_counter()
    review_backend.warmup(config.roi_size, 10)
    LOG.info("Review backend warmed up in %.1fms", (time.perf_counter() - started_warmup) * 1000.0)
    event_logger = EventLogger(Path(args.events_dir), args.save_event_frames)
    engine = FallDetectionEngine(config, pose_backend, review_backend, event_logger)

    writer: Optional[cv2.VideoWriter] = None
    started = time.monotonic()
    last_timestamp = 0.0
    processed = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            timestamp_s = video_timestamp_s(capture, is_camera, started)
            last_timestamp = timestamp_s
            if args.max_seconds is not None and timestamp_s >= args.max_seconds:
                break
            if ir_adapter is not None:
                frame = ir_adapter.apply(frame)

            annotated = engine.process(frame, timestamp_s)
            processed += 1
            if args.output:
                if writer is None:
                    fps = capture.get(cv2.CAP_PROP_FPS)
                    if fps <= 0 or fps > 240:
                        fps = 25.0
                    output_path = Path(args.output).expanduser().resolve()
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(
                        str(output_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        (annotated.shape[1], annotated.shape[0]),
                    )
                    if not writer.isOpened():
                        raise RuntimeError(f"Unable to create output video: {output_path}")
                writer.write(annotated)

            if not args.no_display:
                cv2.imshow("CPU-NPU Fall Detection MVP", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
    finally:
        try:
            engine.flush(last_timestamp)
        finally:
            engine.close()
            capture.release()
            if writer is not None:
                writer.release()
            cv2.destroyAllWindows()

    LOG.info("Processed %d frames", processed)
    if engine.last_event_path:
        LOG.info("Last event log: %s", engine.last_event_path)
    return 0


def synthetic_features(
    angle: float,
    ratio: float,
    drop: float,
    angle_delta: float,
    low_duration: float,
) -> SkeletonFeatures:
    return SkeletonFeatures(
        torso_angle_deg=angle,
        torso_angle_delta=angle_delta,
        bbox_ratio=ratio,
        center_drop=drop,
        hip_velocity_y=drop,
        height_loss=min(drop, 0.6),
        low_duration_s=low_duration,
        mean_keypoint_confidence=0.9,
        visible_joint_ratio=1.0,
        motion_score=0.8,
    )


def run_self_test() -> int:
    config = Config()
    image = np.zeros((config.roi_size, config.roi_size, 3), dtype=np.uint8)

    ring = EventRingBuffer(config)
    detection = PoseDetection(
        track_id=1,
        bbox=BBox(0.3, 0.1, 0.25, 0.75),
        keypoints=MotionBoxPoseBackend._pseudo_keypoints(BBox(0.3, 0.1, 0.25, 0.75), False, 0.9),
        confidence=0.9,
    )
    for index in range(30):
        ring.maybe_add(index * 0.5, image, detection, synthetic_features(5, 0.35, 0, 0, 0))
    assert len(ring.samples) == 21, "ring buffer must have a fixed 21-slot bound"
    selected = ring.select_pre_event(14.5)
    assert 6 <= len(selected) <= 11, "pre-event sampler returned an invalid count"

    scorer = TriggerScorer()
    hysteresis = TriggerHysteresis(config)
    upright = synthetic_features(5, 0.35, 0.0, 0.0, 0.0)
    falling = synthetic_features(82, 1.4, 0.55, 80.0, 1.2)
    assert scorer.compute(upright) < config.low_threshold
    trigger_results = [hysteresis.update(scorer.compute(falling)) for _ in range(config.high_frames)]
    assert trigger_results[-1], "high-risk sequence did not trigger"

    backend = HeuristicReviewBackend()
    probabilities = backend.infer(image, falling)
    assert probabilities.shape == (5,)
    assert abs(float(np.sum(probabilities)) - 1.0) < 1e-5
    assert int(np.argmax(probabilities)) == 4, "heuristic review did not classify a fall"

    event = CandidateEvent("self-test", 1, 0.0)
    for index in range(5):
        sample = BufferedSample(float(index) * 0.3, image.copy(), falling)
        event.frames.append(sample)
        event.results[index] = ReviewResult("self-test", index, backend.infer(image, falling), 1.0)
    machine = FallStateMachine(config)
    changes = machine.update(event, 0.4)
    assert EventState.PRE_ALARM in changes, "state machine did not enter PRE_ALARM"
    changes = machine.update(event, 1.2)
    assert EventState.CONFIRMED in changes, "state machine did not confirm the event"
    assert event.confidence >= config.confirm_threshold

    print("SELF-TEST PASS")
    print(f"ring_slots={len(ring.samples)} pre_event_samples={len(selected)}")
    print(f"upright_score={scorer.compute(upright):.3f} fall_score={scorer.compute(falling):.3f}")
    print(f"fall_probability={probabilities[4]:.3f} event_confidence={event.confidence:.3f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Single-file CPU-NPU cascade fall-detection MVP",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--source", default="0", help="Camera index or video path")
    parser.add_argument(
        "--pose-backend",
        choices=("auto", "mediapipe", "motion"),
        default="auto",
        help="CPU pose backend",
    )
    parser.add_argument("--model", help="Optional five-class ONNX review model")
    parser.add_argument(
        "--review-inference-profile",
        choices=REVIEW_INFERENCE_PROFILES,
        default="single",
        help="Review-model preprocessing and view-ensemble profile",
    )
    parser.add_argument(
        "--review-policy",
        help="Validation-selected non-fall rejection policy JSON",
    )
    parser.add_argument(
        "--ir",
        action="store_true",
        help="Treat input as a real IR stream and apply the shared IR preprocessing contract",
    )
    parser.add_argument(
        "--ir-encoding",
        choices=("monochrome", "pseudocolor"),
        default="monochrome",
        help="Encoding supplied by the IR sensor or video container",
    )
    parser.add_argument("--ir-sensor-min", type=float)
    parser.add_argument("--ir-sensor-max", type=float)
    parser.add_argument("--no-display", action="store_true", help="Disable the OpenCV preview window")
    parser.add_argument("--output", help="Optional annotated MP4 output path")
    parser.add_argument("--events-dir", default="events", help="Event JSON output directory")
    parser.add_argument("--save-event-frames", action="store_true", help="Save selected event ROI images")
    parser.add_argument("--max-seconds", type=float, help="Stop after this video/camera timestamp")
    parser.add_argument("--self-test", action="store_true", help="Run deterministic component tests")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    if args.self_test:
        return run_self_test()
    return run_video(args)


if __name__ == "__main__":
    sys.exit(main())
