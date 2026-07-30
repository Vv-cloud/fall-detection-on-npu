from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import cv2

from fall_detection_mvp import (
    Config,
    EventLogger,
    FallDetectionEngine,
    create_pose_backend,
    create_review_backend,
)


ProgressCallback = Callable[[float, str, str, str], bool]


class AnalysisCancelled(RuntimeError):
    pass


@dataclass(slots=True)
class AnalysisResult:
    output_filename: str
    source: Dict[str, Any]
    summary: Dict[str, Any]
    events: list[Dict[str, Any]]
    runtime: Dict[str, Any]


def _create_writer(job_dir: Path, fps: float, width: int, height: int) -> tuple[cv2.VideoWriter, Path]:
    candidates = (
        (job_dir / "annotated.webm", "VP80"),
        (job_dir / "annotated.mp4", "mp4v"),
    )
    for output_path, codec in candidates:
        writer = cv2.VideoWriter(
            str(output_path), cv2.VideoWriter_fourcc(*codec), fps, (width, height)
        )
        if writer.isOpened():
            return writer, output_path
        writer.release()
    raise RuntimeError("No supported video encoder is available")


def _load_events(events_dir: Path, job_dir: Path) -> list[Dict[str, Any]]:
    events: list[Dict[str, Any]] = []
    for path in sorted(events_dir.glob("*/event.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        relative = path.relative_to(job_dir).as_posix()
        events.append(
            {
                "event_id": payload["event_id"],
                "final_state": payload["final_state"],
                "dismissed": payload["dismissed"],
                "confidence": payload["event_confidence"],
                "trigger_time_s": round(float(payload["trigger_time_s"]), 2),
                "frame_count": payload["frame_count"],
                "reviewed_frame_count": payload["reviewed_frame_count"],
                "transitions": payload["transitions"],
                "review_latency_ms": payload["review_latency_ms"],
                "json_filename": relative,
            }
        )
    return events


class VideoProcessor:
    def __init__(
        self,
        pose_backend: str = "auto",
        model_path: Optional[str] = None,
        review_inference_profile: str = "single",
        review_policy: Optional[str] = None,
    ) -> None:
        self.pose_backend_name = pose_backend
        self.model_path = model_path
        self.review_inference_profile = review_inference_profile
        self.review_policy = review_policy

    def _create_review_backend(self):
        return create_review_backend(
            self.model_path,
            self.review_inference_profile,
            self.review_policy,
        )

    def analyze(
        self,
        input_path: Path,
        job_dir: Path,
        progress: ProgressCallback,
    ) -> AnalysisResult:
        if not progress(3.0, "initializing", "Opening video", "NORMAL"):
            raise AnalysisCancelled()
        capture = cv2.VideoCapture(str(input_path))
        if not capture.isOpened():
            raise ValueError("OpenCV could not decode this video")

        source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or fps > 240:
            fps = 25.0
        duration_s = total_frames / fps if total_frames > 0 else 0.0

        max_output_width = 1280
        scale = min(1.0, max_output_width / max(source_width, 1))
        output_width = max(2, int(source_width * scale) // 2 * 2)
        output_height = max(2, int(source_height * scale) // 2 * 2)
        writer, output_path = _create_writer(job_dir, fps, output_width, output_height)

        config = Config()
        pose = create_pose_backend(self.pose_backend_name)
        review = self._create_review_backend()
        warmup_started = time.perf_counter()
        review.warmup(config.roi_size, 10)
        warmup_ms = (time.perf_counter() - warmup_started) * 1000.0
        events_dir = job_dir / "events"
        engine = FallDetectionEngine(config, pose, review, EventLogger(events_dir, False))

        processed = 0
        last_timestamp_s = 0.0
        started = time.perf_counter()
        last_callback_at = -1e9
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frame_index = int(capture.get(cv2.CAP_PROP_POS_FRAMES))
                timestamp_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
                last_timestamp_s = timestamp_ms / 1000.0 if timestamp_ms > 0 else frame_index / fps

                annotated = engine.process(frame, last_timestamp_s)
                if (annotated.shape[1], annotated.shape[0]) != (output_width, output_height):
                    annotated = cv2.resize(
                        annotated, (output_width, output_height), interpolation=cv2.INTER_AREA
                    )
                writer.write(annotated)
                processed += 1

                wall_now = time.perf_counter()
                if wall_now - last_callback_at >= 0.20 or processed == total_frames:
                    ratio = processed / total_frames if total_frames > 0 else 0.0
                    percent = min(96.0, 5.0 + ratio * 91.0)
                    state = engine.current_state.value
                    stage = "candidate_review" if engine.active_event else "screening"
                    message = (
                        "Reviewing a suspected fall event"
                        if engine.active_event
                        else "Running CPU screening"
                    )
                    if not progress(percent, stage, message, state):
                        raise AnalysisCancelled()
                    last_callback_at = wall_now
        finally:
            try:
                engine.flush(last_timestamp_s)
            finally:
                engine.close()
                capture.release()
                writer.release()

        if not progress(98.0, "finalizing", "Preparing results", engine.current_state.value):
            raise AnalysisCancelled()
        analysis_seconds = time.perf_counter() - started
        events = _load_events(events_dir, job_dir)
        confirmed = [event for event in events if event["final_state"] == "CONFIRMED"]
        max_confidence = max((float(event["confidence"]) for event in events), default=0.0)
        source = {
            "width": source_width,
            "height": source_height,
            "fps": round(fps, 3),
            "duration_s": round(duration_s, 3),
            "frames": total_frames,
        }
        summary = {
            "frames_processed": processed,
            "events_detected": len(events),
            "confirmed_falls": len(confirmed),
            "max_confidence": round(max_confidence, 4),
            "analysis_seconds": round(analysis_seconds, 3),
            "realtime_factor": (
                round(duration_s / analysis_seconds, 2) if analysis_seconds > 0 and duration_s > 0 else None
            ),
        }
        runtime = {
            "pose_backend": type(pose).__name__,
            "review_backend": getattr(review, "runtime_name", type(review).__name__),
            "execution_provider": getattr(review, "provider_name", None),
            "review_warmup_ms": round(warmup_ms, 3),
            "output_codec": output_path.suffix.lstrip("."),
        }
        return AnalysisResult(output_path.name, source, summary, events, runtime)
