from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, Sequence

import cv2
import numpy as np

from evaluation.classifier_accuracy import (
    normalize_manifest_image_path,
    verify_preparation_report,
)
from fall_detection_mvp import REVIEW_CLASSES


DETECTION_SCHEMA = "phasefall-person-detection-v1"
CHECKPOINT_SCHEMA = "phasefall-person-detection-checkpoint-v1"
DETECTION_FIELDS = (
    "image",
    "source_image_sha256",
    "category",
    "x1",
    "y1",
    "x2",
    "y2",
    "image_width",
    "image_height",
    "confidence",
    "track_id",
    "coordinate_space",
    "detector",
    "detector_version",
    "model_sha256",
)
SHA256_CHARS = frozenset("0123456789abcdef")


class DetectionLike(Protocol):
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float


class DetectorLike(Protocol):
    model_sha256: str
    model_metadata: dict[str, Any]
    runtime_metadata: dict[str, Any]

    def detect(self, frame_bgr: np.ndarray) -> Sequence[DetectionLike]:
        ...


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in SHA256_CHARS for character in value.casefold())
    )


def _reference_path(path: Path, report_parent: Path) -> str:
    """优先记录相对报告目录的路径，跨盘符时才保留绝对路径。"""

    try:
        return Path(
            os.path.relpath(path.resolve(), report_parent.resolve())
        ).as_posix()
    except ValueError:
        return str(path.resolve())


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    for attempt in range(10):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.05 * (attempt + 1))


def _write_job_state(
    path: Path | None,
    *,
    status: str,
    started_at: str,
    details: dict[str, Any],
) -> None:
    if path is None:
        return
    _write_json_atomic(
        path,
        {
            "schema_version": "phasefall-background-job-v1",
            "job": "generate_person_detections",
            "status": status,
            "pid": os.getpid(),
            "started_at": started_at,
            "updated_at": utc_now(),
            **details,
        },
    )


def _class_counts(rows: Sequence[dict[str, str]], *, split: str) -> dict[str, int]:
    counts = {class_name: 0 for class_name in REVIEW_CLASSES}
    for line_number, row in enumerate(rows, start=2):
        raw_index = str(row.get("class_index", "")).strip()
        raw_name = str(row.get("class_name", "")).strip()
        try:
            class_index = int(raw_index)
        except ValueError as exc:
            raise ValueError(
                f"{split} manifest 第 {line_number} 行 class_index 无效"
            ) from exc
        if (
            str(class_index) != raw_index
            or not 0 <= class_index < len(REVIEW_CLASSES)
            or REVIEW_CLASSES[class_index] != raw_name
        ):
            raise ValueError(
                f"{split} manifest 第 {line_number} 行类别索引与名称不一致"
            )
        counts[raw_name] += 1
    return counts


def _read_source_manifest(
    data_root: Path,
    split: str,
    preparation_report: Path,
    *,
    require_formal_report: bool = True,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    manifest_path = data_root / f"{split}_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"找不到 {split} manifest：{manifest_path}")
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        required = {
            "image",
            "image_sha256",
            "class_index",
            "class_name",
        }
        missing = required - fields
        if missing:
            raise ValueError(
                f"{split} manifest 缺少字段：{sorted(missing)}"
            )
        rows: list[dict[str, str]] = []
        seen_images: set[str] = set()
        for line_number, raw_row in enumerate(reader, start=2):
            row = dict(raw_row)
            image = normalize_manifest_image_path(row.get("image"))
            image_key = image.casefold()
            if image_key in seen_images:
                raise ValueError(
                    f"{split} manifest 第 {line_number} 行 image 重复：{image}"
                )
            seen_images.add(image_key)
            image_sha256 = str(row.get("image_sha256", "")).strip().casefold()
            if not _is_sha256(image_sha256):
                raise ValueError(
                    f"{split} manifest 第 {line_number} 行 image_sha256 无效"
                )
            row["image"] = image
            row["image_sha256"] = image_sha256
            row["_split"] = split
            rows.append(row)
    if not rows:
        raise ValueError(f"{split} manifest 没有样本")

    manifest_hash = sha256_file(manifest_path)
    counts = _class_counts(rows, split=split)
    if require_formal_report:
        preparation_evidence = verify_preparation_report(
            preparation_report,
            manifest_path,
            manifest_hash,
            len(rows),
            counts,
            require_formal=True,
        )
        if preparation_evidence.get("split") != split:
            raise ValueError(
                f"数据准备报告划分不一致：请求 {split}，"
                f"报告 {preparation_evidence.get('split')}"
            )
    return rows, {
        "path": str(manifest_path.resolve()),
        "sha256": manifest_hash,
        "samples": len(rows),
        "image_hashes_verified": 0,
        "class_counts": counts,
    }


def _sample_rows(
    rows: Sequence[dict[str, str]],
    *,
    sample_per_class: int | None,
    limit: int | None,
) -> list[dict[str, str]]:
    selected = list(rows)
    if sample_per_class is not None:
        if sample_per_class <= 0:
            raise ValueError("sample_per_class 必须大于 0")
        groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
        for row in selected:
            groups[(row["_split"], row["class_name"])].append(row)
        sampled: list[dict[str, str]] = []
        for key in sorted(groups):
            candidates = sorted(
                groups[key],
                key=lambda item: hashlib.sha256(
                    item["image"].encode("utf-8")
                ).hexdigest(),
            )
            sampled.extend(candidates[:sample_per_class])
        selected = sampled
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit 必须大于 0")
        selected = selected[:limit]
    if not selected:
        raise ValueError("筛选后没有待检测图片")
    return selected


def _detector_metadata(detector: DetectorLike) -> tuple[dict[str, Any], dict[str, Any]]:
    model_metadata = getattr(detector, "model_metadata", {})
    runtime_metadata = getattr(detector, "runtime_metadata", {})
    if is_dataclass(model_metadata):
        model_metadata = asdict(model_metadata)
    if is_dataclass(runtime_metadata):
        runtime_metadata = asdict(runtime_metadata)
    if not isinstance(model_metadata, dict):
        raise TypeError("检测器 model_metadata 必须是字典或 dataclass")
    if not isinstance(runtime_metadata, dict):
        raise TypeError("检测器 runtime_metadata 必须是字典或 dataclass")
    return dict(model_metadata), dict(runtime_metadata)


def _checkpoint_identity(
    *,
    model_sha256: str,
    source_manifests: dict[str, dict[str, Any]],
    splits: Sequence[str],
    confidence_threshold: float,
    fallback_confidence_threshold: float | None,
    nms_iou_threshold: float,
    input_size: int,
    provider: str,
    selected_images: Sequence[str],
) -> dict[str, Any]:
    selection_hash = hashlib.sha256(
        ("\n".join(selected_images) + "\n").encode("utf-8")
    ).hexdigest()
    return {
        "model_sha256": model_sha256,
        "source_manifests": {
            split: {
                "sha256": source_manifests[split]["sha256"],
                "samples": source_manifests[split]["samples"],
            }
            for split in splits
        },
        "splits": list(splits),
        "confidence_threshold": confidence_threshold,
        "fallback_confidence_threshold": fallback_confidence_threshold,
        "nms_iou_threshold": nms_iou_threshold,
        "input_size": input_size,
        "provider": provider,
        "selected_images_sha256": selection_hash,
        "selected_images": len(selected_images),
    }


def _load_checkpoint(
    path: Path,
    expected_identity: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        first_line = handle.readline()
        if not first_line:
            raise ValueError("检测 checkpoint 为空")
        try:
            header = json.loads(first_line)
        except json.JSONDecodeError as exc:
            raise ValueError("检测 checkpoint 头不是有效 JSON") from exc
        if (
            not isinstance(header, dict)
            or header.get("schema_version") != CHECKPOINT_SCHEMA
            or header.get("kind") != "header"
            or header.get("identity") != expected_identity
        ):
            raise ValueError("检测 checkpoint 与本次模型、清单或阈值不一致")
        for line_number, line in enumerate(handle, start=2):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"检测 checkpoint 第 {line_number} 行不是有效 JSON"
                ) from exc
            if (
                not isinstance(item, dict)
                or item.get("kind") != "image"
                or not isinstance(item.get("image"), str)
            ):
                raise ValueError(
                    f"检测 checkpoint 第 {line_number} 行结构无效"
                )
            results[item["image"]] = item
    return results


def _open_checkpoint(
    path: Path,
    identity: dict[str, Any],
    *,
    resume: bool,
) -> tuple[Any, dict[str, dict[str, Any]]]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if resume and path.is_file():
        completed = _load_checkpoint(path, identity)
        return path.open("a", encoding="utf-8", newline="\n"), completed
    handle = path.open("w", encoding="utf-8", newline="\n")
    header = {
        "schema_version": CHECKPOINT_SCHEMA,
        "kind": "header",
        "created_at": utc_now(),
        "identity": identity,
    }
    handle.write(json.dumps(header, ensure_ascii=False, sort_keys=True) + "\n")
    handle.flush()
    os.fsync(handle.fileno())
    return handle, {}


def _validated_detections(
    detections: Sequence[DetectionLike],
    *,
    image_width: int,
    image_height: int,
) -> list[dict[str, float]]:
    normalized: list[dict[str, float]] = []
    for index, detection in enumerate(detections):
        try:
            values = {
                "x1": float(detection.x1),
                "y1": float(detection.y1),
                "x2": float(detection.x2),
                "y2": float(detection.y2),
                "confidence": float(detection.confidence),
            }
        except (AttributeError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"检测器第 {index} 个结果字段无效") from exc
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError(f"检测器第 {index} 个结果包含非有限数值")
        if not 0.0 <= values["confidence"] <= 1.0:
            raise ValueError(f"检测器第 {index} 个结果置信度越界")
        if (
            values["x1"] < 0.0
            or values["y1"] < 0.0
            or values["x2"] > image_width
            or values["y2"] > image_height
            or values["x2"] <= values["x1"]
            or values["y2"] <= values["y1"]
        ):
            raise ValueError(f"检测器第 {index} 个人体框超出原图或面积为 0")
        normalized.append(values)
    normalized.sort(
        key=lambda item: (
            -((item["x2"] - item["x1"]) * (item["y2"] - item["y1"])),
            -item["confidence"],
            item["x1"],
            item["y1"],
            item["x2"],
            item["y2"],
        )
    )
    return normalized


def _decode_verified_image(
    path: Path,
    expected_sha256: str,
) -> tuple[np.ndarray, str]:
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise FileNotFoundError(f"无法读取源图片：{path}") from exc
    actual_sha256 = hashlib.sha256(payload).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(f"源图片 SHA-256 与 manifest 不一致：{path}")
    frame = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"OpenCV 无法解码源图片：{path}")
    return frame, actual_sha256


def _format_number(value: float) -> str:
    return f"{value:.8f}".rstrip("0").rstrip(".")


def _distribution(values: Sequence[float]) -> dict[str, float | None]:
    """输出便于阈值复核的分布摘要；它不是 bbox 准确率替代品。"""

    if not values:
        return {
            "minimum": None,
            "p10": None,
            "median": None,
            "p90": None,
            "maximum": None,
            "mean": None,
        }
    array = np.asarray(values, dtype=np.float64)
    return {
        "minimum": round(float(array.min()), 8),
        "p10": round(float(np.percentile(array, 10)), 8),
        "median": round(float(np.percentile(array, 50)), 8),
        "p90": round(float(np.percentile(array, 90)), 8),
        "maximum": round(float(array.max()), 8),
        "mean": round(float(array.mean()), 8),
    }


def _quality_proxy(
    results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """汇总 ROI 将选中的最大面积框，供无空间真值时做异常筛查。"""

    selected_confidences: list[float] = []
    selected_area_ratios: list[float] = []
    detection_counts: list[int] = []
    for result in results.values():
        detections = result.get("detections")
        if result.get("error") is not None or not isinstance(detections, list):
            continue
        detection_counts.append(len(detections))
        if not detections:
            continue
        selected = max(
            detections,
            key=lambda item: (
                (float(item["x2"]) - float(item["x1"]))
                * (float(item["y2"]) - float(item["y1"])),
                float(item["confidence"]),
            ),
        )
        image_area = int(result["image_width"]) * int(result["image_height"])
        box_area = (
            (float(selected["x2"]) - float(selected["x1"]))
            * (float(selected["y2"]) - float(selected["y1"]))
        )
        selected_confidences.append(float(selected["confidence"]))
        selected_area_ratios.append(box_area / image_area)
    return {
        "purpose": "无空间真值时的异常筛查，不等同于 bbox 准确率",
        "roi_selection_rule": "largest-area-then-confidence",
        "selected_box_confidence": _distribution(selected_confidences),
        "selected_box_area_ratio": _distribution(selected_area_ratios),
        "detections_per_image": _distribution(
            [float(value) for value in detection_counts]
        ),
        "multi_detection_images": sum(value > 1 for value in detection_counts),
    }


def _write_detection_csv(
    path: Path,
    selected_rows: Sequence[dict[str, str]],
    results: dict[str, dict[str, Any]],
    *,
    detector_name: str,
    detector_version: str,
    model_sha256: str,
) -> tuple[int, int]:
    temporary = path.with_name(f"{path.name}.tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    row_count = 0
    images_with_detections = 0
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=DETECTION_FIELDS)
        writer.writeheader()
        for source_row in selected_rows:
            result = results.get(source_row["image"])
            if not result or result.get("error") is not None:
                continue
            detections = result.get("detections")
            if not isinstance(detections, list):
                raise ValueError(
                    f"checkpoint 缺少检测结果：{source_row['image']}"
                )
            if detections:
                images_with_detections += 1
            for track_index, detection in enumerate(detections):
                writer.writerow(
                    {
                        "image": source_row["image"],
                        "source_image_sha256": source_row["image_sha256"],
                        "category": "person",
                        "x1": _format_number(float(detection["x1"])),
                        "y1": _format_number(float(detection["y1"])),
                        "x2": _format_number(float(detection["x2"])),
                        "y2": _format_number(float(detection["y2"])),
                        "image_width": int(result["image_width"]),
                        "image_height": int(result["image_height"]),
                        "confidence": _format_number(
                            float(detection["confidence"])
                        ),
                        "track_id": str(track_index),
                        "coordinate_space": "pixel_xyxy",
                        "detector": detector_name,
                        "detector_version": detector_version,
                        "model_sha256": model_sha256,
                    }
                )
                row_count += 1
    os.replace(temporary, path)
    return row_count, images_with_detections


def generate_person_detections(
    *,
    data_root: Path,
    model_path: Path,
    output_path: Path,
    preparation_report: Path,
    splits: Sequence[str] = ("train", "val", "test"),
    confidence_threshold: float = 0.25,
    fallback_confidence_threshold: float | None = None,
    nms_iou_threshold: float = 0.45,
    input_size: int = 640,
    provider: str = "CPUExecutionProvider",
    sample_per_class: int | None = None,
    limit: int | None = None,
    checkpoint_path: Path | None = None,
    report_path: Path | None = None,
    job_state_path: Path | None = None,
    resume: bool = False,
    detector: DetectorLike | None = None,
    checkpoint_interval: int = 25,
    analysis_only: bool = False,
) -> dict[str, Any]:
    """在正式 OmniFall 抽帧集上生成可追溯的人体检测清单。"""

    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("confidence_threshold 必须位于 [0, 1]")
    if fallback_confidence_threshold is not None and not (
        0.0 <= fallback_confidence_threshold < confidence_threshold
    ):
        raise ValueError(
            "fallback_confidence_threshold must be in [0, confidence_threshold)"
        )
    if not 0.0 <= nms_iou_threshold <= 1.0:
        raise ValueError("nms_iou_threshold 必须位于 [0, 1]")
    if input_size <= 0 or input_size % 32 != 0:
        raise ValueError("input_size 必须是大于 0 的 32 倍数")
    if checkpoint_interval <= 0:
        raise ValueError("checkpoint_interval 必须大于 0")
    normalized_splits = tuple(str(split).strip() for split in splits)
    if (
        not normalized_splits
        or len(normalized_splits) != len(set(normalized_splits))
        or any(split not in {"train", "val", "test"} for split in normalized_splits)
    ):
        raise ValueError("splits 必须是无重复的 train/val/test 子集")

    started_at = utc_now()
    started_monotonic = time.perf_counter()
    data_root = data_root.resolve()
    model_path = model_path.resolve()
    output_path = output_path.resolve()
    preparation_report = preparation_report.resolve()
    report_path = (
        report_path.resolve()
        if report_path is not None
        else output_path.with_suffix(".report.json")
    )
    checkpoint_path = (
        checkpoint_path.resolve()
        if checkpoint_path is not None
        else output_path.with_suffix(".progress.jsonl")
    )
    job_state_path = (
        job_state_path.resolve() if job_state_path is not None else None
    )
    if not model_path.is_file():
        raise FileNotFoundError(f"找不到人体检测模型：{model_path}")
    if not preparation_report.is_file():
        raise FileNotFoundError(
            f"找不到正式数据准备报告：{preparation_report}"
        )
    try:
        preparation_payload = json.loads(
            preparation_report.read_text(encoding="utf-8")
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("preparation_report must be valid UTF-8 JSON") from exc
    if not isinstance(preparation_payload, dict):
        raise ValueError("preparation_report root must be a JSON object")
    preparation_schema = preparation_payload.get("schema_version")
    if not isinstance(preparation_schema, str) or not preparation_schema:
        raise ValueError("preparation_report must contain schema_version")

    source_rows: list[dict[str, str]] = []
    source_manifests: dict[str, dict[str, Any]] = {}
    for split in normalized_splits:
        rows, evidence = _read_source_manifest(
            data_root,
            split,
            preparation_report,
            require_formal_report=not analysis_only,
        )
        source_rows.extend(rows)
        source_manifests[split] = evidence
    selected_rows = _sample_rows(
        source_rows,
        sample_per_class=sample_per_class,
        limit=limit,
    )
    selected_images = [row["image"] for row in selected_rows]
    if len(selected_images) != len(set(selected_images)):
        raise ValueError("跨划分 source manifest 存在重复图片")

    if detector is None:
        from training.yolov8_pose_onnx import YoloV8PoseOnnxDetector

        detector = YoloV8PoseOnnxDetector(
            model_path=model_path,
            confidence_threshold=confidence_threshold,
            fallback_confidence_threshold=fallback_confidence_threshold,
            nms_iou_threshold=nms_iou_threshold,
            provider=provider,
            input_size=input_size,
        )
    model_sha256 = str(getattr(detector, "model_sha256", "")).casefold()
    if not _is_sha256(model_sha256):
        raise ValueError("检测器没有提供有效的 model_sha256")
    actual_model_sha256 = sha256_file(model_path)
    if model_sha256 != actual_model_sha256:
        raise ValueError("检测器 model_sha256 与模型文件实际哈希不一致")
    model_metadata, runtime_metadata = _detector_metadata(detector)
    detector_name = str(
        model_metadata.get("detector_name")
        or model_metadata.get("name")
        or "ultralytics-yolov8n-pose-onnx"
    ).strip()
    detector_version = str(
        model_metadata.get("version") or "unknown"
    ).strip()
    if not detector_name or not detector_version:
        raise ValueError("检测器名称与版本不能为空")

    identity = _checkpoint_identity(
        model_sha256=model_sha256,
        source_manifests=source_manifests,
        splits=normalized_splits,
        confidence_threshold=confidence_threshold,
        fallback_confidence_threshold=fallback_confidence_threshold,
        nms_iou_threshold=nms_iou_threshold,
        input_size=input_size,
        provider=provider,
        selected_images=selected_images,
    )
    command = " ".join(sys.argv)
    base_state = {
        "command": command,
        "working_directory": str(Path.cwd().resolve()),
        "model_path": str(model_path),
        "model_sha256": model_sha256,
        "output_path": str(output_path),
        "report_path": str(report_path),
        "checkpoint_path": str(checkpoint_path),
        "expected_images": len(selected_rows),
        "processed_images": 0,
    }
    _write_job_state(
        job_state_path,
        status="running",
        started_at=started_at,
        details=base_state,
    )

    checkpoint_handle, results = _open_checkpoint(
        checkpoint_path,
        identity,
        resume=resume,
    )
    new_attempts = 0
    try:
        for row in selected_rows:
            existing = results.get(row["image"])
            if existing is not None and existing.get("error") is None:
                continue
            image_path = (data_root / "frames" / row["image"]).resolve()
            frames_root = (data_root / "frames").resolve()
            if frames_root not in image_path.parents:
                raise ValueError(f"源图片路径越界：{row['image']}")
            inference_started = time.perf_counter()
            try:
                frame, actual_hash = _decode_verified_image(
                    image_path,
                    row["image_sha256"],
                )
                raw_detections = detector.detect(frame)
                detections = _validated_detections(
                    raw_detections,
                    image_width=int(frame.shape[1]),
                    image_height=int(frame.shape[0]),
                )
                result = {
                    "kind": "image",
                    "image": row["image"],
                    "source_image_sha256": actual_hash,
                    "image_width": int(frame.shape[1]),
                    "image_height": int(frame.shape[0]),
                    "detections": detections,
                    "fallback_used": bool(
                        detections
                        and fallback_confidence_threshold is not None
                        and max(
                            float(item["confidence"]) for item in detections
                        ) < confidence_threshold
                    ),
                    "error": None,
                    "inference_seconds": round(
                        time.perf_counter() - inference_started,
                        6,
                    ),
                }
            except Exception as exc:
                result = {
                    "kind": "image",
                    "image": row["image"],
                    "source_image_sha256": row["image_sha256"],
                    "detections": [],
                    "fallback_used": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "inference_seconds": round(
                        time.perf_counter() - inference_started,
                        6,
                    ),
                }
            checkpoint_handle.write(
                json.dumps(
                    result,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n"
            )
            checkpoint_handle.flush()
            new_attempts += 1
            results[row["image"]] = result
            if new_attempts % checkpoint_interval == 0:
                os.fsync(checkpoint_handle.fileno())
                _write_job_state(
                    job_state_path,
                    status="running",
                    started_at=started_at,
                    details={
                        **base_state,
                        "processed_images": len(results),
                        "last_image": row["image"],
                    },
                )
        checkpoint_handle.flush()
        os.fsync(checkpoint_handle.fileno())
    finally:
        checkpoint_handle.close()

    selected_results = {
        image: results[image]
        for image in selected_images
        if image in results
    }
    missing_checkpoint_results = [
        image for image in selected_images if image not in selected_results
    ]
    failed_images = [
        image
        for image, result in selected_results.items()
        if result.get("error") is not None
    ]
    successful_results = {
        image: result
        for image, result in selected_results.items()
        if result.get("error") is None
    }
    zero_person_images = [
        image
        for image, result in successful_results.items()
        if not result.get("detections")
    ]
    fallback_rescued_images = [
        image
        for image, result in successful_results.items()
        if result.get("fallback_used") is True
    ]
    for split, evidence in source_manifests.items():
        selected_split_rows = [
            row for row in selected_rows if row["_split"] == split
        ]
        evidence["image_hashes_verified"] = sum(
            row["image"] in successful_results for row in selected_split_rows
        )

    row_count, images_with_detections = _write_detection_csv(
        output_path,
        selected_rows,
        selected_results,
        detector_name=detector_name,
        detector_version=detector_version,
        model_sha256=model_sha256,
    )
    formal_scope = (
        not analysis_only
        and normalized_splits == ("train", "val", "test")
        and sample_per_class is None
        and limit is None
        and len(selected_rows) == len(source_rows)
    )
    coverage_complete = (
        not missing_checkpoint_results
        and not failed_images
        and not zero_person_images
        and images_with_detections == len(selected_rows)
    )
    preparation_sha256 = sha256_file(preparation_report)
    elapsed_seconds = time.perf_counter() - started_monotonic
    inference_values = [
        float(item.get("inference_seconds", 0.0))
        for item in successful_results.values()
    ]
    report = {
        "schema_version": DETECTION_SCHEMA,
        "formal_eligible": bool(formal_scope and coverage_complete),
        "created_at": utc_now(),
        "model": {
            "name": detector_name,
            "version": detector_version,
            "path": _reference_path(model_path, report_path.parent),
            "sha256": model_sha256,
            "size_bytes": model_path.stat().st_size,
            "license": model_metadata.get("license"),
            "metadata": model_metadata,
        },
        "runtime": runtime_metadata,
        "configuration": {
            "provider": provider,
            "input_size": input_size,
            "confidence_threshold": confidence_threshold,
            "fallback_confidence_threshold": fallback_confidence_threshold,
            "detection_policy": (
                "primary-then-zero-detection-fallback-v1"
                if fallback_confidence_threshold is not None
                else "single-threshold-v1"
            ),
            "nms_iou_threshold": nms_iou_threshold,
            "coordinate_space": "pixel_xyxy",
            "preprocessing": "yolov8-letterbox-centered-v1",
            "selection": {
                "splits": list(normalized_splits),
                "sample_per_class": sample_per_class,
                "limit": limit,
            },
            "resume": resume,
            "analysis_only": analysis_only,
        },
        "source_preparation_report": {
            "path": _reference_path(preparation_report, report_path.parent),
            "sha256": preparation_sha256,
            "schema_version": preparation_schema,
        },
        "source_manifests": {
            split: {
                **evidence,
                "path": _reference_path(
                    Path(str(evidence["path"])),
                    report_path.parent,
                ),
            }
            for split, evidence in source_manifests.items()
        },
        "coverage": {
            "expected_images": len(selected_rows),
            "attempted_images": len(selected_results),
            "succeeded_images": len(successful_results),
            "failed_images": len(failed_images),
            "failed_examples": failed_images[:20],
            "missing_checkpoint_images": len(missing_checkpoint_results),
            "zero_person_images": len(zero_person_images),
            "zero_person_examples": zero_person_images[:20],
            "fallback_rescued_images": len(fallback_rescued_images),
            "fallback_rescued_examples": fallback_rescued_images[:20],
            "images_with_detections": images_with_detections,
            "rows": row_count,
            "missing_rate": round(
                1.0 - (images_with_detections / len(selected_rows)),
                8,
            ),
        },
        "quality_proxy": _quality_proxy(successful_results),
        "timing": {
            "current_run_elapsed_seconds": round(elapsed_seconds, 6),
            "current_run_new_attempts": new_attempts,
            "current_run_images_per_second": (
                round(new_attempts / elapsed_seconds, 6)
                if new_attempts > 0 and elapsed_seconds > 0
                else 0.0
            ),
            "mean_inference_ms": (
                round(sum(inference_values) * 1000.0 / len(inference_values), 6)
                if inference_values
                else None
            ),
            "inference_only_images_per_second": (
                round(len(inference_values) / sum(inference_values), 6)
                if inference_values and sum(inference_values) > 0.0
                else None
            ),
        },
        "checkpoint": {
            "path": _reference_path(checkpoint_path, report_path.parent),
            "sha256": sha256_file(checkpoint_path),
            "resumed_results": len(selected_results) - new_attempts,
            "new_attempts": new_attempts,
        },
        "output_manifest": {
            "path": _reference_path(output_path, report_path.parent),
            "sha256": sha256_file(output_path),
            "row_count": row_count,
            "images_with_detections": images_with_detections,
        },
    }
    _write_json_atomic(report_path, report)
    final_status = "completed" if report["formal_eligible"] else "gate_failed"
    _write_job_state(
        job_state_path,
        status=final_status,
        started_at=started_at,
        details={
            **base_state,
            "processed_images": len(selected_results),
            "report_sha256": sha256_file(report_path),
            "formal_eligible": report["formal_eligible"],
            "coverage": report["coverage"],
        },
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="用固定 YOLOv8 Pose ONNX 为 OmniFall 抽帧生成可审计人体框"
    )
    parser.add_argument("--data-root", type=Path, default=Path("data/omnifall"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/omnifall/person_detections.csv"),
    )
    parser.add_argument(
        "--preparation-report",
        type=Path,
        default=Path("data/omnifall/preparation_report.json"),
    )
    parser.add_argument("--report", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--job-state", type=Path)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=("train", "val", "test"),
    )
    parser.add_argument("--confidence-threshold", type=float, default=0.25)
    parser.add_argument(
        "--fallback-confidence-threshold",
        type=float,
        help=(
            "Only after a primary zero detection, decode the same prediction "
            "once more at this lower threshold"
        ),
    )
    parser.add_argument("--nms-iou-threshold", type=float, default=0.45)
    parser.add_argument("--input-size", type=int, default=640)
    parser.add_argument("--provider", default="CPUExecutionProvider")
    parser.add_argument("--sample-per-class", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--checkpoint-interval", type=int, default=25)
    parser.add_argument(
        "--analysis-only",
        action="store_true",
        help=(
            "Accept a non-formal derived training report while retaining per-image "
            "hash verification; output can never be formal_eligible"
        ),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--require-full-coverage",
        action="store_true",
        help="检测完成后若有零检出或失败图片，则以非零状态退出",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    started_at = utc_now()
    try:
        report = generate_person_detections(
            data_root=args.data_root,
            model_path=args.model,
            output_path=args.output,
            preparation_report=args.preparation_report,
            splits=args.splits,
            confidence_threshold=args.confidence_threshold,
            fallback_confidence_threshold=args.fallback_confidence_threshold,
            nms_iou_threshold=args.nms_iou_threshold,
            input_size=args.input_size,
            provider=args.provider,
            sample_per_class=args.sample_per_class,
            limit=args.limit,
            checkpoint_path=args.checkpoint,
            report_path=args.report,
            job_state_path=args.job_state,
            resume=args.resume,
            checkpoint_interval=args.checkpoint_interval,
            analysis_only=args.analysis_only,
        )
    except Exception as exc:
        state_path = args.job_state.resolve() if args.job_state else None
        _write_job_state(
            state_path,
            status="failed",
            started_at=started_at,
            details={
                "command": " ".join(sys.argv),
                "working_directory": str(Path.cwd().resolve()),
                "error_type": type(exc).__name__,
                "error": str(exc),
            },
        )
        raise
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.require_full_coverage and report.get("formal_eligible") is not True:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
