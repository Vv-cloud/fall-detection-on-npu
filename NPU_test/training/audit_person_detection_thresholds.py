from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Protocol, Sequence

import cv2
import numpy as np

from evaluation.classifier_accuracy import normalize_manifest_image_path
from training.generate_person_detections import sha256_file, utc_now


AUDIT_SCHEMA = "phasefall-person-threshold-audit-v1"


class DetectionLike(Protocol):
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float


class DetectorLike(Protocol):
    model_sha256: str

    def detect(self, frame_bgr: np.ndarray) -> Sequence[DetectionLike]:
        ...


def _portable_path(path: Path) -> str:
    """优先记录相对当前项目目录的路径，避免证据泄露本机绝对路径。"""

    resolved = path.resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return resolved.name


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"找不到{label}：{path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label}不是有效 UTF-8 JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label}根节点必须是 JSON object")
    return payload


def _resolve_reference(
    report_path: Path,
    value: object,
    label: str,
) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label}路径不能为空")
    candidate = Path(value.strip())
    if not candidate.is_absolute():
        candidate = report_path.parent / candidate
    return candidate.resolve()


def _load_zero_images(
    baseline_report_path: Path,
    baseline: dict[str, Any],
) -> tuple[list[str], Path, str]:
    checkpoint = baseline.get("checkpoint")
    coverage = baseline.get("coverage")
    if not isinstance(checkpoint, dict) or not isinstance(coverage, dict):
        raise ValueError("基线检测报告缺少 checkpoint 或 coverage")
    checkpoint_path = _resolve_reference(
        baseline_report_path,
        checkpoint.get("path"),
        "checkpoint",
    )
    expected_hash = str(checkpoint.get("sha256") or "").casefold()
    actual_hash = sha256_file(checkpoint_path)
    if expected_hash != actual_hash:
        raise ValueError("checkpoint SHA-256 与基线检测报告不一致")

    latest: dict[str, dict[str, Any]] = {}
    with checkpoint_path.open("r", encoding="utf-8") as handle:
        header = handle.readline()
        if not header:
            raise ValueError("checkpoint 为空")
        for line_number, line in enumerate(handle, start=2):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"checkpoint 第 {line_number} 行不是有效 JSON"
                ) from exc
            if (
                not isinstance(item, dict)
                or item.get("kind") != "image"
                or not isinstance(item.get("image"), str)
            ):
                raise ValueError(f"checkpoint 第 {line_number} 行结构无效")
            latest[normalize_manifest_image_path(item["image"])] = item
    zero_images = sorted(
        image
        for image, item in latest.items()
        if item.get("error") is None and item.get("detections") == []
    )
    reported_count = coverage.get("zero_person_images")
    if (
        isinstance(reported_count, bool)
        or not isinstance(reported_count, int)
        or reported_count != len(zero_images)
    ):
        raise ValueError("checkpoint 零检出数量与基线报告不一致")
    return zero_images, checkpoint_path, actual_hash


def _load_source_rows(
    baseline_report_path: Path,
    baseline: dict[str, Any],
) -> dict[str, dict[str, str]]:
    source_manifests = baseline.get("source_manifests")
    if not isinstance(source_manifests, dict) or not source_manifests:
        raise ValueError("基线检测报告缺少 source_manifests")
    rows_by_image: dict[str, dict[str, str]] = {}
    for split, evidence in source_manifests.items():
        if split not in {"train", "val", "test"} or not isinstance(evidence, dict):
            raise ValueError("source_manifests 划分结构无效")
        manifest_path = _resolve_reference(
            baseline_report_path,
            evidence.get("path"),
            f"{split} manifest",
        )
        if sha256_file(manifest_path) != evidence.get("sha256"):
            raise ValueError(f"{split} manifest SHA-256 与报告不一致")
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {"image", "image_sha256", "class_name"}
            if not required <= set(reader.fieldnames or []):
                raise ValueError(f"{split} manifest 缺少阈值审计字段")
            rows = list(reader)
        if evidence.get("samples") != len(rows):
            raise ValueError(f"{split} manifest 样本数与报告不一致")
        for line_number, raw_row in enumerate(rows, start=2):
            image = normalize_manifest_image_path(raw_row.get("image"))
            if image in rows_by_image:
                raise ValueError(f"跨划分 manifest 图片重复：{image}")
            source_hash = str(raw_row.get("image_sha256") or "").casefold()
            if (
                len(source_hash) != 64
                or any(character not in "0123456789abcdef" for character in source_hash)
            ):
                raise ValueError(
                    f"{split} manifest 第 {line_number} 行图片 SHA-256 无效"
                )
            rows_by_image[image] = {
                "image": image,
                "split": split,
                "class_name": str(raw_row.get("class_name") or ""),
                "image_sha256": source_hash,
            }
    return rows_by_image


def _validated_thresholds(
    thresholds: Sequence[float],
    baseline_threshold: float,
) -> tuple[float, ...]:
    normalized: set[float] = set()
    for value in thresholds:
        if isinstance(value, bool):
            raise ValueError("thresholds 必须是有限数值")
        number = float(value)
        if (
            not math.isfinite(number)
            or number <= 0.0
            or number >= baseline_threshold
        ):
            raise ValueError("候选阈值必须位于 (0, 基线阈值)")
        normalized.add(number)
    if not normalized:
        raise ValueError("至少提供一个候选阈值")
    return tuple(sorted(normalized, reverse=True))


def audit_thresholds(
    *,
    data_root: Path,
    baseline_report_path: Path,
    model_path: Path,
    thresholds: Sequence[float],
    allowed_splits: Sequence[str] = ("train", "val"),
    nms_iou_threshold: float = 0.45,
    provider: str = "CPUExecutionProvider",
    detector: DetectorLike | None = None,
) -> dict[str, Any]:
    """仅在允许的划分上审查基线零检出图片，不把 test 用于阈值选择。"""

    data_root = data_root.resolve()
    baseline_report_path = baseline_report_path.resolve()
    model_path = model_path.resolve()
    baseline = _load_json_object(baseline_report_path, "基线检测报告")
    if baseline.get("schema_version") != "phasefall-person-detection-v1":
        raise ValueError("基线检测报告 schema_version 不受支持")
    model = baseline.get("model")
    configuration = baseline.get("configuration")
    if not isinstance(model, dict) or not isinstance(configuration, dict):
        raise ValueError("基线检测报告缺少 model 或 configuration")
    baseline_threshold = float(configuration.get("confidence_threshold"))
    candidate_thresholds = _validated_thresholds(
        thresholds,
        baseline_threshold,
    )
    model_sha256 = sha256_file(model_path)
    if model.get("sha256") != model_sha256:
        raise ValueError("模型 SHA-256 与基线检测报告不一致")

    zero_images, checkpoint_path, checkpoint_sha256 = _load_zero_images(
        baseline_report_path,
        baseline,
    )
    source_rows = _load_source_rows(baseline_report_path, baseline)
    missing_metadata = [image for image in zero_images if image not in source_rows]
    if missing_metadata:
        raise ValueError(f"零检出图片不在源 manifest：{missing_metadata[:5]}")
    allowed = tuple(dict.fromkeys(str(split) for split in allowed_splits))
    if not allowed or any(split not in {"train", "val"} for split in allowed):
        raise ValueError("阈值选择只允许使用 train/val")
    eligible_images = [
        image for image in zero_images if source_rows[image]["split"] in allowed
    ]
    blocked_images = [
        image for image in zero_images if source_rows[image]["split"] not in allowed
    ]

    if detector is None:
        from training.yolov8_pose_onnx import YoloV8PoseOnnxDetector

        detector = YoloV8PoseOnnxDetector(
            model_path=model_path,
            confidence_threshold=min(candidate_thresholds),
            nms_iou_threshold=nms_iou_threshold,
            provider=provider,
        )
    if str(getattr(detector, "model_sha256", "")).casefold() != model_sha256:
        raise ValueError("审计检测器模型 SHA-256 与文件不一致")

    frames_root = (data_root / "frames").resolve()
    image_results: list[dict[str, Any]] = []
    for image in eligible_images:
        metadata = source_rows[image]
        image_path = (frames_root / image).resolve()
        if frames_root not in image_path.parents or not image_path.is_file():
            raise FileNotFoundError(f"找不到零检出源图片：{image_path}")
        payload = image_path.read_bytes()
        actual_hash = hashlib.sha256(payload).hexdigest()
        if actual_hash != metadata["image_sha256"]:
            raise ValueError(f"零检出源图片 SHA-256 不一致：{image}")
        frame = cv2.imdecode(
            np.frombuffer(payload, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        if frame is None:
            raise ValueError(f"OpenCV 无法解码零检出源图片：{image}")
        height, width = frame.shape[:2]
        raw = detector.detect(frame)
        detections: list[dict[str, float]] = []
        for index, detection in enumerate(raw):
            values = {
                "x1": float(detection.x1),
                "y1": float(detection.y1),
                "x2": float(detection.x2),
                "y2": float(detection.y2),
                "confidence": float(detection.confidence),
            }
            if not all(math.isfinite(value) for value in values.values()):
                raise ValueError(f"{image} 第 {index} 个候选框包含非有限数")
            if (
                values["x1"] < 0.0
                or values["y1"] < 0.0
                or values["x2"] > width
                or values["y2"] > height
                or values["x2"] <= values["x1"]
                or values["y2"] <= values["y1"]
            ):
                raise ValueError(f"{image} 第 {index} 个候选框越界或退化")
            values["area_ratio"] = round(
                (
                    (values["x2"] - values["x1"])
                    * (values["y2"] - values["y1"])
                    / (width * height)
                ),
                8,
            )
            detections.append(values)
        detections.sort(
            key=lambda item: (
                -item["confidence"],
                item["x1"],
                item["y1"],
            )
        )
        image_results.append(
            {
                **metadata,
                "width": width,
                "height": height,
                "detections_at_min_threshold": detections,
            }
        )

    threshold_results: list[dict[str, Any]] = []
    for threshold in candidate_thresholds:
        recovered = []
        remaining = []
        confidences = []
        area_ratios = []
        for item in image_results:
            detections = [
                detection
                for detection in item["detections_at_min_threshold"]
                if detection["confidence"] >= threshold
            ]
            if detections:
                recovered.append(item["image"])
                selected = max(
                    detections,
                    key=lambda detection: (
                        detection["area_ratio"],
                        detection["confidence"],
                    ),
                )
                confidences.append(float(selected["confidence"]))
                area_ratios.append(float(selected["area_ratio"]))
            else:
                remaining.append(item["image"])
        threshold_results.append(
            {
                "threshold": threshold,
                "eligible_images": len(eligible_images),
                "recovered_images": len(recovered),
                "remaining_zero_images": len(remaining),
                "remaining_examples": remaining[:20],
                "selected_confidence_min": (
                    round(min(confidences), 8) if confidences else None
                ),
                "selected_area_ratio_min": (
                    round(min(area_ratios), 8) if area_ratios else None
                ),
                "selected_area_ratio_max": (
                    round(max(area_ratios), 8) if area_ratios else None
                ),
            }
        )
    recommended = next(
        (
            item["threshold"]
            for item in threshold_results
            if item["remaining_zero_images"] == 0
        ),
        None,
    )
    selection_eligible = not blocked_images and recommended is not None
    return {
        "schema_version": AUDIT_SCHEMA,
        "created_at": utc_now(),
        "selection_eligible": selection_eligible,
        "accuracy_claim": False,
        "boundary": (
            "仅验证基线零检出恢复与候选框几何；"
            "不等同于 bbox Recall、mAP 或跌倒分类准确率"
        ),
        "baseline_report": {
            "path": _portable_path(baseline_report_path),
            "sha256": sha256_file(baseline_report_path),
            "confidence_threshold": baseline_threshold,
            "zero_person_images": len(zero_images),
        },
        "checkpoint": {
            "path": _portable_path(checkpoint_path),
            "sha256": checkpoint_sha256,
        },
        "model": {
            "path": _portable_path(model_path),
            "sha256": model_sha256,
        },
        "configuration": {
            "allowed_splits": list(allowed),
            "candidate_thresholds": list(candidate_thresholds),
            "nms_iou_threshold": nms_iou_threshold,
            "provider": provider,
        },
        "split_policy": {
            "eligible_zero_images": len(eligible_images),
            "blocked_test_or_other_images": len(blocked_images),
            "blocked_examples": blocked_images[:20],
            "test_used_for_threshold_selection": False,
        },
        "threshold_results": threshold_results,
        "recommended_threshold_for_full_rerun": (
            recommended if selection_eligible else None
        ),
        "manual_review_required": True,
        "formal_full_rerun_required": True,
        "images": image_results,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="仅用 train/val 零检出图片审计人体检测候选阈值"
    )
    parser.add_argument("--data-root", type=Path, default=Path("data/omnifall"))
    parser.add_argument("--baseline-report", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=(0.20, 0.15, 0.10),
    )
    parser.add_argument(
        "--allowed-splits",
        nargs="+",
        default=("train", "val"),
    )
    parser.add_argument("--nms-iou-threshold", type=float, default=0.45)
    parser.add_argument("--provider", default="CPUExecutionProvider")
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = audit_thresholds(
        data_root=args.data_root,
        baseline_report_path=args.baseline_report,
        model_path=args.model,
        thresholds=args.thresholds,
        allowed_splits=args.allowed_splits,
        nms_iou_threshold=args.nms_iou_threshold,
        provider=args.provider,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
