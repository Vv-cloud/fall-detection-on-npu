from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import time
from pathlib import Path, PurePosixPath
from typing import Any, Sequence

import cv2
import numpy as np

from fall_detection_mvp import (
    REVIEW_CLASSES,
    REVIEW_INFERENCE_PROFILES,
    OpenCvOnnxReviewBackend,
    SkeletonFeatures,
    load_nonfall_rejection_policy,
    nonfall_rejection_prediction,
)
from fallguard.roi import BBox, ROI_POLICY_VERSION, crop_person_roi
from training.image_artifacts import encode_jpeg_bytes
from training.omnifall_archive import (
    OFFICIAL_ARCHIVE_SHA256,
    OFFICIAL_ARCHIVE_SIZE_BYTES,
    OFFICIAL_METADATA_REVISION,
    OFFICIAL_METADATA_SHA256,
)


BASE_PREPARATION_SCHEMA = "phasefall-omnifall-preparation-v1"
ROI_PREPARATION_SCHEMA = "phasefall-omnifall-roi-preparation-v1"
WINDOWS_RESERVED_DEVICE_NAMES = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        "conin$",
        "conout$",
        *(f"com{index}" for index in range(1, 10)),
        *(f"lpt{index}" for index in range(1, 10)),
    }
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_manifest_image_path(value: object) -> str:
    """规范化清单图片路径，并拒绝可指向同一文件的别名写法。"""

    if not isinstance(value, str):
        raise ValueError(f"图片相对路径无效：{value!r}")
    normalized = value
    if (
        not normalized
        or normalized != normalized.strip()
        or "\\" in normalized
        or "\x00" in normalized
        or normalized.startswith("/")
    ):
        raise ValueError(f"图片相对路径无效：{value!r}")
    raw_parts = normalized.split("/")
    if any(part in {"", ".", ".."} for part in raw_parts):
        raise ValueError(f"图片相对路径包含别名或目录逃逸：{value!r}")
    if any(":" in part for part in raw_parts):
        raise ValueError(f"图片相对路径包含 Windows ADS 或盘符：{value!r}")
    if any(part.endswith((".", " ")) for part in raw_parts):
        raise ValueError(f"图片相对路径包含尾随点或空格：{value!r}")
    reserved_parts = [
        part
        for part in raw_parts
        if part.split(".", 1)[0].rstrip(" .").casefold()
        in WINDOWS_RESERVED_DEVICE_NAMES
    ]
    if reserved_parts:
        raise ValueError(
            "图片相对路径包含 Windows 保留设备名："
            f"{reserved_parts[0]!r}"
        )
    pure_path = PurePosixPath(normalized)
    if pure_path.is_absolute():
        raise ValueError(f"图片相对路径无效：{value!r}")
    return "/".join(pure_path.parts)


def validate_preparation_kind(
    dataset_kind: str,
    schema_version: object,
) -> None:
    """拒绝把全帧与 ROI preparation 互换后只修改口径字符串。"""

    expected_schema = {
        "full-frame": BASE_PREPARATION_SCHEMA,
        "roi": ROI_PREPARATION_SCHEMA,
    }.get(dataset_kind)
    if (
        expected_schema is not None
        and schema_version != expected_schema
    ):
        raise ValueError(
            f"{dataset_kind} 必须使用 {expected_schema}，"
            f"实际为 {schema_version!r}"
        )


def portable_path(path: Path) -> str:
    """尽量记录相对当前工作目录的路径，避免证据绑定个人电脑。"""

    resolved = path.resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(resolved)


def percentile(values: Sequence[float], percentage: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), percentage))


def wilson_interval(successes: int, trials: int) -> dict[str, float | str] | None:
    """计算二项比例的 95% Wilson 区间，低支持类别也能如实展示不确定性。"""

    if trials <= 0:
        return None
    z = 1.959963984540054
    proportion = successes / trials
    denominator = 1.0 + (z * z / trials)
    center = (proportion + z * z / (2.0 * trials)) / denominator
    radius = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / trials
            + z * z / (4.0 * trials * trials)
        )
        / denominator
    )
    return {
        "method": "Wilson score",
        "confidence_level": 0.95,
        "lower": round(max(0.0, center - radius), 6),
        "upper": round(min(1.0, center + radius), 6),
    }


def confusion_metrics(
    confusion: np.ndarray,
    class_names: Sequence[str] = REVIEW_CLASSES,
) -> dict[str, Any]:
    expected_shape = (len(class_names), len(class_names))
    if confusion.shape != expected_shape:
        raise ValueError(f"混淆矩阵形状应为 {expected_shape}，实际为 {confusion.shape}")
    total = int(confusion.sum())
    if total <= 0:
        raise ValueError("混淆矩阵没有样本")
    accuracy = float(np.trace(confusion) / total)
    class_metrics: list[dict[str, Any]] = []
    f1_values: list[float] = []
    for index, class_name in enumerate(class_names):
        true_positive = int(confusion[index, index])
        false_positive = int(confusion[:, index].sum() - true_positive)
        false_negative = int(confusion[index, :].sum() - true_positive)
        precision = true_positive / max(true_positive + false_positive, 1)
        recall = true_positive / max(true_positive + false_negative, 1)
        f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
        f1_values.append(f1)
        class_metrics.append(
            {
                "class": class_name,
                "precision": round(precision, 6),
                "recall": round(recall, 6),
                "f1": round(f1, 6),
                "support": int(confusion[index, :].sum()),
                "precision_ci95": wilson_interval(
                    true_positive,
                    true_positive + false_positive,
                ),
                "recall_ci95": wilson_interval(
                    true_positive,
                    true_positive + false_negative,
                ),
            }
        )
    return {
        "accuracy": round(accuracy, 6),
        "accuracy_ci95": wilson_interval(int(np.trace(confusion)), total),
        "macro_f1": round(float(np.mean(f1_values)), 6),
        "classes": class_metrics,
        "confusion_matrix": confusion.tolist(),
    }


def _load_rows(manifest_path: Path) -> list[dict[str, str]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"找不到测试清单：{manifest_path}")
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        missing = {"image", "class_index"} - fields
        if missing:
            raise ValueError(f"测试清单缺少字段：{sorted(missing)}")
        rows = []
        image_keys: set[str] = set()
        for line_number, raw_row in enumerate(reader, start=2):
            row = dict(raw_row)
            image = normalize_manifest_image_path(row.get("image"))
            image_key = image.casefold()
            if image_key in image_keys:
                raise ValueError(
                    f"测试清单第 {line_number} 行 image 规范化后重复：{image}"
                )
            image_keys.add(image_key)
            row["image"] = image
            rows.append(row)
    if not rows:
        raise ValueError("测试清单没有样本")
    return rows


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value.casefold())
    )


def _resolve_preparation_reference(
    preparation_report: Path,
    value: object,
    *,
    label: str,
) -> Path:
    """解析 ROI 派生报告引用，并拒绝缺失文件。"""

    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"ROI preparation 缺少有效的{label}路径")
    reference = Path(value.strip())
    path = (
        reference.resolve()
        if reference.is_absolute()
        else (preparation_report.parent / reference).resolve()
    )
    if not path.is_file():
        raise FileNotFoundError(f"ROI preparation 引用的{label}不存在：{path}")
    return path


def _manifest_class_counts(
    rows: Sequence[dict[str, str]],
    *,
    label: str,
) -> dict[str, int]:
    counts = {class_name: 0 for class_name in REVIEW_CLASSES}
    images: set[str] = set()
    for line_number, row in enumerate(rows, start=2):
        image = normalize_manifest_image_path(row.get("image"))
        image_key = image.casefold()
        if image_key in images:
            raise ValueError(
                f"{label}第 {line_number} 行 image 规范化后重复"
            )
        images.add(image_key)
        raw_index = str(row.get("class_index", "")).strip()
        try:
            class_index = int(raw_index)
        except ValueError as exc:
            raise ValueError(f"{label}第 {line_number} 行 class_index 无效") from exc
        if str(class_index) != raw_index or not 0 <= class_index < len(REVIEW_CLASSES):
            raise ValueError(f"{label}第 {line_number} 行 class_index 无效")
        counts[REVIEW_CLASSES[class_index]] += 1
    return counts


def _verify_manifest_image_hashes(
    data_root: Path,
    rows: Sequence[dict[str, str]],
    *,
    label: str,
) -> int:
    verified = 0
    for line_number, row in enumerate(rows, start=2):
        image = normalize_manifest_image_path(row.get("image"))
        expected_hash = str(row.get("image_sha256", "")).strip().casefold()
        if not _is_sha256(expected_hash):
            raise ValueError(
                f"{label}第 {line_number} 行缺少有效 image_sha256"
            )
        image_path = _resolve_image_path(data_root, image)
        if not image_path.is_file():
            raise FileNotFoundError(f"找不到{label}图片：{image_path}")
        if sha256_file(image_path) != expected_hash:
            raise ValueError(f"{label}图片 SHA-256 与 manifest 不一致：{image}")
        verified += 1
    return verified


def _load_replay_bbox_manifest(
    path: Path,
) -> dict[str, list[tuple[BBox, float, str]]]:
    """读取正式 ROI bbox，并复用生成器的最大面积、置信度次序。"""

    records: dict[str, list[tuple[BBox, float, str]]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"image", "x", "y", "w", "h"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"bbox manifest 缺少字段：{sorted(missing)}")
        for line_number, row in enumerate(reader, start=2):
            image = normalize_manifest_image_path(row.get("image"))
            try:
                x = float(row.get("x", ""))
                y = float(row.get("y", ""))
                width = float(row.get("w", ""))
                height = float(row.get("h", ""))
                confidence = float(row.get("confidence") or 0.0)
                track_id = str(row.get("track_id") or "")
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    f"bbox manifest 第 {line_number} 行数值无效"
                ) from exc
            if not all(
                math.isfinite(value)
                for value in (x, y, width, height, confidence)
            ):
                raise ValueError(f"bbox manifest 第 {line_number} 行包含非有限数")
            bbox = BBox(x, y, width, height)
            if bbox.w <= 0 or bbox.h <= 0:
                raise ValueError(
                    f"bbox manifest 第 {line_number} 行宽高必须大于 0"
                )
            if (
                bbox.x >= 1.0
                or bbox.y >= 1.0
                or bbox.x + bbox.w <= 0.0
                or bbox.y + bbox.h <= 0.0
            ):
                raise ValueError(
                    f"bbox manifest 第 {line_number} 行未与图片范围相交"
                )
            records.setdefault(image.casefold(), []).append(
                (bbox.clipped(), confidence, track_id)
            )
    return records


def _format_roi_manifest_float(value: float) -> str:
    """复用 ROI 生成器的规范浮点格式，避免宽松数值比较掩盖篡改。"""

    return f"{value:.8f}".rstrip("0").rstrip(".")


def _verify_roi_manifest_metadata(
    row: dict[str, str],
    source_row: dict[str, str],
    *,
    image: str,
    bbox: BBox,
    confidence: float,
    track_id: str,
    roi_size: int,
    roi_margin: float,
    bbox_manifest_sha256: str,
    split: str,
) -> None:
    """核对源字段继承和逐行 ROI 派生元数据。"""

    for field, source_value in source_row.items():
        # ROI 图片内容必然不同，因此 image_sha256 由重放字节单独核对。
        if field == "image_sha256":
            continue
        if field not in row or row[field] != source_value:
            raise ValueError(
                f"{split} ROI 未完整继承源 manifest 字段 {field!r}：{image}"
            )

    expected_roi_fields = {
        "roi_bbox_x": _format_roi_manifest_float(bbox.x),
        "roi_bbox_y": _format_roi_manifest_float(bbox.y),
        "roi_bbox_w": _format_roi_manifest_float(bbox.w),
        "roi_bbox_h": _format_roi_manifest_float(bbox.h),
        "roi_bbox_confidence": _format_roi_manifest_float(confidence),
        "roi_track_id": track_id,
        "roi_margin": _format_roi_manifest_float(roi_margin),
        "roi_size": str(roi_size),
        "roi_policy": ROI_POLICY_VERSION,
        "roi_bbox_manifest_sha256": bbox_manifest_sha256,
    }
    mismatched_fields = [
        field
        for field, expected_value in expected_roi_fields.items()
        if row.get(field) != expected_value
    ]
    if mismatched_fields:
        raise ValueError(
            f"{split} ROI 派生元数据与实际选框或报告不一致："
            f"{image}，字段 {mismatched_fields}"
        )


def _verify_roi_replay(
    source_manifest: Path,
    source_rows: Sequence[dict[str, str]],
    derived_manifest: Path,
    bbox_manifest: Path,
    *,
    roi_size: int,
    roi_margin: float,
    jpeg_quality: int,
    bbox_manifest_sha256: str,
    split: str,
) -> int:
    """逐样本重放源图裁剪与 JPEG 编码，拒绝重签名后的替换 ROI。"""

    derived_rows = _load_rows(derived_manifest)
    source_by_image = {
        normalize_manifest_image_path(row.get("image")).casefold(): row
        for row in source_rows
    }
    derived_keys = {
        normalize_manifest_image_path(row.get("image")).casefold()
        for row in derived_rows
    }
    if len(derived_rows) != len(source_rows) or derived_keys != set(source_by_image):
        raise ValueError(f"{split} ROI 与正式源 manifest 图片集合不一致")

    boxes_by_image = _load_replay_bbox_manifest(bbox_manifest)
    replayed = 0
    for row in derived_rows:
        image = normalize_manifest_image_path(row.get("image"))
        image_key = image.casefold()
        source_row = source_by_image[image_key]
        candidates = boxes_by_image.get(image_key, [])
        if not candidates:
            raise ValueError(f"{split} ROI 缺少可重放 bbox：{image}")
        bbox, confidence, track_id = max(
            candidates,
            key=lambda item: (item[0].area, item[1]),
        )
        _verify_roi_manifest_metadata(
            row,
            source_row,
            image=image,
            bbox=bbox,
            confidence=confidence,
            track_id=track_id,
            roi_size=roi_size,
            roi_margin=roi_margin,
            bbox_manifest_sha256=bbox_manifest_sha256,
            split=split,
        )

        source_path = _resolve_image_path(source_manifest.parent, image)
        source_payload = source_path.read_bytes()
        frame = cv2.imdecode(
            np.frombuffer(source_payload, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        if frame is None:
            raise ValueError(f"{split} 正式源图片无法解码：{image}")
        replayed_roi = crop_person_roi(
            frame,
            bbox,
            roi_size,
            roi_margin,
        )
        replayed_payload = encode_jpeg_bytes(replayed_roi, jpeg_quality)
        replayed_hash = hashlib.sha256(replayed_payload).hexdigest()

        expected_hash = str(row.get("image_sha256", "")).strip().casefold()
        if not _is_sha256(expected_hash) or expected_hash != replayed_hash:
            raise ValueError(f"{split} ROI 重放 SHA-256 不一致：{image}")
        derived_path = _resolve_image_path(derived_manifest.parent, image)
        actual_payload = derived_path.read_bytes()
        if actual_payload != replayed_payload:
            raise ValueError(f"{split} ROI 实际字节与重放结果不一致：{image}")
        replayed += 1
    return replayed


def _verify_roi_derivation(
    preparation_report: Path,
    payload: dict[str, Any],
    *,
    split: str,
    summary: dict[str, Any],
    manifest_path: Path,
    manifest_samples: int,
) -> dict[str, Any]:
    """独立复核 ROI 对官方全帧 preparation、bbox 与源图片的派生链。"""

    if payload.get("formal_eligible") is not True:
        raise ValueError("ROI preparation 未声明正式派生资格")
    source_descriptor = payload.get("source_preparation")
    if not isinstance(source_descriptor, dict):
        raise ValueError("ROI preparation 缺少 source_preparation")
    if source_descriptor.get("schema_version") != BASE_PREPARATION_SCHEMA:
        raise ValueError("ROI preparation 的源 schema_version 不受支持")
    source_report = _resolve_preparation_reference(
        preparation_report,
        source_descriptor.get("path"),
        label="源 preparation report",
    )
    expected_source_hash = source_descriptor.get("sha256")
    actual_source_hash = sha256_file(source_report)
    if (
        not _is_sha256(expected_source_hash)
        or actual_source_hash != str(expected_source_hash).casefold()
    ):
        raise ValueError("ROI preparation 的源报告 SHA-256 不一致")
    try:
        source_payload = json.loads(source_report.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("ROI preparation 的源报告无法复核") from exc
    if (
        not isinstance(source_payload, dict)
        or source_payload.get("schema_version") != BASE_PREPARATION_SCHEMA
    ):
        raise ValueError("ROI preparation 必须直接派生自正式全帧报告")

    source_manifest_descriptor = summary.get("source_manifest")
    if not isinstance(source_manifest_descriptor, dict):
        raise ValueError(f"{split} ROI preparation 缺少 source_manifest")
    source_manifest = _resolve_preparation_reference(
        preparation_report,
        source_manifest_descriptor.get("path"),
        label=f"{split} 源 manifest",
    )
    expected_manifest_hash = source_manifest_descriptor.get("sha256")
    actual_manifest_hash = sha256_file(source_manifest)
    if (
        not _is_sha256(expected_manifest_hash)
        or actual_manifest_hash != str(expected_manifest_hash).casefold()
    ):
        raise ValueError(f"{split} ROI preparation 的源 manifest SHA-256 不一致")
    source_rows = _load_rows(source_manifest)
    source_counts = _manifest_class_counts(
        source_rows,
        label=f"{split} 源 manifest",
    )
    source_samples = source_manifest_descriptor.get("samples")
    declared_verified = source_manifest_descriptor.get("image_hashes_verified")
    if (
        not isinstance(source_samples, int)
        or isinstance(source_samples, bool)
        or source_samples != len(source_rows)
        or source_samples != manifest_samples
        or declared_verified != source_samples
    ):
        raise ValueError(f"{split} ROI preparation 的源样本数量不一致")
    actual_verified = _verify_manifest_image_hashes(
        source_manifest.parent,
        source_rows,
        label=f"{split} 源 manifest",
    )
    if actual_verified != source_samples:
        raise ValueError(f"{split} ROI preparation 的源图片哈希未完整验证")
    source_evidence = verify_preparation_report(
        source_report,
        source_manifest,
        actual_manifest_hash,
        source_samples,
        source_counts,
        require_formal=True,
    )
    if (
        source_evidence.get("split") != split
        or source_evidence.get("formal_eligible") is not True
        or summary.get("class_coverage") != source_evidence.get("class_coverage")
    ):
        raise ValueError(f"{split} ROI preparation 未继承正式源覆盖证据")

    if payload.get("dataset") != source_payload.get("dataset"):
        raise ValueError("ROI preparation 的 dataset 与正式源报告不一致")
    roi = payload.get("roi")
    if not isinstance(roi, dict):
        raise ValueError("ROI preparation 缺少 roi 派生信息")
    source_configuration = (
        source_payload.get("configuration")
        if isinstance(source_payload.get("configuration"), dict)
        else {}
    )
    configuration = payload.get("configuration")
    if not isinstance(configuration, dict):
        raise ValueError("ROI preparation 缺少 configuration")
    inherited_configuration = {
        key: value
        for key, value in configuration.items()
        if key != "roi"
    }
    if inherited_configuration != source_configuration:
        raise ValueError(
            "ROI preparation 的源 configuration 继承不完整或被修改"
        )
    bbox_descriptor = roi.get("bbox_manifest")
    if not isinstance(bbox_descriptor, dict):
        raise ValueError("ROI preparation 缺少 bbox manifest")
    bbox_manifest = _resolve_preparation_reference(
        preparation_report,
        bbox_descriptor.get("path"),
        label="bbox manifest",
    )
    expected_bbox_hash = bbox_descriptor.get("sha256")
    actual_bbox_hash = sha256_file(bbox_manifest)
    if (
        not _is_sha256(expected_bbox_hash)
        or actual_bbox_hash != str(expected_bbox_hash).casefold()
    ):
        raise ValueError("ROI preparation 的 bbox manifest SHA-256 不一致")
    roi_size = roi.get("size")
    roi_margin = roi.get("margin")
    jpeg_quality = roi.get("jpeg_quality")
    derived_splits = payload.get("splits")
    split_summaries = (
        [item for item in derived_splits.values() if isinstance(item, dict)]
        if isinstance(derived_splits, dict)
        else []
    )
    split_counts_valid = bool(split_summaries) and all(
        isinstance(item.get(field), int)
        and not isinstance(item.get(field), bool)
        and item[field] >= 0
        for item in split_summaries
        for field in ("selected_segments", "written_samples", "failures")
    )
    total_selected = (
        sum(int(item["selected_segments"]) for item in split_summaries)
        if split_counts_valid
        else -1
    )
    total_written = (
        sum(int(item["written_samples"]) for item in split_summaries)
        if split_counts_valid
        else -1
    )
    try:
        finite_roi_margin = math.isfinite(float(roi_margin))
    except (TypeError, ValueError, OverflowError):
        finite_roi_margin = False
    roi_contract_valid = (
        roi.get("policy") == ROI_POLICY_VERSION
        and isinstance(roi_size, int)
        and not isinstance(roi_size, bool)
        and 0 < roi_size <= 4096
        and isinstance(roi_margin, (int, float))
        and not isinstance(roi_margin, bool)
        and finite_roi_margin
        and 0.0 <= float(roi_margin) <= 10.0
        and isinstance(jpeg_quality, int)
        and not isinstance(jpeg_quality, bool)
        and 0 <= jpeg_quality <= 100
        and roi.get("selection_rule") == "largest-area-then-confidence"
        and roi.get("total_missing_bbox") == 0
        and split_counts_valid
        and all(item["failures"] == 0 for item in split_summaries)
        and roi.get("total_input") == total_selected
        and roi.get("total_written") == total_written == total_selected
    )
    if not roi_contract_valid:
        raise ValueError("ROI preparation 的裁剪策略或零缺失契约不完整")
    strategy_fields = (
        "policy",
        "size",
        "margin",
        "jpeg_quality",
        "selection_rule",
    )
    expected_roi_configuration = {
        field: roi.get(field)
        for field in strategy_fields
    }
    if configuration.get("roi") != expected_roi_configuration:
        raise ValueError(
            "ROI preparation 的 configuration.roi 与顶层 roi 策略不一致"
        )
    try:
        replayed_samples = _verify_roi_replay(
            source_manifest,
            source_rows,
            manifest_path,
            bbox_manifest,
            roi_size=roi_size,
            roi_margin=float(roi_margin),
            jpeg_quality=jpeg_quality,
            bbox_manifest_sha256=actual_bbox_hash,
            split=split,
        )
    except (cv2.error, RuntimeError, OverflowError) as exc:
        raise ValueError(f"{split} ROI 重放失败：{exc}") from exc
    if replayed_samples != manifest_samples:
        raise ValueError(f"{split} ROI 重放未覆盖全部样本")
    return {
        "source_preparation": {
            "path": portable_path(source_report),
            "sha256": actual_source_hash,
        },
        "source_manifest": {
            "path": portable_path(source_manifest),
            "sha256": actual_manifest_hash,
            "samples": source_samples,
            "image_hashes_verified": actual_verified,
        },
        "bbox_manifest": {
            "path": portable_path(bbox_manifest),
            "sha256": actual_bbox_hash,
        },
        "policy": ROI_POLICY_VERSION,
        "replayed_samples": replayed_samples,
    }


def _resolve_image_path(data_root: Path, image: str) -> Path:
    normalized = normalize_manifest_image_path(image)
    relative = Path(*PurePosixPath(normalized).parts)
    path = (data_root / "frames" / relative).resolve()
    frames_root = (data_root / "frames").resolve()
    if frames_root not in path.parents:
        raise ValueError(f"图片路径越出 frames 目录：{image!r}")
    return path


def _source_report_comparison(
    source_report: Path | None,
    actual_accuracy: float,
    actual_samples: int,
) -> dict[str, Any] | None:
    if source_report is None:
        return None
    payload = json.loads(source_report.read_text(encoding="utf-8"))
    metrics = payload.get("test", payload)
    expected_accuracy = metrics.get("accuracy")
    confusion = metrics.get("confusion_matrix")
    expected_samples = (
        sum(sum(int(value) for value in row) for row in confusion)
        if isinstance(confusion, list)
        else None
    )
    return {
        "path": portable_path(source_report),
        "sha256": sha256_file(source_report),
        "reported_accuracy": expected_accuracy,
        "reported_samples": expected_samples,
        "sample_count_matches": (
            expected_samples == actual_samples if expected_samples is not None else None
        ),
        "accuracy_difference_percentage_points": (
            round((actual_accuracy - float(expected_accuracy)) * 100.0, 6)
            if expected_accuracy is not None
            else None
        ),
    }


def verify_preparation_report(
    preparation_report: Path,
    manifest_path: Path,
    manifest_sha256: str,
    manifest_samples: int,
    manifest_class_counts: dict[str, int] | None = None,
    *,
    require_formal: bool = True,
) -> dict[str, Any]:
    """核对数据准备报告，防止正式复测误用被替换或不完整的清单。"""

    preparation_report = preparation_report.resolve()
    manifest_path = manifest_path.resolve()
    if not preparation_report.is_file():
        raise FileNotFoundError(f"找不到数据准备报告：{preparation_report}")
    payload = json.loads(preparation_report.read_text(encoding="utf-8"))
    schema_version = payload.get("schema_version")
    if schema_version not in {
        BASE_PREPARATION_SCHEMA,
        ROI_PREPARATION_SCHEMA,
    }:
        raise ValueError("数据准备报告 schema_version 不受支持")
    splits = payload.get("splits")
    if not isinstance(splits, dict):
        raise ValueError("数据准备报告缺少 splits")
    matches = [
        (split, summary)
        for split, summary in splits.items()
        if isinstance(summary, dict)
        and Path(str(summary.get("manifest", ""))).name == manifest_path.name
    ]
    if len(matches) != 1:
        raise ValueError(
            f"数据准备报告无法唯一匹配清单 {manifest_path.name}，匹配数为 {len(matches)}"
        )
    split, summary = matches[0]
    expected_hash = summary.get("manifest_sha256")
    if expected_hash != manifest_sha256:
        raise ValueError(
            f"{split} manifest SHA-256 与数据准备报告不一致："
            f"实际 {manifest_sha256}，报告 {expected_hash}"
        )
    failures = summary.get("failures")
    selected = summary.get("selected_segments")
    written = summary.get("written_samples")
    if failures != 0:
        raise ValueError(f"{split} 数据准备报告存在 {failures} 个抽帧失败")
    if selected != written or written != manifest_samples:
        raise ValueError(
            f"{split} 样本数不完整：selected={selected}，"
            f"written={written}，manifest={manifest_samples}"
        )
    roi_derivation = (
        _verify_roi_derivation(
            preparation_report,
            payload,
            split=split,
            summary=summary,
            manifest_path=manifest_path,
            manifest_samples=manifest_samples,
        )
        if schema_version == ROI_PREPARATION_SCHEMA
        else None
    )
    dataset = payload.get("dataset")
    archive = dataset.get("archive") if isinstance(dataset, dict) else None
    archive_hash = archive.get("sha256") if isinstance(archive, dict) else None
    if (
        not isinstance(archive_hash, str)
        or len(archive_hash) != 64
        or any(character not in "0123456789abcdef" for character in archive_hash.lower())
    ):
        raise ValueError("数据准备报告缺少有效的 archive SHA-256")
    metadata = dataset.get("metadata") if isinstance(dataset, dict) else None
    metadata_coverage = (
        archive.get("metadata_coverage")
        if isinstance(archive, dict)
        and isinstance(archive.get("metadata_coverage"), dict)
        else {}
    )
    metadata_contract = (
        archive.get("metadata_contract")
        if isinstance(archive, dict)
        and isinstance(archive.get("metadata_contract"), dict)
        else {}
    )
    metadata_by_path = (
        {
            item.get("path"): item
            for item in metadata
            if isinstance(item, dict)
            and isinstance(item.get("path"), str)
        }
        if isinstance(metadata, list)
        else {}
    )
    metadata_verified = (
        set(metadata_by_path) == set(OFFICIAL_METADATA_SHA256)
        and all(
            metadata_by_path[path].get("sha256") == expected_hash
            and metadata_by_path[path].get("expected_sha256") == expected_hash
            and metadata_by_path[path].get("official_sha256_verified") is True
            for path, expected_hash in OFFICIAL_METADATA_SHA256.items()
        )
    )
    formal_eligible = (
        isinstance(dataset, dict)
        and dataset.get("formal_eligible") is True
        and dataset.get("revision") == OFFICIAL_METADATA_REVISION
        and isinstance(archive, dict)
        and archive.get("formal_eligible") is True
        and archive.get("official_size_verified") is True
        and archive.get("official_sha256_verified") is True
        and archive.get("size_bytes") == OFFICIAL_ARCHIVE_SIZE_BYTES
        and archive_hash.casefold() == OFFICIAL_ARCHIVE_SHA256
        and archive.get("video_count") == 12_000
        and metadata_coverage.get("complete") is True
        and metadata_coverage.get("expected_video_count") == 12_000
        and metadata_coverage.get("matched_video_count") == 12_000
        and metadata_coverage.get("path_set_sha256_match") is True
        and metadata_contract.get("verified") is True
        and metadata_contract.get("total_video_count") == 12_000
        and metadata_contract.get("split_video_counts")
        == {"train": 9_600, "val": 1_200, "test": 1_200}
        and metadata_verified
        and (
            schema_version == BASE_PREPARATION_SCHEMA
            or (
                schema_version == ROI_PREPARATION_SCHEMA
                and payload.get("formal_eligible") is True
                and isinstance(roi_derivation, dict)
            )
        )
    )
    if require_formal and not formal_eligible:
        raise ValueError(
            "数据准备报告未通过官方归档、metadata 和 12,000 路径正式门禁"
        )
    class_coverage = summary.get("class_coverage")
    coverage_verified = False
    if isinstance(class_coverage, dict):
        if set(class_coverage) != set(REVIEW_CLASSES):
            raise ValueError("数据准备报告的 class_coverage 类别不完整")
        configuration = (
            payload.get("configuration")
            if isinstance(payload.get("configuration"), dict)
            else {}
        )
        exceptions = (
            configuration.get("low_support_exceptions")
            if isinstance(configuration.get("low_support_exceptions"), dict)
            else {}
        )
        coverage_total = 0
        for class_name in REVIEW_CLASSES:
            item = class_coverage.get(class_name)
            if not isinstance(item, dict):
                raise ValueError(f"{split}/{class_name} 覆盖证据不是对象")
            integer_fields = (
                "available_segments",
                "selected_segments",
                "written_samples",
                "unique_videos",
                "target_max",
            )
            if not all(
                isinstance(item.get(field), int)
                and not isinstance(item.get(field), bool)
                and item[field] >= 0
                for field in integer_fields
            ):
                raise ValueError(f"{split}/{class_name} 覆盖数量字段无效")
            available = item["available_segments"]
            selected_count = item["selected_segments"]
            written_count = item["written_samples"]
            unique_videos = item["unique_videos"]
            target_max = item["target_max"]
            status = item.get("coverage_status")
            if selected_count != written_count or unique_videos > written_count:
                raise ValueError(f"{split}/{class_name} 覆盖数量不一致")
            if status == "PASS":
                valid_status = (
                    target_max > 0
                    and available >= target_max
                    and selected_count == target_max
                )
            elif status == "LOW_SUPPORT":
                exception = (
                    exceptions.get(class_name)
                    if isinstance(exceptions.get(class_name), dict)
                    else {}
                )
                expected_available = exception.get(split)
                valid_status = (
                    target_max > 0
                    and isinstance(expected_available, int)
                    and not isinstance(expected_available, bool)
                    and item.get("low_support_expected_available")
                    == expected_available
                    and available
                    == selected_count
                    == written_count
                    == expected_available
                    and available < target_max
                )
            else:
                valid_status = False
            if not valid_status:
                raise ValueError(
                    f"{split}/{class_name} coverage_status={status!r} 与数量不一致"
                )
            if (
                manifest_class_counts is not None
                and manifest_class_counts.get(class_name, 0) != written_count
            ):
                raise ValueError(
                    f"{split}/{class_name} manifest 数量与准备报告不一致"
                )
            coverage_total += written_count
        if coverage_total != manifest_samples:
            raise ValueError(
                f"{split} class_coverage 总数 {coverage_total} "
                f"与 manifest {manifest_samples} 不一致"
            )
        coverage_verified = True
    if require_formal and not coverage_verified:
        raise ValueError("正式数据准备报告缺少完整逐类覆盖证据")
    return {
        "path": portable_path(preparation_report),
        "sha256": sha256_file(preparation_report),
        "schema_version": schema_version,
        "split": split,
        "manifest_verified": True,
        "coverage_verified": coverage_verified,
        "formal_eligible": formal_eligible,
        "class_coverage": class_coverage,
        "low_support_exceptions": exceptions if coverage_verified else {},
        "archive": archive,
        "metadata": metadata,
        "roi_derivation": roi_derivation,
    }


def evaluate_classifier(
    data_root: Path,
    manifest_path: Path,
    model_path: Path,
    *,
    dataset_kind: str,
    limit: int | None = None,
    source_report: Path | None = None,
    preparation_report: Path | None = None,
    inference_profile: str = "single",
    decision_policy: Path | None = None,
) -> dict[str, Any]:
    data_root = data_root.resolve()
    manifest_path = manifest_path.resolve()
    model_path = model_path.resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"找不到 ONNX 模型：{model_path}")
    if limit is not None and limit <= 0:
        raise ValueError("limit 必须大于 0")
    if (
        dataset_kind in {"full-frame", "roi"}
        and preparation_report is None
    ):
        raise ValueError(
            "正式 full-frame/roi 复测必须提供 preparation report"
        )
    if dataset_kind in {"full-frame", "roi"} and limit is not None:
        raise ValueError(
            "正式 full-frame/roi 复测禁止使用 limit；"
            "开发抽样请使用 dataset-kind=other 且不提供正式 preparation report"
        )

    rows = _load_rows(manifest_path)
    manifest_hash = sha256_file(manifest_path)
    manifest_class_counts = {
        class_name: sum(
            int(row["class_index"]) == class_index
            for row in rows
        )
        for class_index, class_name in enumerate(REVIEW_CLASSES)
    }
    preparation_evidence = (
        verify_preparation_report(
            preparation_report,
            manifest_path,
            manifest_hash,
            len(rows),
            manifest_class_counts,
            require_formal=dataset_kind in {"full-frame", "roi"},
        )
        if preparation_report is not None
        else None
    )
    if preparation_evidence is not None:
        validate_preparation_kind(
            dataset_kind,
            preparation_evidence.get("schema_version"),
        )
    selected_rows = rows[:limit] if limit is not None else rows
    image_records: list[tuple[Path, int, str]] = []
    image_hashes_verified = 0
    formal_images_required = bool(
        preparation_evidence
        and preparation_evidence.get("formal_eligible") is True
    )
    for row in selected_rows:
        image = row["image"]
        try:
            class_index = int(row["class_index"])
        except ValueError as exc:
            raise ValueError(f"样本 {image!r} 的 class_index 不是整数") from exc
        if not 0 <= class_index < len(REVIEW_CLASSES):
            raise ValueError(f"样本 {image!r} 的 class_index 超出范围")
        image_path = _resolve_image_path(data_root, image)
        if not image_path.is_file():
            raise FileNotFoundError(f"找不到测试图片：{image_path}")
        expected_image_hash = row.get("image_sha256", "").strip().casefold()
        valid_image_hash = (
            len(expected_image_hash) == 64
            and all(
                character in "0123456789abcdef"
                for character in expected_image_hash
            )
        )
        if formal_images_required and not valid_image_hash:
            raise ValueError(f"正式样本缺少有效 image_sha256：{image}")
        if valid_image_hash:
            actual_image_hash = sha256_file(image_path)
            if actual_image_hash != expected_image_hash:
                raise ValueError(
                    f"测试图片 SHA-256 与 manifest 不一致：{image}"
                )
            image_hashes_verified += 1
        image_records.append((image_path, class_index, image))

    backend = OpenCvOnnxReviewBackend(
        model_path,
        inference_profile=inference_profile,
    )
    policy_payload = None
    policy_threshold = None
    if decision_policy is not None:
        decision_policy = decision_policy.resolve()
        policy_payload = load_nonfall_rejection_policy(
            decision_policy,
            model_path,
            inference_profile,
        )
        policy_threshold = float(policy_payload["nonfall_threshold"])
    backend.warmup(224, 10)
    confusion = np.zeros((len(REVIEW_CLASSES), len(REVIEW_CLASSES)), dtype=np.int64)
    raw_confusion = np.zeros_like(confusion)
    latencies_ms: list[float] = []
    misclassified: list[dict[str, Any]] = []
    features = SkeletonFeatures()
    started = time.perf_counter()

    for image_path, actual, image_name in image_records:
        frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError(f"OpenCV 无法解码测试图片：{image_path}")
        inference_started = time.perf_counter()
        probabilities = backend.infer(frame, features)
        latencies_ms.append((time.perf_counter() - inference_started) * 1000.0)
        raw_predicted = int(np.argmax(probabilities))
        raw_confusion[actual, raw_predicted] += 1
        predicted = (
            nonfall_rejection_prediction(probabilities, policy_threshold)
            if policy_threshold is not None
            else raw_predicted
        )
        confusion[actual, predicted] += 1
        if predicted != actual and len(misclassified) < 200:
            misclassified.append(
                {
                    "image": image_name,
                    "actual": REVIEW_CLASSES[actual],
                    "predicted": REVIEW_CLASSES[predicted],
                    "confidence": round(float(probabilities[predicted]), 6),
                    "raw_predicted": REVIEW_CLASSES[raw_predicted],
                    "nonfall_probability": round(float(np.sum(probabilities[:-1])), 6),
                }
            )

    metrics = confusion_metrics(confusion)
    report = {
        "schema_version": "fallguard-classifier-accuracy-v1",
        "evidence_scope": "本机 ONNX 复测",
        "dataset_kind": dataset_kind,
        "backend": "OpenCV DNN CPU",
        "environment": {
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "platform": platform.platform(),
        },
        "model": {
            "path": portable_path(model_path),
            "size_bytes": model_path.stat().st_size,
            "sha256": sha256_file(model_path),
            "classes": list(REVIEW_CLASSES),
            "inference_profile": inference_profile,
            "inference_views": list(backend.inference_views),
        },
        "dataset": {
            "root": portable_path(data_root),
            "manifest": portable_path(manifest_path),
            "manifest_sha256": manifest_hash,
            "manifest_samples": len(rows),
            "evaluated_samples": len(image_records),
            "limited": limit is not None,
            "image_hashes_verified": image_hashes_verified,
            "all_evaluated_image_hashes_verified": (
                image_hashes_verified == len(image_records)
            ),
        },
        "metrics": metrics,
        "latency_ms": {
            "scope": "单张图片读取后，含预处理与 OpenCV DNN 推理，不含磁盘读取",
            "mean": round(float(np.mean(latencies_ms)), 6),
            "p50": round(float(percentile(latencies_ms, 50)), 6),
            "p95": round(float(percentile(latencies_ms, 95)), 6),
            "p99": round(float(percentile(latencies_ms, 99)), 6),
        },
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "misclassified_preview": misclassified,
    }
    if policy_payload is not None and decision_policy is not None:
        report["decision_policy"] = {
            "path": portable_path(decision_policy),
            "sha256": sha256_file(decision_policy),
            "schema_version": policy_payload["schema_version"],
            "selection_split": policy_payload["selection_split"],
            "nonfall_threshold": policy_threshold,
            "minimum_validation_falling_recall": policy_payload.get(
                "minimum_validation_falling_recall"
            ),
        }
        report["raw_model_metrics"] = confusion_metrics(raw_confusion)
    if preparation_evidence is not None:
        report["dataset_preparation"] = preparation_evidence
    comparison = _source_report_comparison(
        source_report.resolve() if source_report else None,
        float(metrics["accuracy"]),
        len(image_records),
    )
    if comparison is not None:
        report["source_report_comparison"] = comparison
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="复测五分类 ONNX 模型准确率")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--inference-profile",
        choices=REVIEW_INFERENCE_PROFILES,
        default="single",
        help="Review-model preprocessing and view-ensemble profile",
    )
    parser.add_argument(
        "--dataset-kind",
        required=True,
        choices=("full-frame", "roi", "other"),
        help="明确测试图片是整帧、统一 ROI 还是其他口径",
    )
    parser.add_argument("--limit", type=int, help="仅用于流水线调试，不得作为正式准确率")
    parser.add_argument("--source-report", type=Path, help="可选：与历史报告对照")
    parser.add_argument(
        "--preparation-report",
        type=Path,
        help="正式 OmniFall 复测必须提供，用于核对 manifest 和 archive 哈希",
    )
    parser.add_argument(
        "--decision-policy",
        type=Path,
        help="可选：仅由 validation 选定并绑定模型哈希的非跌倒排除策略",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = evaluate_classifier(
        args.data_root,
        args.manifest,
        args.model,
        dataset_kind=args.dataset_kind,
        limit=args.limit,
        source_report=args.source_report,
        preparation_report=args.preparation_report,
        inference_profile=args.inference_profile,
        decision_policy=args.decision_policy,
    )
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    metrics = report["metrics"]
    print(
        f"准确率复测完成：samples={report['dataset']['evaluated_samples']}，"
        f"accuracy={metrics['accuracy']:.4f}，macro_f1={metrics['macro_f1']:.4f}"
    )
    print(f"报告：{output_path}")


if __name__ == "__main__":
    main()
