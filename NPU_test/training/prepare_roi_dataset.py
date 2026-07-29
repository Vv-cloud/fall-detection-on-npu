from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from evaluation.classifier_accuracy import (
    normalize_manifest_image_path,
    verify_preparation_report,
)
from fall_detection_mvp import REVIEW_CLASSES
from fallguard.roi import (
    BBox,
    DEFAULT_ROI_MARGIN,
    ROI_POLICY_VERSION,
    crop_person_roi,
)
from training.image_artifacts import write_jpeg_verified


REQUIRED_BOX_FIELDS = ("image", "x", "y", "w", "h")
FORMAL_BOX_FIELDS = (
    "confidence",
    "track_id",
    "bbox_source",
    "bbox_source_version",
    "bbox_model_sha256",
)
BBOX_REPORT_SCHEMA = "omnifall-detector-bbox-v1"
DETECTOR_REPORT_SCHEMA = "phasefall-person-detection-v1"
ROI_PREPARATION_SCHEMA = "phasefall-omnifall-roi-preparation-v1"
ROI_PREPARATION_REPORT_NAME = "roi_preparation_report.json"
ROI_MANIFEST_FIELDS = (
    "image_sha256",
    "roi_bbox_x",
    "roi_bbox_y",
    "roi_bbox_w",
    "roi_bbox_h",
    "roi_bbox_confidence",
    "roi_track_id",
    "roi_margin",
    "roi_size",
    "roi_policy",
    "roi_bbox_manifest_sha256",
)


@dataclass(frozen=True)
class BoxRecord:
    image: str
    bbox: BBox
    confidence: float
    track_id: str
    source: str
    source_version: str
    model_sha256: str


@dataclass(frozen=True)
class VerifiedBBoxReport:
    path: Path
    sha256: str
    schema_version: str
    model_sha256: str
    detector_report_path: Path
    detector_report_sha256: str
    detector_report_schema: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


def load_bbox_manifest(
    path: Path,
    *,
    require_formal: bool = False,
) -> dict[str, list[BoxRecord]]:
    """读取归一化人体框；正式模式约束 track 身份与完整来源。"""

    if not path.is_file():
        raise FileNotFoundError(f"找不到 bbox 清单：{path}")

    records: dict[str, list[BoxRecord]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        missing_fields = [
            field for field in REQUIRED_BOX_FIELDS if field not in fieldnames
        ]
        if require_formal:
            missing_fields.extend(
                field for field in FORMAL_BOX_FIELDS if field not in fieldnames
            )
        if missing_fields:
            raise ValueError(f"bbox 清单缺少字段：{missing_fields}")

        for line_number, row in enumerate(reader, start=2):
            image = normalize_manifest_image_path(row["image"])
            try:
                bbox = BBox(
                    float(row["x"]),
                    float(row["y"]),
                    float(row["w"]),
                    float(row["h"]),
                )
                confidence = float(row.get("confidence") or 0.0)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"bbox 清单第 {line_number} 行格式错误") from exc
            numeric = (
                bbox.x,
                bbox.y,
                bbox.w,
                bbox.h,
                confidence,
            )
            if not all(math.isfinite(value) for value in numeric):
                raise ValueError(f"bbox 清单第 {line_number} 行包含 NaN 或 Inf")
            if bbox.w <= 0 or bbox.h <= 0:
                raise ValueError(f"bbox 清单第 {line_number} 行宽高必须大于 0")
            if not 0.0 <= confidence <= 1.0:
                raise ValueError(
                    f"bbox 清单第 {line_number} 行 confidence 必须位于 [0, 1]"
                )
            if (
                bbox.x >= 1.0
                or bbox.y >= 1.0
                or bbox.x + bbox.w <= 0.0
                or bbox.y + bbox.h <= 0.0
            ):
                raise ValueError(f"bbox 清单第 {line_number} 行未与图片范围相交")
            track_id = str(row.get("track_id") or "").strip()
            source = str(row.get("bbox_source") or "").strip()
            source_version = str(row.get("bbox_source_version") or "").strip()
            model_sha256 = (
                str(row.get("bbox_model_sha256") or "").strip().casefold()
            )
            if require_formal:
                if not track_id:
                    raise ValueError(
                        f"正式 bbox 清单第 {line_number} 行 track_id 不能为空"
                    )
                if any(
                    existing.track_id == track_id
                    for existing in records.get(image, ())
                ):
                    raise ValueError(
                        "正式 bbox 清单存在同图同 track_id 重复记录："
                        f"{image} / {track_id}"
                    )
                if not source or not source_version:
                    raise ValueError(
                        f"正式 bbox 清单第 {line_number} 行缺少检测器来源"
                    )
                if not _is_sha256(model_sha256):
                    raise ValueError(
                        f"正式 bbox 清单第 {line_number} 行模型 SHA-256 无效"
                    )
            records.setdefault(image, []).append(
                BoxRecord(
                    image=image,
                    bbox=bbox.clipped(),
                    confidence=confidence,
                    track_id=track_id,
                    source=source,
                    source_version=source_version,
                    model_sha256=model_sha256,
                )
            )
    return records


def select_person_box(records: Sequence[BoxRecord]) -> BoxRecord:
    if not records:
        raise ValueError("人体框候选不能为空")
    return max(records, key=lambda record: (record.bbox.area, record.confidence))


def load_split_manifest(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(f"找不到数据清单：{path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        if "image" not in fieldnames:
            raise ValueError(f"数据清单缺少 image 字段：{path}")
        rows = [dict(row) for row in reader]
    return fieldnames, rows


def _manifest_class_counts(
    rows: Sequence[dict[str, str]],
    *,
    split: str,
) -> dict[str, int]:
    """严格统计五分类 manifest，供正式 source preparation 复核。"""

    counts = {class_name: 0 for class_name in REVIEW_CLASSES}
    images: set[str] = set()
    for line_number, row in enumerate(rows, start=2):
        image = normalize_manifest_image_path(row.get("image"))
        if image in images:
            raise ValueError(
                f"{split} 源 manifest 第 {line_number} 行图片重复：{image}"
            )
        images.add(image)
        raw_index = str(row.get("class_index", "")).strip()
        try:
            class_index = int(raw_index)
        except ValueError as exc:
            raise ValueError(
                f"{split} 源 manifest 第 {line_number} 行 class_index 无效"
            ) from exc
        if str(class_index) != raw_index or not 0 <= class_index < len(REVIEW_CLASSES):
            raise ValueError(
                f"{split} 源 manifest 第 {line_number} 行 class_index 无效"
            )
        counts[REVIEW_CLASSES[class_index]] += 1
    return counts


def _verify_source_image_hashes(
    data_root: Path,
    rows: Sequence[dict[str, str]],
    *,
    split: str,
) -> int:
    """逐图核对正式全帧 manifest，防止篡改源图被重新签名为合法 ROI。"""

    frames_root = (data_root / "frames").resolve()
    verified = 0
    for line_number, row in enumerate(rows, start=2):
        image = normalize_manifest_image_path(row.get("image"))
        expected_hash = str(row.get("image_sha256", "")).strip().casefold()
        if (
            len(expected_hash) != 64
            or any(character not in "0123456789abcdef" for character in expected_hash)
        ):
            raise ValueError(
                f"{split} 源 manifest 第 {line_number} 行缺少有效 image_sha256"
            )
        image_path = (frames_root / image).resolve()
        if frames_root not in image_path.parents or not image_path.is_file():
            raise FileNotFoundError(f"找不到正式源图片：{image_path}")
        actual_hash = sha256_file(image_path)
        if actual_hash != expected_hash:
            raise ValueError(
                f"{split} 源图片 SHA-256 与 manifest 不一致：{image}"
            )
        verified += 1
    return verified


def _reference_path(path: Path, report_parent: Path) -> str:
    """优先记录相对派生报告的路径，跨盘符时退回绝对路径。"""

    try:
        relative = Path(os.path.relpath(path.resolve(), report_parent.resolve()))
    except ValueError:
        return str(path.resolve())
    return relative.as_posix()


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


def _strict_nonnegative_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"正式 bbox report 的 {field} 必须是非负整数")
    return value


def _resolve_report_reference(
    report_path: Path,
    raw_reference: Any,
    field: str,
) -> Path:
    if not isinstance(raw_reference, str) or not raw_reference.strip():
        raise ValueError(f"正式 bbox report 缺少 {field} 路径")
    candidate = Path(raw_reference.strip())
    if not candidate.is_absolute():
        candidate = report_path.parent / candidate
    return candidate.resolve()


def _verify_formal_bbox_report(
    report_path: Path,
    bbox_manifest: Path,
    bbox_manifest_sha256: str,
    boxes_by_image: dict[str, list[BoxRecord]],
    expected_images: set[str],
) -> VerifiedBBoxReport:
    """验证正式人体框报告、模型身份、覆盖率与上游检测报告。"""

    payload = _load_json_object(report_path, "正式 bbox report")
    schema_version = payload.get("schema_version")
    if schema_version != BBOX_REPORT_SCHEMA:
        raise ValueError(
            "正式 bbox report schema_version 无效："
            f"{schema_version!r}"
        )
    if payload.get("formal_eligible") is not True:
        raise ValueError("正式 bbox report 的 formal_eligible 必须为 true")

    output_reference = payload.get("output_manifest")
    reported_manifest_sha256 = str(
        payload.get("output_manifest_sha256") or ""
    ).strip().casefold()
    reported_row_count = payload.get("box_count")
    resolved_manifest = _resolve_report_reference(
        report_path,
        output_reference,
        "output_manifest",
    )
    if resolved_manifest != bbox_manifest:
        raise ValueError(
            "正式 bbox report 引用的 person_boxes CSV 与输入不一致"
        )
    if (
        not _is_sha256(reported_manifest_sha256)
        or reported_manifest_sha256 != bbox_manifest_sha256
    ):
        raise ValueError(
            "正式 bbox report 的 person_boxes CSV SHA-256 与输入不一致"
        )

    actual_row_count = sum(len(records) for records in boxes_by_image.values())
    if (
        _strict_nonnegative_int(
            reported_row_count,
            "box_count",
        )
        != actual_row_count
    ):
        raise ValueError("正式 bbox report 的 person_boxes 行数与输入不一致")

    model_sha256 = str(
        payload.get("model_sha256") or ""
    ).strip().casefold()
    if not _is_sha256(model_sha256):
        raise ValueError("正式 bbox report 缺少有效模型 SHA-256")
    provenance = {
        (record.source, record.source_version, record.model_sha256)
        for records in boxes_by_image.values()
        for record in records
    }
    if len(provenance) != 1:
        raise ValueError("正式 bbox 清单必须对应唯一检测器版本与模型 SHA-256")
    source, source_version, manifest_model_sha256 = next(iter(provenance))
    if manifest_model_sha256 != model_sha256:
        raise ValueError("正式 bbox report 的模型 SHA-256 与清单不一致")
    if (
        payload.get("detector") != source
        or payload.get("detector_version") != source_version
    ):
        raise ValueError("正式 bbox report 的检测器身份与清单不一致")

    coverage = payload.get("coverage")
    if not isinstance(coverage, dict):
        raise ValueError("正式 bbox report 缺少 coverage")
    expected_count = _strict_nonnegative_int(
        coverage.get("expected_images"),
        "coverage.expected_images",
    )
    covered_count = _strict_nonnegative_int(
        coverage.get("covered_images"),
        "coverage.covered_images",
    )
    missing_count = _strict_nonnegative_int(
        coverage.get("missing_images"),
        "coverage.missing_images",
    )
    actual_covered = len(set(boxes_by_image) & expected_images)
    actual_missing = len(expected_images - set(boxes_by_image))
    if expected_count != len(expected_images):
        raise ValueError("正式 bbox report 的预期图片数与源 manifest 不一致")
    if covered_count != actual_covered:
        raise ValueError("正式 bbox report 的人体框覆盖图片数与清单不一致")
    if missing_count != actual_missing:
        raise ValueError("正式 bbox report 的缺失图片数与清单不一致")
    try:
        missing_rate = float(coverage.get("missing_rate"))
    except (TypeError, ValueError) as exc:
        raise ValueError("正式 bbox report 的缺失率格式无效") from exc
    if not math.isfinite(missing_rate) or missing_rate != 0.0:
        raise ValueError("正式 bbox report 必须达到人体框零缺失")
    if covered_count != expected_count or missing_count != 0:
        raise ValueError("正式 bbox report 必须达到人体框零缺失")
    compatibility_counts = {
        "expected_image_count": expected_count,
        "covered_image_count": covered_count,
        "missing_image_count": missing_count,
    }
    for field, expected_value in compatibility_counts.items():
        if (
            _strict_nonnegative_int(payload.get(field), field)
            != expected_value
        ):
            raise ValueError(
                f"正式 bbox report 的 {field} 与 coverage 不一致"
            )
    try:
        compatibility_missing_rate = float(payload.get("missing_rate"))
    except (TypeError, ValueError) as exc:
        raise ValueError("正式 bbox report 的 missing_rate 格式无效") from exc
    if (
        not math.isfinite(compatibility_missing_rate)
        or compatibility_missing_rate != missing_rate
    ):
        raise ValueError(
            "正式 bbox report 的 missing_rate 与 coverage 不一致"
        )
    if "extra_images" in coverage:
        extra_count = _strict_nonnegative_int(
            coverage.get("extra_images"),
            "coverage.extra_images",
        )
        if extra_count != 0:
            raise ValueError("正式 bbox report 不允许引用未知额外图片")

    detector_report = payload.get("detector_report")
    if not isinstance(detector_report, dict):
        raise ValueError("正式 bbox report 缺少 detector_report")
    detector_report_schema = detector_report.get("schema_version")
    if detector_report_schema != DETECTOR_REPORT_SCHEMA:
        raise ValueError(
            "正式 bbox report 的 detector_report schema_version 无效"
        )
    detector_report_sha256 = str(
        detector_report.get("sha256") or ""
    ).strip().casefold()
    if not _is_sha256(detector_report_sha256):
        raise ValueError("正式 bbox report 缺少有效 detector_report SHA-256")
    detector_report_path = _resolve_report_reference(
        report_path,
        detector_report.get("path"),
        "detector_report",
    )
    if not detector_report_path.is_file():
        raise FileNotFoundError(
            f"找不到正式 detector report：{detector_report_path}"
        )
    if sha256_file(detector_report_path) != detector_report_sha256:
        raise ValueError("正式 detector report 的 SHA-256 与 bbox report 不一致")
    detector_payload = _load_json_object(
        detector_report_path,
        "正式 detector report",
    )
    if detector_payload.get("schema_version") != DETECTOR_REPORT_SCHEMA:
        raise ValueError("正式 detector report schema_version 无效")
    if detector_payload.get("formal_eligible") is not True:
        raise ValueError("正式 detector report 的 formal_eligible 必须为 true")
    detector_model = detector_payload.get("model")
    if isinstance(detector_model, dict):
        detector_model_sha256 = str(
            detector_model.get("sha256") or ""
        ).strip().casefold()
    else:
        detector_model_sha256 = str(
            detector_payload.get("model_sha256") or ""
        ).strip().casefold()
    if detector_model_sha256 != model_sha256:
        raise ValueError("正式 detector report 与 bbox report 的模型 SHA-256 不一致")

    return VerifiedBBoxReport(
        path=report_path,
        sha256=sha256_file(report_path),
        schema_version=str(schema_version),
        model_sha256=model_sha256,
        detector_report_path=detector_report_path,
        detector_report_sha256=detector_report_sha256,
        detector_report_schema=str(detector_report_schema),
    )


def _format_float(value: float) -> str:
    return f"{value:.8f}".rstrip("0").rstrip(".")


def convert_dataset(
    data_root: Path,
    bbox_manifest: Path,
    output_root: Path,
    source_preparation_report: Path | None = None,
    bbox_report: Path | None = None,
    splits: Sequence[str] = ("train", "val", "test"),
    roi_size: int = 256,
    roi_margin: float = DEFAULT_ROI_MARGIN,
    jpeg_quality: int = 90,
    max_missing_rate: float = 0.0,
) -> dict[str, Any]:
    if roi_size <= 0:
        raise ValueError("ROI 输出尺寸必须大于 0")
    if not math.isfinite(roi_margin) or roi_margin < 0:
        raise ValueError("ROI 扩边比例必须是大于等于 0 的有限数")
    if not 0.0 <= max_missing_rate <= 1.0:
        raise ValueError("允许缺失率必须位于 0 到 1 之间")

    data_root = data_root.resolve()
    bbox_manifest = bbox_manifest.resolve()
    output_root = output_root.resolve()
    source_preparation_path = (
        source_preparation_report.resolve()
        if source_preparation_report is not None
        else None
    )
    bbox_report_path = bbox_report.resolve() if bbox_report is not None else None
    formal_mode = source_preparation_path is not None
    if formal_mode and bbox_report_path is None:
        raise ValueError(
            "正式 ROI preparation 必须提供 --bbox-report"
        )
    bbox_manifest_input_sha256 = sha256_file(bbox_manifest)
    boxes_by_image = load_bbox_manifest(
        bbox_manifest,
        require_formal=formal_mode,
    )

    manifests: dict[str, tuple[list[str], list[dict[str, str]]]] = {}
    source_manifest_evidence: dict[str, dict[str, Any]] = {}
    missing_boxes: list[str] = []
    missing_images: list[str] = []
    expected_images: set[str] = set()
    total_rows = 0
    for split in splits:
        manifest_path = data_root / f"{split}_manifest.csv"
        fieldnames, rows = load_split_manifest(manifest_path)
        manifests[split] = (fieldnames, rows)
        total_rows += len(rows)
        for row in rows:
            image = normalize_manifest_image_path(row["image"])
            if formal_mode and image in expected_images:
                raise ValueError(
                    f"正式源 manifest 跨划分重复引用图片：{image}"
                )
            expected_images.add(image)
            if image not in boxes_by_image:
                missing_boxes.append(image)
            if not (data_root / "frames" / image).is_file():
                missing_images.append(image)

    if total_rows == 0:
        raise ValueError("输入数据清单没有样本")
    if missing_images:
        preview = sorted(set(missing_images))[:5]
        raise FileNotFoundError(f"存在缺失源图片，共 {len(missing_images)} 个：{preview}")
    unknown_box_images = sorted(set(boxes_by_image) - expected_images)
    if formal_mode and unknown_box_images:
        raise ValueError(
            "正式 bbox 清单引用未知额外图片："
            f"共 {len(unknown_box_images)} 个，示例 {unknown_box_images[:5]}"
        )
    source_preparation_payload: dict[str, Any] | None = None
    source_preparation_sha256: str | None = None
    verified_bbox_report: VerifiedBBoxReport | None = None
    if source_preparation_path is not None:
        if not source_preparation_path.is_file():
            raise FileNotFoundError(
                f"找不到正式源 preparation report：{source_preparation_path}"
            )
        try:
            loaded_source = json.loads(
                source_preparation_path.read_text(encoding="utf-8")
            )
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError("正式源 preparation report 不是有效 UTF-8 JSON") from exc
        if not isinstance(loaded_source, dict):
            raise ValueError("正式源 preparation report 根节点必须是 JSON object")
        if (
            loaded_source.get("schema_version")
            != "phasefall-omnifall-preparation-v1"
        ):
            raise ValueError("正式 ROI 必须直接派生自全帧 preparation report")
        source_preparation_payload = loaded_source
        source_preparation_sha256 = sha256_file(source_preparation_path)
        for split, (_, rows) in manifests.items():
            manifest_path = data_root / f"{split}_manifest.csv"
            manifest_hash = sha256_file(manifest_path)
            class_counts = _manifest_class_counts(rows, split=split)
            source_evidence = verify_preparation_report(
                source_preparation_path,
                manifest_path,
                manifest_hash,
                len(rows),
                class_counts,
                require_formal=True,
            )
            if source_evidence.get("split") != split:
                raise ValueError(
                    f"正式源 preparation report 划分不一致："
                    f"请求 {split}，报告 {source_evidence.get('split')}"
                )
            verified_images = _verify_source_image_hashes(
                data_root,
                rows,
                split=split,
            )
            source_manifest_evidence[split] = {
                "path": _reference_path(manifest_path, output_root),
                "sha256": manifest_hash,
                "samples": len(rows),
                "image_hashes_verified": verified_images,
                "class_coverage": source_evidence["class_coverage"],
            }
        if missing_boxes:
            preview = sorted(set(missing_boxes))[:5]
            raise RuntimeError(
                "正式 ROI preparation 不允许缺失人体框："
                f"共 {len(missing_boxes)} 个，示例 {preview}"
            )
        if bbox_report_path is None:
            raise AssertionError("正式 bbox report 路径未初始化")
        verified_bbox_report = _verify_formal_bbox_report(
            bbox_report_path,
            bbox_manifest,
            bbox_manifest_input_sha256,
            boxes_by_image,
            expected_images,
        )
    missing_rate = len(missing_boxes) / total_rows
    if missing_rate > max_missing_rate:
        preview = sorted(set(missing_boxes))[:5]
        raise RuntimeError(
            f"人体框缺失率 {missing_rate:.2%} 超过允许值 {max_missing_rate:.2%}：{preview}"
        )

    output_frames = output_root / "frames"
    split_reports: dict[str, dict[str, Any]] = {}
    for split, (fieldnames, rows) in manifests.items():
        output_rows: list[dict[str, str]] = []
        skipped = 0
        for row in rows:
            image = normalize_manifest_image_path(row["image"])
            candidates = boxes_by_image.get(image, [])
            if not candidates:
                skipped += 1
                continue
            selected = select_person_box(candidates)
            source_path = data_root / "frames" / image
            if source_preparation_path is not None:
                source_bytes = source_path.read_bytes()
                expected_source_hash = str(
                    row.get("image_sha256", "")
                ).strip().casefold()
                if hashlib.sha256(source_bytes).hexdigest() != expected_source_hash:
                    raise ValueError(
                        f"{split} 源图片 SHA-256 与 manifest 不一致：{image}"
                    )
                frame = cv2.imdecode(
                    np.frombuffer(source_bytes, dtype=np.uint8),
                    cv2.IMREAD_COLOR,
                )
            else:
                frame = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
            if frame is None:
                raise RuntimeError(f"OpenCV 无法读取图片：{source_path}")
            roi = crop_person_roi(
                frame,
                selected.bbox,
                roi_size,
                roi_margin,
            )
            destination = output_frames / image
            image_sha256 = write_jpeg_verified(
                destination,
                roi,
                jpeg_quality,
            )

            output_row = dict(row)
            output_row.update(
                {
                    "image": image,
                    "image_sha256": image_sha256,
                    "roi_bbox_x": _format_float(selected.bbox.x),
                    "roi_bbox_y": _format_float(selected.bbox.y),
                    "roi_bbox_w": _format_float(selected.bbox.w),
                    "roi_bbox_h": _format_float(selected.bbox.h),
                    "roi_bbox_confidence": _format_float(selected.confidence),
                    "roi_track_id": selected.track_id,
                    "roi_margin": _format_float(roi_margin),
                    "roi_size": str(roi_size),
                    "roi_policy": ROI_POLICY_VERSION,
                    "roi_bbox_manifest_sha256": (
                        bbox_manifest_input_sha256
                    ),
                }
            )
            output_rows.append(output_row)

        output_manifest = output_root / f"{split}_manifest.csv"
        output_manifest.parent.mkdir(parents=True, exist_ok=True)
        output_fields = fieldnames + [
            field for field in ROI_MANIFEST_FIELDS if field not in fieldnames
        ]
        with output_manifest.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=output_fields)
            writer.writeheader()
            writer.writerows(output_rows)
        split_reports[split] = {
            "input": len(rows),
            "written": len(output_rows),
            "skipped_missing_bbox": skipped,
            "manifest": output_manifest.name,
            "manifest_sha256": sha256_file(output_manifest),
        }

    report = {
        "schema_version": "fallguard-roi-report-v1",
        "roi_policy": ROI_POLICY_VERSION,
        "roi_size": roi_size,
        "roi_margin": roi_margin,
        "selection_rule": "largest-area-then-confidence",
        "bbox_manifest": bbox_manifest.name,
        "bbox_manifest_sha256": sha256_file(bbox_manifest),
        "total_input": total_rows,
        "total_missing_bbox": len(missing_boxes),
        "missing_rate": round(missing_rate, 8),
        "splits": split_reports,
    }
    if (
        source_preparation_path is not None
        and source_preparation_payload is not None
        and source_preparation_sha256 is not None
    ):
        source_dataset = source_preparation_payload.get("dataset")
        source_configuration = source_preparation_payload.get("configuration")
        if not isinstance(source_dataset, dict):
            raise ValueError("正式源 preparation report 缺少 dataset")
        if not isinstance(source_configuration, dict):
            source_configuration = {}
        if sha256_file(source_preparation_path) != source_preparation_sha256:
            raise ValueError("正式源 preparation report 在 ROI 转换期间发生变化")
        if sha256_file(bbox_manifest) != bbox_manifest_input_sha256:
            raise ValueError("bbox manifest 在 ROI 转换期间发生变化")
        if verified_bbox_report is None:
            raise AssertionError("正式 bbox report 尚未完成验证")
        if sha256_file(verified_bbox_report.path) != verified_bbox_report.sha256:
            raise ValueError("正式 bbox report 在 ROI 转换期间发生变化")
        if (
            sha256_file(verified_bbox_report.detector_report_path)
            != verified_bbox_report.detector_report_sha256
        ):
            raise ValueError("正式 detector report 在 ROI 转换期间发生变化")
        derived_splits: dict[str, dict[str, Any]] = {}
        for split, split_report in split_reports.items():
            source_evidence = source_manifest_evidence[split]
            derived_splits[split] = {
                "manifest": split_report["manifest"],
                "manifest_sha256": split_report["manifest_sha256"],
                "selected_segments": split_report["written"],
                "written_samples": split_report["written"],
                "failures": split_report["skipped_missing_bbox"],
                "class_coverage": source_evidence["class_coverage"],
                "source_manifest": {
                    key: value
                    for key, value in source_evidence.items()
                    if key != "class_coverage"
                },
            }
        derived_report = {
            "schema_version": ROI_PREPARATION_SCHEMA,
            "formal_eligible": True,
            "dataset": source_dataset,
            "source_preparation": {
                "path": _reference_path(
                    source_preparation_path,
                    output_root,
                ),
                "sha256": source_preparation_sha256,
                "schema_version": "phasefall-omnifall-preparation-v1",
            },
            "configuration": {
                **source_configuration,
                "roi": {
                    "policy": ROI_POLICY_VERSION,
                    "size": roi_size,
                    "margin": roi_margin,
                    "jpeg_quality": jpeg_quality,
                    "selection_rule": "largest-area-then-confidence",
                },
            },
            "roi": {
                "policy": ROI_POLICY_VERSION,
                "size": roi_size,
                "margin": roi_margin,
                "jpeg_quality": jpeg_quality,
                "selection_rule": "largest-area-then-confidence",
                "bbox_manifest": {
                    "path": _reference_path(bbox_manifest, output_root),
                    "sha256": bbox_manifest_input_sha256,
                },
                "bbox_report": {
                    "path": _reference_path(
                        verified_bbox_report.path,
                        output_root,
                    ),
                    "sha256": verified_bbox_report.sha256,
                    "schema_version": verified_bbox_report.schema_version,
                    "model_sha256": verified_bbox_report.model_sha256,
                    "detector_report": {
                        "path": _reference_path(
                            verified_bbox_report.detector_report_path,
                            output_root,
                        ),
                        "sha256": (
                            verified_bbox_report.detector_report_sha256
                        ),
                        "schema_version": (
                            verified_bbox_report.detector_report_schema
                        ),
                    },
                },
                "total_input": total_rows,
                "total_written": sum(
                    int(item["written"]) for item in split_reports.values()
                ),
                "total_missing_bbox": len(missing_boxes),
            },
            "splits": derived_splits,
        }
        derived_path = output_root / ROI_PREPARATION_REPORT_NAME
        derived_path.write_text(
            json.dumps(derived_report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        report["formal_eligible"] = True
        report["source_preparation"] = derived_report["source_preparation"]
        report["bbox_report"] = derived_report["roi"]["bbox_report"]
        report["derived_preparation"] = {
            "path": derived_path.name,
            "sha256": sha256_file(derived_path),
            "schema_version": ROI_PREPARATION_SCHEMA,
        }
    else:
        report["formal_eligible"] = False
    (output_root / "roi_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="按运行时统一规则生成训练人体 ROI")
    parser.add_argument("--data-root", type=Path, default=Path("data/omnifall"))
    parser.add_argument("--bbox-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("data/omnifall_roi"))
    parser.add_argument(
        "--source-preparation-report",
        type=Path,
        help=(
            "正式 ROI 必须提供全帧 preparation_report.json；"
            "转换器会核对源 manifest、逐图 SHA-256 和官方数据身份"
        ),
    )
    parser.add_argument(
        "--bbox-report",
        type=Path,
        help=(
            "正式 ROI 必须提供可追溯的 bbox report；"
            "转换器会核对 person_boxes、模型、覆盖率与 detector report"
        ),
    )
    parser.add_argument("--splits", nargs="+", default=("train", "val", "test"))
    parser.add_argument("--roi-size", type=int, default=256)
    parser.add_argument("--roi-margin", type=float, default=DEFAULT_ROI_MARGIN)
    parser.add_argument("--jpeg-quality", type=int, default=90)
    parser.add_argument("--max-missing-rate", type=float, default=0.0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = convert_dataset(
        data_root=args.data_root,
        bbox_manifest=args.bbox_manifest,
        output_root=args.output_root,
        source_preparation_report=args.source_preparation_report,
        bbox_report=args.bbox_report,
        splits=args.splits,
        roi_size=args.roi_size,
        roi_margin=args.roi_margin,
        jpeg_quality=args.jpeg_quality,
        max_missing_rate=args.max_missing_rate,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
