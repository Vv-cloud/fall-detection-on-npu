from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2


OFFICIAL_LABEL_FIELDS = (
    "path",
    "label",
    "start",
    "end",
    "subject",
    "cam",
    "dataset",
)
BBOX_FIELD_GROUPS = (
    frozenset(("x", "y", "w", "h")),
    frozenset(("x1", "y1", "x2", "y2")),
    frozenset(("bbox_x", "bbox_y", "bbox_w", "bbox_h")),
)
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
OUTPUT_FIELDS = (
    "image",
    "x",
    "y",
    "w",
    "h",
    "confidence",
    "track_id",
    "bbox_source",
    "bbox_source_version",
    "bbox_model_sha256",
    "source_width",
    "source_height",
)
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
PREPARATION_SCHEMA = "phasefall-omnifall-preparation-v1"
DETECTOR_REPORT_SCHEMA = "phasefall-person-detection-v1"
BBOX_REPORT_SCHEMA = "omnifall-detector-bbox-v1"


@dataclass(frozen=True)
class Detection:
    image: str
    source_image_sha256: str
    x: float
    y: float
    w: float
    h: float
    confidence: float
    track_id: str
    detector: str
    detector_version: str
    model_sha256: str
    source_width: int
    source_height: int

    @property
    def area(self) -> float:
        return self.w * self.h


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_relative_path(value: str, field: str) -> str:
    raw = value.strip().replace("\\", "/")
    candidate = Path(raw)
    if (
        not raw
        or raw.startswith("/")
        or candidate.is_absolute()
        or bool(candidate.drive)
        or ".." in candidate.parts
    ):
        raise ValueError(f"{field} 必须是安全的相对路径：{value!r}")
    return candidate.as_posix()


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(f"找不到 CSV 文件：{path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        return fields, [dict(row) for row in reader]


def _read_json_object(path: Path, description: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"找不到{description}：{path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{description}不是有效的 UTF-8 JSON：{path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{description}根节点必须是 JSON object：{path}")
    return payload


def _has_bbox_fields(fields: Iterable[str]) -> bool:
    field_set = {field.strip().lower() for field in fields}
    return any(group <= field_set for group in BBOX_FIELD_GROUPS)


def audit_official_metadata(root: Path) -> dict[str, Any]:
    """审计本地 OmniFall 标签与随机划分能否直接生成真实人体框。"""

    root = root.resolve()
    label_path = root / "labels" / "of-syn.csv"
    label_fields, label_rows = _read_csv(label_path)
    missing_core = [field for field in OFFICIAL_LABEL_FIELDS if field not in label_fields]
    if missing_core:
        raise ValueError(f"of-syn.csv 缺少官方核心字段：{missing_core}")

    video_paths = {
        _normalize_relative_path(row["path"], "path") for row in label_rows
    }
    split_paths: dict[str, set[str]] = {}
    split_evidence: dict[str, dict[str, Any]] = {}
    for split in ("train", "val", "test"):
        split_file = root / "splits" / "syn" / "random" / f"{split}.csv"
        fields, rows = _read_csv(split_file)
        if "path" not in fields:
            raise ValueError(f"{split_file} 缺少 path 字段")
        paths = {_normalize_relative_path(row["path"], "path") for row in rows}
        split_paths[split] = paths
        split_evidence[split] = {
            "file": f"splits/syn/random/{split}.csv",
            "sha256": sha256_file(split_file),
            "video_count": len(paths),
        }

    split_union = set().union(*split_paths.values())
    overlap = {
        "train_val": len(split_paths["train"] & split_paths["val"]),
        "train_test": len(split_paths["train"] & split_paths["test"]),
        "val_test": len(split_paths["val"] & split_paths["test"]),
    }
    spatial_fields_present = _has_bbox_fields(label_fields)
    frame_manifest_counts: dict[str, int] = {}
    for split in ("train", "val", "test"):
        manifest_path = root / f"{split}_manifest.csv"
        if manifest_path.is_file():
            fields, rows = _read_csv(manifest_path)
            if "image" not in fields:
                raise ValueError(f"{manifest_path} 缺少 image 字段")
            frame_manifest_counts[split] = len(rows)

    reason_codes: list[str] = []
    if not spatial_fields_present:
        reason_codes.append("official_segment_labels_have_no_spatial_coordinates")
    if not frame_manifest_counts:
        reason_codes.append("sampled_frame_manifests_not_available")

    return {
        "schema_version": "omnifall-bbox-readiness-v1",
        "source": "local_official_metadata",
        "labels": {
            "file": "labels/of-syn.csv",
            "sha256": sha256_file(label_path),
            "columns": label_fields,
            "segment_count": len(label_rows),
            "video_count": len(video_paths),
            "bbox_coordinate_fields_present": spatial_fields_present,
        },
        "splits": split_evidence,
        "split_integrity": {
            "overlap_video_counts": overlap,
            "videos_missing_from_splits": len(video_paths - split_union),
            "unknown_split_videos": len(split_union - video_paths),
        },
        "sampled_frame_manifest_counts": frame_manifest_counts,
        "can_generate_ground_truth_bbox_from_metadata": spatial_fields_present,
        "detector_conversion_ready": bool(frame_manifest_counts),
        "reason_codes": reason_codes,
        "boundary": (
            "该审计只判断官方本地元数据是否含真实空间标注；"
            "外部人体检测器输出属于检测派生框，不属于 OmniFall ground truth。"
        ),
    }


def _load_expected_images(
    data_root: Path,
    splits: Sequence[str],
) -> tuple[set[str], dict[str, dict[str, Any]]]:
    expected: set[str] = set()
    manifests: dict[str, dict[str, Any]] = {}
    for split in splits:
        manifest_path = data_root / f"{split}_manifest.csv"
        fields, rows = _read_csv(manifest_path)
        if "image" not in fields:
            raise ValueError(f"{manifest_path} 缺少 image 字段")
        images: list[str] = []
        image_hashes: dict[str, str] = {}
        for row in rows:
            image = _normalize_relative_path(row["image"], "image")
            if image in expected:
                raise ValueError(f"多个数据划分重复引用图像：{image}")
            expected.add(image)
            images.append(image)
            raw_image_sha256 = str(row.get("image_sha256", "")).strip().casefold()
            if raw_image_sha256:
                image_hashes[image] = raw_image_sha256
        manifests[split] = {
            "path": manifest_path.resolve(),
            "sha256": sha256_file(manifest_path),
            "samples": len(rows),
            "images": images,
            "image_hashes": image_hashes,
        }
    if not expected:
        raise ValueError("输入数据清单没有图像")
    return expected, manifests


def _required_detection_fields(fields: Sequence[str]) -> None:
    missing = [field for field in DETECTION_FIELDS if field not in fields]
    if missing:
        raise ValueError(f"检测清单缺少字段：{missing}")


def _parse_detection(
    row: dict[str, str],
    line_number: int,
    expected_images: set[str],
    data_root: Path,
) -> Detection | None:
    image = _normalize_relative_path(row["image"], "image")
    if image not in expected_images:
        raise ValueError(f"检测清单第 {line_number} 行引用未知图像：{image}")
    if row["coordinate_space"].strip() != "pixel_xyxy":
        raise ValueError(
            f"检测清单第 {line_number} 行 coordinate_space 必须为 pixel_xyxy"
        )
    if row["category"].strip().casefold() != "person":
        return None

    try:
        x1 = float(row["x1"])
        y1 = float(row["y1"])
        x2 = float(row["x2"])
        y2 = float(row["y2"])
        width = int(row["image_width"])
        height = int(row["image_height"])
        confidence = float(row["confidence"])
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"检测清单第 {line_number} 行数值格式错误") from exc
    numeric = (x1, y1, x2, y2, confidence, float(width), float(height))
    if not all(math.isfinite(value) for value in numeric):
        raise ValueError(f"检测清单第 {line_number} 行包含非有限数值")
    if width <= 0 or height <= 0:
        raise ValueError(f"检测清单第 {line_number} 行图像宽高必须大于 0")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(f"检测清单第 {line_number} 行置信度必须位于 [0, 1]")

    source_image_sha256 = row["source_image_sha256"].strip().casefold()
    if not SHA256_PATTERN.fullmatch(source_image_sha256):
        raise ValueError(
            f"检测清单第 {line_number} 行 source_image_sha256 格式错误"
        )
    source_path = data_root / "frames" / image
    if not source_path.is_file():
        raise FileNotFoundError(f"无法找到检测结果对应图像：{source_path}")
    actual_source_sha256 = sha256_file(source_path)
    if actual_source_sha256 != source_image_sha256:
        raise ValueError(
            f"检测清单第 {line_number} 行源图像 SHA-256 不一致：{image}"
        )
    frame = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
    if frame is None:
        raise FileNotFoundError(f"无法读取检测结果对应图像：{source_path}")
    actual_height, actual_width = frame.shape[:2]
    if (width, height) != (actual_width, actual_height):
        raise ValueError(
            f"检测清单第 {line_number} 行图像尺寸 {width}x{height} "
            f"与源图 {actual_width}x{actual_height} 不一致"
        )

    clipped_x1 = min(max(x1, 0.0), float(width))
    clipped_y1 = min(max(y1, 0.0), float(height))
    clipped_x2 = min(max(x2, 0.0), float(width))
    clipped_y2 = min(max(y2, 0.0), float(height))
    if clipped_x2 <= clipped_x1 or clipped_y2 <= clipped_y1:
        raise ValueError(f"检测清单第 {line_number} 行人体框裁剪后面积为 0")

    track_id = row["track_id"].strip()
    detector = row["detector"].strip()
    detector_version = row["detector_version"].strip()
    model_sha256 = row["model_sha256"].strip().casefold()
    if not track_id:
        raise ValueError(f"检测清单第 {line_number} 行 track_id 不能为空")
    if not detector or not detector_version:
        raise ValueError(f"检测清单第 {line_number} 行缺少检测器名称或版本")
    if not SHA256_PATTERN.fullmatch(model_sha256):
        raise ValueError(f"检测清单第 {line_number} 行 model_sha256 格式错误")

    return Detection(
        image=image,
        source_image_sha256=source_image_sha256,
        x=clipped_x1 / width,
        y=clipped_y1 / height,
        w=(clipped_x2 - clipped_x1) / width,
        h=(clipped_y2 - clipped_y1) / height,
        confidence=confidence,
        track_id=track_id,
        detector=detector,
        detector_version=detector_version,
        model_sha256=model_sha256,
        source_width=width,
        source_height=height,
    )


def _resolve_report_reference(raw_path: Any, report_path: Path, field: str) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError(f"detector report 的 {field} 必须是非空路径")
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = report_path.parent / candidate
    return candidate.resolve()


def _require_mapping(payload: dict[str, Any], field: str) -> dict[str, Any]:
    value = payload.get(field)
    if not isinstance(value, dict):
        raise ValueError(f"detector report 缺少 object 字段：{field}")
    return value


def _require_exact_integer(value: Any, expected: int, field: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value != expected:
        raise ValueError(
            f"detector report 的 {field} 与实际不一致："
            f"报告 {value!r}，实际 {expected}"
        )


def _load_formal_preparation(
    data_root: Path,
) -> tuple[Path, dict[str, Any]] | None:
    preparation_path = data_root / "preparation_report.json"
    if not preparation_path.is_file():
        return None
    preparation = _read_json_object(preparation_path, "preparation report")
    if preparation.get("schema_version") != PREPARATION_SCHEMA:
        return None
    dataset = preparation.get("dataset")
    if not isinstance(dataset, dict) or dataset.get("formal_eligible") is not True:
        return None
    return preparation_path.resolve(), preparation


def _verify_detector_report(
    *,
    detector_report: Path,
    detector_manifest: Path,
    detector_rows: Sequence[dict[str, str]],
    all_person_detections: Sequence[Detection],
    expected_images: set[str],
    manifests: dict[str, dict[str, Any]],
    preparation_path: Path,
    preparation: dict[str, Any],
    bbox_report_parent: Path,
) -> dict[str, Any]:
    """核验正式人体检测报告与模型、源数据及 CSV 的完整证据链。"""

    report_path = detector_report.resolve()
    report = _read_json_object(report_path, "detector report")
    if report.get("schema_version") != DETECTOR_REPORT_SCHEMA:
        raise ValueError(
            "detector report schema_version 必须为 "
            f"{DETECTOR_REPORT_SCHEMA}"
        )
    if report.get("formal_eligible") is not True:
        raise ValueError("detector report 必须明确 formal_eligible=true")
    if len(all_person_detections) != len(detector_rows):
        raise ValueError("正式检测 CSV 只能包含 category=person 的检测行")

    output_manifest = _require_mapping(report, "output_manifest")
    reported_manifest_path = _resolve_report_reference(
        output_manifest.get("path"),
        report_path,
        "output_manifest.path",
    )
    if reported_manifest_path != detector_manifest:
        raise ValueError("detector report 引用的输出 CSV 与 --detector-manifest 不一致")
    actual_csv_sha256 = sha256_file(detector_manifest)
    if output_manifest.get("sha256") != actual_csv_sha256:
        raise ValueError("detector report 记录的输出 CSV SHA-256 与实际不一致")
    _require_exact_integer(
        output_manifest.get("row_count"),
        len(detector_rows),
        "output_manifest.row_count",
    )
    raw_covered_images = {detection.image for detection in all_person_detections}
    _require_exact_integer(
        output_manifest.get("images_with_detections"),
        len(raw_covered_images),
        "output_manifest.images_with_detections",
    )

    provenance = {
        (
            detection.detector,
            detection.detector_version,
            detection.model_sha256,
        )
        for detection in all_person_detections
    }
    if len(provenance) != 1:
        raise ValueError("正式检测 CSV 必须且只能包含一组检测器与模型来源")
    detector_name, detector_version, model_sha256 = next(iter(provenance))

    model = _require_mapping(report, "model")
    if model.get("name") != detector_name or model.get("version") != detector_version:
        raise ValueError("detector report 的模型名称或版本与检测 CSV 不一致")
    reported_model_sha256 = str(model.get("sha256", "")).casefold()
    if reported_model_sha256 != model_sha256:
        raise ValueError("detector report 的模型 SHA-256 与检测 CSV 不一致")
    if not SHA256_PATTERN.fullmatch(reported_model_sha256):
        raise ValueError("detector report 的 model.sha256 格式错误")
    model_path = _resolve_report_reference(
        model.get("path"),
        report_path,
        "model.path",
    )
    if not model_path.is_file():
        raise FileNotFoundError(f"detector report 引用的模型文件不存在：{model_path}")
    if sha256_file(model_path) != reported_model_sha256:
        raise ValueError("detector report 引用的模型文件 SHA-256 不一致")
    _require_exact_integer(
        model.get("size_bytes"),
        model_path.stat().st_size,
        "model.size_bytes",
    )
    if not isinstance(model.get("license"), str) or not model["license"].strip():
        raise ValueError("detector report 的 model.license 不能为空")

    source_preparation = _require_mapping(report, "source_preparation_report")
    reported_preparation_path = _resolve_report_reference(
        source_preparation.get("path"),
        report_path,
        "source_preparation_report.path",
    )
    if reported_preparation_path != preparation_path:
        raise ValueError("detector report 引用的 preparation report 不一致")
    if source_preparation.get("schema_version") != PREPARATION_SCHEMA:
        raise ValueError("detector report 的 preparation report schema 不一致")
    preparation_sha256 = sha256_file(preparation_path)
    if source_preparation.get("sha256") != preparation_sha256:
        raise ValueError("detector report 的 preparation report SHA-256 不一致")

    preparation_splits = preparation.get("splits")
    if not isinstance(preparation_splits, dict):
        raise ValueError("preparation report 缺少 splits 证据")
    source_manifests = _require_mapping(report, "source_manifests")
    if set(source_manifests) != set(manifests):
        raise ValueError("detector report 的 source_manifests 划分集合不一致")
    detected_source_hashes: dict[str, str] = {}
    for detection in all_person_detections:
        previous_hash = detected_source_hashes.setdefault(
            detection.image,
            detection.source_image_sha256,
        )
        if previous_hash != detection.source_image_sha256:
            raise ValueError(f"同一源图像记录了不同 SHA-256：{detection.image}")
    for split, manifest in manifests.items():
        report_manifest = source_manifests.get(split)
        if not isinstance(report_manifest, dict):
            raise ValueError(
                f"detector report 缺少 source_manifests.{split}"
            )
        reported_path = _resolve_report_reference(
            report_manifest.get("path"),
            report_path,
            f"source_manifests.{split}.path",
        )
        if reported_path != manifest["path"]:
            raise ValueError(f"detector report 引用的 {split} manifest 路径不一致")
        if report_manifest.get("sha256") != manifest["sha256"]:
            raise ValueError(f"detector report 的 {split} manifest SHA-256 不一致")
        _require_exact_integer(
            report_manifest.get("samples"),
            manifest["samples"],
            f"source_manifests.{split}.samples",
        )
        _require_exact_integer(
            report_manifest.get("image_hashes_verified"),
            manifest["samples"],
            f"source_manifests.{split}.image_hashes_verified",
        )
        manifest_image_hashes = manifest["image_hashes"]
        if len(manifest_image_hashes) != manifest["samples"]:
            raise ValueError(f"正式 {split} manifest 缺少有效 image_sha256 字段")
        for image in manifest["images"]:
            manifest_image_sha256 = manifest_image_hashes.get(image, "")
            if not SHA256_PATTERN.fullmatch(manifest_image_sha256):
                raise ValueError(
                    f"正式 {split} manifest 的 image_sha256 格式错误：{image}"
                )
            if detected_source_hashes.get(image) != manifest_image_sha256:
                raise ValueError(
                    f"检测 CSV 的源图像 SHA-256 与 {split} manifest 不一致：{image}"
                )
        preparation_split = preparation_splits.get(split)
        if not isinstance(preparation_split, dict):
            raise ValueError(f"preparation report 缺少 {split} 划分证据")
        if preparation_split.get("manifest_sha256") != manifest["sha256"]:
            raise ValueError(f"preparation report 的 {split} manifest SHA-256 不一致")
        _require_exact_integer(
            preparation_split.get("written_samples"),
            manifest["samples"],
            f"preparation_report.splits.{split}.written_samples",
        )

    coverage = _require_mapping(report, "coverage")
    expected_count = len(expected_images)
    for field in ("expected_images", "attempted_images", "succeeded_images"):
        _require_exact_integer(coverage.get(field), expected_count, f"coverage.{field}")
    for field in ("failed_images", "zero_person_images"):
        _require_exact_integer(coverage.get(field), 0, f"coverage.{field}")
    _require_exact_integer(
        coverage.get("images_with_detections"),
        expected_count,
        "coverage.images_with_detections",
    )
    _require_exact_integer(
        coverage.get("rows"),
        len(detector_rows),
        "coverage.rows",
    )
    missing_rate = coverage.get("missing_rate")
    if (
        isinstance(missing_rate, bool)
        or not isinstance(missing_rate, (int, float))
        or not math.isfinite(float(missing_rate))
        or float(missing_rate) != 0.0
    ):
        raise ValueError("detector report 的 coverage.missing_rate 必须为 0")
    if raw_covered_images != expected_images:
        raise ValueError("正式检测 CSV 未覆盖全部源图像")

    # runtime 与 configuration 是复现实验所需的必备记录；具体键由生成器版本管理。
    if not isinstance(report.get("runtime"), dict) or not report["runtime"]:
        raise ValueError("detector report 的 runtime 必须是非空 object")
    if not isinstance(report.get("configuration"), dict) or not report["configuration"]:
        raise ValueError("detector report 的 configuration 必须是非空 object")
    return {
        "path": _reference_path(report_path, bbox_report_parent),
        "sha256": sha256_file(report_path),
        "schema_version": DETECTOR_REPORT_SCHEMA,
        "source_preparation_report_sha256": preparation_sha256,
    }


def _reference_path(path: Path, reference_parent: Path) -> str:
    try:
        relative = Path(os.path.relpath(path.resolve(), reference_parent.resolve()))
    except ValueError:
        return str(path.resolve())
    return relative.as_posix()


def _format_float(value: float) -> str:
    return f"{value:.8f}".rstrip("0").rstrip(".")


def convert_detector_manifest(
    data_root: Path,
    detector_manifest: Path,
    output_path: Path,
    detector_report: Path | None = None,
    splits: Sequence[str] = ("train", "val", "test"),
    min_confidence: float = 0.25,
    max_missing_rate: float = 0.0,
    analysis_only: bool = False,
) -> dict[str, Any]:
    """把像素级人体检测结果转换为统一归一化 bbox 清单。

    若 ``data_root`` 含正式且可验收的 ``preparation_report.json``，调用方必须
    显式提供 ``detector_report``。这样可避免把临时、限量或已被篡改的检测 CSV
    误标为正式 ROI 数据来源。没有正式 preparation report 的小样本仍可兼容转换，
    但输出会明确标记 ``formal_eligible=false``。
    """

    if not 0.0 <= min_confidence <= 1.0:
        raise ValueError("min_confidence 必须位于 [0, 1]")
    if not 0.0 <= max_missing_rate <= 1.0:
        raise ValueError("max_missing_rate 必须位于 [0, 1]")
    if analysis_only and detector_report is not None:
        raise ValueError(
            "analysis_only conversion must not provide detector_report"
        )

    data_root = data_root.resolve()
    detector_manifest = detector_manifest.resolve()
    output_path = output_path.resolve()
    expected_images, manifests = _load_expected_images(data_root, splits)
    fields, rows = _read_csv(detector_manifest)
    _required_detection_fields(fields)

    all_person_detections: list[Detection] = []
    seen_tracks: set[tuple[str, str]] = set()
    for line_number, row in enumerate(rows, start=2):
        detection = _parse_detection(
            row,
            line_number,
            expected_images,
            data_root,
        )
        if detection is None:
            continue
        track_key = (detection.image, detection.track_id)
        if track_key in seen_tracks:
            raise ValueError(
                f"检测清单同一图像内 track_id 重复："
                f"{detection.image} / {detection.track_id}"
            )
        seen_tracks.add(track_key)
        all_person_detections.append(detection)

    provenance = {
        (
            detection.detector,
            detection.detector_version,
            detection.model_sha256,
        )
        for detection in all_person_detections
    }
    if len(provenance) > 1:
        raise ValueError("一个输入清单只能对应一组检测器版本与模型 SHA-256")

    formal_preparation = _load_formal_preparation(data_root)
    formal_verification = None if analysis_only else formal_preparation
    detector_report_evidence: dict[str, Any] | None = None
    if formal_verification is not None:
        if detector_report is None:
            raise ValueError(
                "正式 OmniFall 数据转换必须显式提供 --detector-report"
            )
        preparation_path, preparation = formal_verification
        detector_report_evidence = _verify_detector_report(
            detector_report=detector_report,
            detector_manifest=detector_manifest,
            detector_rows=rows,
            all_person_detections=all_person_detections,
            expected_images=expected_images,
            manifests=manifests,
            preparation_path=preparation_path,
            preparation=preparation,
            bbox_report_parent=output_path.parent,
        )
    elif detector_report is not None:
        raise ValueError(
            "提供 --detector-report 时，data_root 必须含正式 preparation_report.json"
        )

    detections = [
        detection
        for detection in all_person_detections
        if detection.confidence >= min_confidence
    ]
    covered_images = {detection.image for detection in detections}
    missing_images = sorted(expected_images - covered_images)
    missing_rate = len(missing_images) / len(expected_images)
    if formal_verification is not None and missing_images:
        raise RuntimeError(
            "正式人体检测框不允许缺失；"
            f"共 {len(missing_images)} 张，示例：{missing_images[:5]}"
        )
    if missing_rate > max_missing_rate:
        raise RuntimeError(
            f"人体检测框缺失率 {missing_rate:.2%} 超过允许值 "
            f"{max_missing_rate:.2%}；示例：{missing_images[:5]}"
        )

    detections.sort(
        key=lambda detection: (
            detection.image,
            -detection.area,
            -detection.confidence,
            detection.track_id,
        )
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        for detection in detections:
            writer.writerow(
                {
                    "image": detection.image,
                    "x": _format_float(detection.x),
                    "y": _format_float(detection.y),
                    "w": _format_float(detection.w),
                    "h": _format_float(detection.h),
                    "confidence": _format_float(detection.confidence),
                    "track_id": detection.track_id,
                    "bbox_source": detection.detector,
                    "bbox_source_version": detection.detector_version,
                    "bbox_model_sha256": detection.model_sha256,
                    "source_width": detection.source_width,
                    "source_height": detection.source_height,
                }
            )

    detector, detector_version, model_sha256 = (
        next(iter(provenance)) if provenance else ("", "", "")
    )
    coverage = {
        "expected_images": len(expected_images),
        "covered_images": len(covered_images),
        "missing_images": len(missing_images),
        "missing_rate": round(missing_rate, 8),
    }
    report = {
        "schema_version": BBOX_REPORT_SCHEMA,
        "formal_eligible": detector_report_evidence is not None,
        "analysis_only": analysis_only,
        "boundary": "detector_derived_not_ground_truth",
        "source_manifest": detector_manifest.name,
        "source_manifest_sha256": sha256_file(detector_manifest),
        "detector_report": detector_report_evidence,
        "detector": detector,
        "detector_version": detector_version,
        "model_sha256": model_sha256,
        "coordinate_space_input": "pixel_xyxy",
        "coordinate_space_output": "normalized_xywh",
        "min_confidence": min_confidence,
        "expected_image_count": len(expected_images),
        "covered_image_count": len(covered_images),
        "missing_image_count": len(missing_images),
        "missing_rate": round(missing_rate, 8),
        "coverage": coverage,
        "box_count": len(detections),
        "output_manifest": output_path.name,
        "output_manifest_sha256": sha256_file(output_path),
    }
    report_path = output_path.with_suffix(".report.json")
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="审计 OmniFall 空间标注，并转换可追溯的人体检测框"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit_parser = subparsers.add_parser("audit", help="审计官方本地元数据")
    audit_parser.add_argument("--root", type=Path, default=Path("data/omnifall"))
    audit_parser.add_argument("--output", type=Path)

    convert_parser = subparsers.add_parser("convert", help="转换人体检测清单")
    convert_parser.add_argument("--data-root", type=Path, default=Path("data/omnifall"))
    convert_parser.add_argument("--detector-manifest", type=Path, required=True)
    convert_parser.add_argument(
        "--detector-report",
        type=Path,
        help="正式数据必填：人体检测生成器输出的可审计 JSON 报告",
    )
    convert_parser.add_argument("--output", type=Path, required=True)
    convert_parser.add_argument(
        "--splits",
        nargs="+",
        default=("train", "val", "test"),
    )
    convert_parser.add_argument("--min-confidence", type=float, default=0.25)
    convert_parser.add_argument("--max-missing-rate", type=float, default=0.0)
    convert_parser.add_argument(
        "--analysis-only",
        action="store_true",
        help=(
            "Allow an explicitly non-formal train/validation conversion on a "
            "formal source root; detector-report remains forbidden"
        ),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "audit":
        report = audit_official_metadata(args.root)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
    else:
        report = convert_detector_manifest(
            data_root=args.data_root,
            detector_manifest=args.detector_manifest,
            output_path=args.output,
            detector_report=args.detector_report,
            splits=args.splits,
            min_confidence=args.min_confidence,
            max_missing_rate=args.max_missing_rate,
            analysis_only=args.analysis_only,
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
