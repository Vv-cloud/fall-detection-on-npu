from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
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


@dataclass(frozen=True)
class Detection:
    image: str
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
) -> set[str]:
    expected: set[str] = set()
    for split in splits:
        manifest_path = data_root / f"{split}_manifest.csv"
        fields, rows = _read_csv(manifest_path)
        if "image" not in fields:
            raise ValueError(f"{manifest_path} 缺少 image 字段")
        for row in rows:
            image = _normalize_relative_path(row["image"], "image")
            if image in expected:
                raise ValueError(f"多个数据划分重复引用图像：{image}")
            expected.add(image)
    if not expected:
        raise ValueError("输入数据清单没有图像")
    return expected


def _required_detection_fields(fields: Sequence[str]) -> None:
    missing = [field for field in DETECTION_FIELDS if field not in fields]
    if missing:
        raise ValueError(f"检测清单缺少字段：{missing}")


def _parse_detection(
    row: dict[str, str],
    line_number: int,
    expected_images: set[str],
    data_root: Path,
    min_confidence: float,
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
    except (TypeError, ValueError) as exc:
        raise ValueError(f"检测清单第 {line_number} 行数值格式错误") from exc
    numeric = (x1, y1, x2, y2, confidence)
    if not all(math.isfinite(value) for value in numeric):
        raise ValueError(f"检测清单第 {line_number} 行包含非有限数值")
    if width <= 0 or height <= 0:
        raise ValueError(f"检测清单第 {line_number} 行图像宽高必须大于 0")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(f"检测清单第 {line_number} 行置信度必须位于 [0, 1]")
    if confidence < min_confidence:
        return None

    source_path = data_root / "frames" / image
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

    detector = row["detector"].strip()
    detector_version = row["detector_version"].strip()
    model_sha256 = row["model_sha256"].strip().lower()
    if not detector or not detector_version:
        raise ValueError(f"检测清单第 {line_number} 行缺少检测器名称或版本")
    if not SHA256_PATTERN.fullmatch(model_sha256):
        raise ValueError(f"检测清单第 {line_number} 行 model_sha256 格式错误")

    return Detection(
        image=image,
        x=clipped_x1 / width,
        y=clipped_y1 / height,
        w=(clipped_x2 - clipped_x1) / width,
        h=(clipped_y2 - clipped_y1) / height,
        confidence=confidence,
        track_id=row["track_id"].strip(),
        detector=detector,
        detector_version=detector_version,
        model_sha256=model_sha256,
        source_width=width,
        source_height=height,
    )


def _format_float(value: float) -> str:
    return f"{value:.8f}".rstrip("0").rstrip(".")


def convert_detector_manifest(
    data_root: Path,
    detector_manifest: Path,
    output_path: Path,
    splits: Sequence[str] = ("train", "val", "test"),
    min_confidence: float = 0.25,
    max_missing_rate: float = 0.0,
) -> dict[str, Any]:
    """把可追溯的像素级人体检测结果转换为统一归一化 bbox 清单。"""

    if not 0.0 <= min_confidence <= 1.0:
        raise ValueError("min_confidence 必须位于 [0, 1]")
    if not 0.0 <= max_missing_rate <= 1.0:
        raise ValueError("max_missing_rate 必须位于 [0, 1]")

    data_root = data_root.resolve()
    detector_manifest = detector_manifest.resolve()
    output_path = output_path.resolve()
    expected_images = _load_expected_images(data_root, splits)
    fields, rows = _read_csv(detector_manifest)
    _required_detection_fields(fields)

    detections: list[Detection] = []
    for line_number, row in enumerate(rows, start=2):
        detection = _parse_detection(
            row,
            line_number,
            expected_images,
            data_root,
            min_confidence,
        )
        if detection is not None:
            detections.append(detection)

    covered_images = {detection.image for detection in detections}
    missing_images = sorted(expected_images - covered_images)
    missing_rate = len(missing_images) / len(expected_images)
    if missing_rate > max_missing_rate:
        raise RuntimeError(
            f"人体检测框缺失率 {missing_rate:.2%} 超过允许值 "
            f"{max_missing_rate:.2%}；示例：{missing_images[:5]}"
        )

    provenance = {
        (
            detection.detector,
            detection.detector_version,
            detection.model_sha256,
        )
        for detection in detections
    }
    if len(provenance) > 1:
        raise ValueError("一个输出清单只能对应一个检测器版本与模型 SHA256")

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
    report = {
        "schema_version": "omnifall-detector-bbox-v1",
        "boundary": "detector_derived_not_ground_truth",
        "source_manifest": detector_manifest.name,
        "source_manifest_sha256": sha256_file(detector_manifest),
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
    convert_parser.add_argument("--output", type=Path, required=True)
    convert_parser.add_argument(
        "--splits",
        nargs="+",
        default=("train", "val", "test"),
    )
    convert_parser.add_argument("--min-confidence", type=float, default=0.25)
    convert_parser.add_argument("--max-missing-rate", type=float, default=0.0)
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
            splits=args.splits,
            min_confidence=args.min_confidence,
            max_missing_rate=args.max_missing_rate,
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
