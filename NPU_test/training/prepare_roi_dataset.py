from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2

from fallguard.roi import (
    BBox,
    DEFAULT_ROI_MARGIN,
    ROI_POLICY_VERSION,
    crop_person_roi,
)


REQUIRED_BOX_FIELDS = ("image", "x", "y", "w", "h")
ROI_MANIFEST_FIELDS = (
    "roi_bbox_x",
    "roi_bbox_y",
    "roi_bbox_w",
    "roi_bbox_h",
    "roi_bbox_confidence",
    "roi_track_id",
    "roi_margin",
    "roi_size",
    "roi_policy",
)


@dataclass(frozen=True)
class BoxRecord:
    image: str
    bbox: BBox
    confidence: float
    track_id: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalized_image_path(value: str) -> str:
    normalized = value.strip().replace("\\", "/").lstrip("/")
    if not normalized or ".." in Path(normalized).parts:
        raise ValueError(f"图片相对路径无效：{value!r}")
    return normalized


def load_bbox_manifest(path: Path) -> dict[str, list[BoxRecord]]:
    if not path.is_file():
        raise FileNotFoundError(f"找不到 bbox 清单：{path}")

    records: dict[str, list[BoxRecord]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing_fields = [
            field for field in REQUIRED_BOX_FIELDS if field not in (reader.fieldnames or [])
        ]
        if missing_fields:
            raise ValueError(f"bbox 清单缺少字段：{missing_fields}")

        for line_number, row in enumerate(reader, start=2):
            try:
                image = _normalized_image_path(row["image"])
                bbox = BBox(
                    float(row["x"]),
                    float(row["y"]),
                    float(row["w"]),
                    float(row["h"]),
                )
                confidence = float(row.get("confidence") or 0.0)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"bbox 清单第 {line_number} 行格式错误") from exc
            if bbox.w <= 0 or bbox.h <= 0:
                raise ValueError(f"bbox 清单第 {line_number} 行宽高必须大于 0")
            if (
                bbox.x >= 1.0
                or bbox.y >= 1.0
                or bbox.x + bbox.w <= 0.0
                or bbox.y + bbox.h <= 0.0
            ):
                raise ValueError(f"bbox 清单第 {line_number} 行未与图片范围相交")
            records.setdefault(image, []).append(
                BoxRecord(
                    image=image,
                    bbox=bbox.clipped(),
                    confidence=confidence,
                    track_id=str(row.get("track_id") or ""),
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


def _format_float(value: float) -> str:
    return f"{value:.8f}".rstrip("0").rstrip(".")


def convert_dataset(
    data_root: Path,
    bbox_manifest: Path,
    output_root: Path,
    splits: Sequence[str] = ("train", "val", "test"),
    roi_size: int = 256,
    roi_margin: float = DEFAULT_ROI_MARGIN,
    jpeg_quality: int = 90,
    max_missing_rate: float = 0.0,
) -> dict[str, Any]:
    if roi_size <= 0:
        raise ValueError("ROI 输出尺寸必须大于 0")
    if roi_margin < 0:
        raise ValueError("ROI 扩边比例不能小于 0")
    if not 0.0 <= max_missing_rate <= 1.0:
        raise ValueError("允许缺失率必须位于 0 到 1 之间")

    data_root = data_root.resolve()
    bbox_manifest = bbox_manifest.resolve()
    output_root = output_root.resolve()
    boxes_by_image = load_bbox_manifest(bbox_manifest)

    manifests: dict[str, tuple[list[str], list[dict[str, str]]]] = {}
    missing_boxes: list[str] = []
    missing_images: list[str] = []
    total_rows = 0
    for split in splits:
        manifest_path = data_root / f"{split}_manifest.csv"
        fieldnames, rows = load_split_manifest(manifest_path)
        manifests[split] = (fieldnames, rows)
        total_rows += len(rows)
        for row in rows:
            image = _normalized_image_path(row["image"])
            if image not in boxes_by_image:
                missing_boxes.append(image)
            if not (data_root / "frames" / image).is_file():
                missing_images.append(image)

    if total_rows == 0:
        raise ValueError("输入数据清单没有样本")
    if missing_images:
        preview = sorted(set(missing_images))[:5]
        raise FileNotFoundError(f"存在缺失源图片，共 {len(missing_images)} 个：{preview}")
    missing_rate = len(missing_boxes) / total_rows
    if missing_rate > max_missing_rate:
        preview = sorted(set(missing_boxes))[:5]
        raise RuntimeError(
            f"人体框缺失率 {missing_rate:.2%} 超过允许值 {max_missing_rate:.2%}：{preview}"
        )

    output_frames = output_root / "frames"
    split_reports: dict[str, dict[str, int]] = {}
    for split, (fieldnames, rows) in manifests.items():
        output_rows: list[dict[str, str]] = []
        skipped = 0
        for row in rows:
            image = _normalized_image_path(row["image"])
            candidates = boxes_by_image.get(image, [])
            if not candidates:
                skipped += 1
                continue
            selected = select_person_box(candidates)
            source_path = data_root / "frames" / image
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
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(
                str(destination),
                roi,
                [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
            ):
                raise RuntimeError(f"无法写入 ROI 图片：{destination}")

            output_row = dict(row)
            output_row.update(
                {
                    "image": image,
                    "roi_bbox_x": _format_float(selected.bbox.x),
                    "roi_bbox_y": _format_float(selected.bbox.y),
                    "roi_bbox_w": _format_float(selected.bbox.w),
                    "roi_bbox_h": _format_float(selected.bbox.h),
                    "roi_bbox_confidence": _format_float(selected.confidence),
                    "roi_track_id": selected.track_id,
                    "roi_margin": _format_float(roi_margin),
                    "roi_size": str(roi_size),
                    "roi_policy": ROI_POLICY_VERSION,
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
        }

    report = {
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
        splits=args.splits,
        roi_size=args.roi_size,
        roi_margin=args.roi_margin,
        jpeg_quality=args.jpeg_quality,
        max_missing_rate=args.max_missing_rate,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
