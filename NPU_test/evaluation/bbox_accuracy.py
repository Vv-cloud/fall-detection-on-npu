"""复算人工人体框 GT 与固定检测结果之间的准确率证据。

没有人工 GT 时，本工具只核对待标注包与检测结果的证据绑定，并明确返回
``metrics=None``；只有 GT 覆盖 review manifest 全部图片且标记为 complete
时，才计算全部人体框的 Recall/Precision/F1、非法框，以及下游唯一选框对
target_person 的 Recall、错选率和置信区间。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence


REPORT_SCHEMA = "phasefall-bbox-accuracy-v1"
REVIEW_SCHEMA = "phasefall-bbox-review-set-v1"
PREPARATION_SCHEMA = "phasefall-omnifall-preparation-v1"
DETECTOR_SCHEMA = "phasefall-person-detection-v1"
SHA256_CHARS = frozenset("0123456789abcdef")
FORMAL_SAMPLING_MODE = "formal_uniform_test"
FORMAL_SAMPLING_ALGORITHM = (
    "stable-uniform-source-sha256-without-replacement-v1"
)
FORMAL_SEED = 20260729
FORMAL_SAMPLE_SIZE = 240
REVIEW_FIELDS = (
    "review_id",
    "image",
    "source_image_sha256",
    "split",
    "class_index",
    "class_name",
    "video_path",
    "sampling_mode",
    "difficulty_type",
    "image_width",
    "image_height",
    "source_manifest_sha256",
    "preparation_report_sha256",
    "detector_csv_sha256",
    "detector_report_sha256",
    "detector",
    "detector_version",
    "model_sha256",
)
BLINDED_REVIEW_FIELDS = (
    "review_id",
    "image",
    "package_image",
    "source_image_sha256",
    "image_width",
    "image_height",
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
GT_FIELDS = (
    "review_id",
    "image",
    "source_image_sha256",
    "review_manifest_sha256",
    "blinded_annotation_manifest_sha256",
    "annotation_state",
    "category",
    "x1",
    "y1",
    "x2",
    "y2",
    "image_width",
    "image_height",
    "coordinate_space",
    "annotator",
)


@dataclass(frozen=True)
class ReviewItem:
    review_id: str
    image: str
    source_image_sha256: str
    split: str
    class_index: int
    class_name: str
    video_path: str
    sampling_mode: str
    difficulty_type: str
    image_width: int
    image_height: int
    source_manifest_sha256: str
    preparation_report_sha256: str
    detector_csv_sha256: str
    detector_report_sha256: str
    detector: str
    detector_version: str
    model_sha256: str


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


@dataclass(frozen=True)
class ParsedDetection:
    box: Box | None
    confidence: float | None
    invalid_reason: str | None

    @property
    def valid(self) -> bool:
        return self.box is not None and self.invalid_reason is None


@dataclass(frozen=True)
class ImageResult:
    review: ReviewItem
    gt_boxes: tuple[Box, ...]
    target_box: Box | None
    valid_detections: tuple[ParsedDetection, ...]
    illegal_reasons: tuple[str, ...]
    matched: int
    missed: int
    unmatched_detections: int
    selected_target_success: int
    wrong_selection: int
    no_selection: int
    avoidable_wrong_selection: int
    selected_target_iou: float | None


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


def _safe_relative(value: object, field: str) -> str:
    raw = str(value or "").strip().replace("\\", "/")
    path = Path(raw)
    if (
        not raw
        or raw.startswith("/")
        or path.is_absolute()
        or bool(path.drive)
        or ".." in path.parts
    ):
        raise ValueError(f"{field} 必须是安全的相对路径：{value!r}")
    return path.as_posix()


def _read_csv(path: Path, required: Iterable[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"找不到 CSV：{path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or ())
        missing = set(required) - fields
        if missing:
            raise ValueError(f"{path} 缺少字段：{sorted(missing)}")
        return [dict(row) for row in reader]


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"找不到{label}：{path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label}不是有效的 UTF-8 JSON：{path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label}根节点必须是 JSON object")
    return payload


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _report_reference(path: Path, report_parent: Path) -> str:
    """优先记录相对准确率报告的路径，便于整体搬运证据目录。"""

    try:
        return Path(
            os.path.relpath(path.resolve(), report_parent.resolve())
        ).as_posix()
    except ValueError:
        return str(path.resolve())


def _parse_positive_int(value: object, field: str) -> int:
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} 必须是正整数") from exc
    if parsed <= 0:
        raise ValueError(f"{field} 必须是正整数")
    return parsed


def _parse_finite(value: object) -> float | None:
    try:
        parsed = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def load_review_manifest(path: Path) -> list[ReviewItem]:
    rows = _read_csv(path, REVIEW_FIELDS)
    if not rows:
        raise ValueError("review manifest 不能为空")
    items: list[ReviewItem] = []
    seen_ids: set[str] = set()
    seen_images: set[str] = set()
    global_bindings: dict[str, str] = {}
    global_text_bindings: dict[str, str] = {}
    for line_number, row in enumerate(rows, start=2):
        review_id = str(row.get("review_id", "")).strip()
        image = _safe_relative(row.get("image"), "review.image")
        image_hash = str(row.get("source_image_sha256", "")).strip().casefold()
        if not review_id or review_id in seen_ids:
            raise ValueError(f"review manifest 第 {line_number} 行 review_id 重复或为空")
        if image.casefold() in seen_images:
            raise ValueError(f"review manifest 出现重复 image：{image}")
        if not _is_sha256(image_hash):
            raise ValueError(f"review manifest 第 {line_number} 行源图片 SHA-256 无效")
        seen_ids.add(review_id)
        seen_images.add(image.casefold())
        try:
            class_index = int(str(row.get("class_index", "")).strip())
        except ValueError as exc:
            raise ValueError(
                f"review manifest 第 {line_number} 行 class_index 无效"
            ) from exc
        bindings: dict[str, str] = {}
        for field in (
            "preparation_report_sha256",
            "detector_csv_sha256",
            "detector_report_sha256",
            "model_sha256",
        ):
            value = str(row.get(field, "")).strip().casefold()
            if not _is_sha256(value):
                raise ValueError(
                    f"review manifest 第 {line_number} 行 {field} 无效"
                )
            bindings[field] = value
            previous = global_bindings.setdefault(field, value)
            if previous != value:
                raise ValueError(f"review manifest 的 {field} 不唯一")
        source_manifest_hash = str(
            row.get("source_manifest_sha256", "")
        ).strip().casefold()
        if not _is_sha256(source_manifest_hash):
            raise ValueError("review manifest 的 source_manifest_sha256 无效")
        detector = str(row.get("detector", "")).strip()
        detector_version = str(row.get("detector_version", "")).strip()
        if not detector or not detector_version:
            raise ValueError("review manifest 的 detector provenance 不完整")
        sampling_mode = str(row.get("sampling_mode", "")).strip()
        for field, value in (
            ("detector", detector),
            ("detector_version", detector_version),
            ("sampling_mode", sampling_mode),
        ):
            previous = global_text_bindings.setdefault(field, value)
            if not value or previous != value:
                raise ValueError(f"review manifest 的 {field} 不唯一或为空")
        items.append(
            ReviewItem(
                review_id=review_id,
                image=image,
                source_image_sha256=image_hash,
                split=str(row.get("split", "")).strip(),
                class_index=class_index,
                class_name=str(row.get("class_name", "")).strip(),
                video_path=_safe_relative(
                    row.get("video_path"),
                    "review.video_path",
                ),
                sampling_mode=sampling_mode,
                difficulty_type=str(row.get("difficulty_type", "")).strip(),
                image_width=_parse_positive_int(
                    row.get("image_width"),
                    f"第 {line_number} 行 image_width",
                ),
                image_height=_parse_positive_int(
                    row.get("image_height"),
                    f"第 {line_number} 行 image_height",
                ),
                source_manifest_sha256=source_manifest_hash,
                detector=str(row.get("detector", "")).strip(),
                detector_version=str(row.get("detector_version", "")).strip(),
                **bindings,
            )
        )
    return items


def _resolve_report_reference(
    report_path: Path,
    value: object,
    label: str,
) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"review report 缺少 {label} 路径")
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = report_path.parent / candidate
    candidate = candidate.resolve()
    if not candidate.is_file():
        raise FileNotFoundError(f"review report 引用的 {label} 不存在：{candidate}")
    return candidate


def _formal_uniform_rank(image: str, image_sha256: str) -> str:
    key = (
        f"phasefall-formal-uniform-test-v1\0{FORMAL_SEED}\0{image}"
        f"\0{image_sha256}"
    )
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _expected_review_id(image: str, image_sha256: str) -> str:
    key = (
        f"phasefall-bbox-review-v1\0{FORMAL_SEED}\0{image}"
        f"\0{image_sha256}"
    )
    return f"bbox-{hashlib.sha256(key.encode('utf-8')).hexdigest()[:20]}"


def _validate_review_report(
    review_report: Path | None,
    review_manifest: Path,
    detector_csv: Path,
    review_items: Sequence[ReviewItem],
) -> dict[str, Any] | None:
    """独立重放正式抽样和 detector 证据链，不信任自报 gate 布尔值。"""

    if review_report is None:
        return None
    payload = _read_json_object(review_report, "review report")
    if payload.get("schema_version") != REVIEW_SCHEMA:
        raise ValueError("review report schema_version 不受支持")
    outputs = payload.get("outputs")
    output = outputs.get("review_manifest") if isinstance(outputs, dict) else None
    if not isinstance(output, dict):
        raise ValueError("review report 缺少 review_manifest 证据")
    if (
        output.get("sha256") != sha256_file(review_manifest)
        or output.get("rows") != len(review_items)
    ):
        raise ValueError("review report 与 review manifest 不一致")

    blinded = (
        outputs.get("blinded_annotation_manifest")
        if isinstance(outputs, dict)
        else None
    )
    if not isinstance(blinded, dict):
        raise ValueError("review report 缺少 blinded annotation manifest")
    blinded_path = _resolve_report_reference(
        review_report,
        blinded.get("path"),
        "blinded annotation manifest",
    )
    if (
        blinded.get("sha256") != sha256_file(blinded_path)
        or blinded.get("rows") != len(review_items)
    ):
        raise ValueError("blinded annotation manifest 证据不一致")
    with blinded_path.open("r", encoding="utf-8-sig", newline="") as handle:
        blinded_reader = csv.DictReader(handle)
        if tuple(blinded_reader.fieldnames or ()) != BLINDED_REVIEW_FIELDS:
            raise ValueError(
                "blinded annotation manifest 暴露了非必要分析字段"
            )
        blinded_rows = [dict(row) for row in blinded_reader]
    blinded_by_id = {
        str(row.get("review_id", "")).strip(): row for row in blinded_rows
    }
    if len(blinded_by_id) != len(blinded_rows):
        raise ValueError("blinded annotation manifest review_id 重复")
    for item in review_items:
        row = blinded_by_id.get(item.review_id)
        if (
            row is None
            or _safe_relative(row.get("image"), "blinded.image") != item.image
            or str(row.get("source_image_sha256", "")).strip().casefold()
            != item.source_image_sha256
            or _parse_positive_int(
                row.get("image_width"),
                "blinded.image_width",
            )
            != item.image_width
            or _parse_positive_int(
                row.get("image_height"),
                "blinded.image_height",
            )
            != item.image_height
        ):
            raise ValueError(
                f"blinded annotation row 与 review 不一致：{item.review_id}"
            )

    first = review_items[0]
    source = payload.get("source")
    preparation = (
        source.get("preparation_report") if isinstance(source, dict) else None
    )
    if not isinstance(preparation, dict):
        raise ValueError("review report 缺少 preparation report 证据")
    preparation_path = _resolve_report_reference(
        review_report,
        preparation.get("path"),
        "preparation report",
    )
    if (
        sha256_file(preparation_path) != first.preparation_report_sha256
        or preparation.get("sha256") != first.preparation_report_sha256
    ):
        raise ValueError("review report 绑定的数据准备报告 SHA-256 不一致")
    preparation_payload = _read_json_object(
        preparation_path,
        "正式数据准备报告",
    )
    dataset = preparation_payload.get("dataset")
    source_formal = (
        preparation_payload.get("schema_version") == PREPARATION_SCHEMA
        and isinstance(dataset, dict)
        and dataset.get("formal_eligible") is True
    )
    if not source_formal:
        raise ValueError("review report 未绑定正式官方 source")
    split_summaries = preparation_payload.get("splits")
    if not isinstance(split_summaries, dict):
        raise ValueError("正式数据准备报告缺少 splits")

    all_source_rows: dict[str, dict[str, str]] = {}
    split_manifest_hashes: dict[str, str] = {}
    report_manifests = source.get("manifests") if isinstance(source, dict) else None
    detector_descriptor = payload.get("detector")
    if not isinstance(detector_descriptor, dict):
        raise ValueError("review report 缺少 detector 证据")
    for field, expected in (
        ("detector", first.detector),
        ("detector_version", first.detector_version),
        ("model_sha256", first.model_sha256),
        ("detector_csv_sha256", first.detector_csv_sha256),
        ("detector_report_sha256", first.detector_report_sha256),
    ):
        if detector_descriptor.get(field) != expected:
            raise ValueError(f"review report 的 detector.{field} 绑定不一致")
    detector_report_path = _resolve_report_reference(
        review_report,
        detector_descriptor.get("report_path"),
        "detector report",
    )
    if (
        sha256_file(detector_report_path) != first.detector_report_sha256
        or detector_descriptor.get("detector_report_sha256")
        != first.detector_report_sha256
    ):
        raise ValueError("review report 绑定的 detector report SHA-256 不一致")
    detector_payload = _read_json_object(detector_report_path, "detector report")
    if detector_payload.get("schema_version") != DETECTOR_SCHEMA:
        raise ValueError("detector report schema_version 不受支持")
    detector_source_manifests = detector_payload.get("source_manifests")
    if not isinstance(detector_source_manifests, dict):
        raise ValueError("detector report 缺少 source_manifests")
    for split in ("train", "val", "test"):
        summary = split_summaries.get(split)
        if not isinstance(summary, dict):
            raise ValueError(f"正式数据准备报告缺少 {split} 摘要")
        manifest_name = _safe_relative(
            summary.get("manifest", f"{split}_manifest.csv"),
            f"{split}.manifest",
        )
        manifest_path = (preparation_path.parent / manifest_name).resolve()
        manifest_hash = sha256_file(manifest_path)
        if summary.get("manifest_sha256") != manifest_hash:
            raise ValueError(f"{split} manifest 与正式 preparation 不一致")
        detector_manifest = detector_source_manifests.get(split)
        if (
            not isinstance(detector_manifest, dict)
            or detector_manifest.get("sha256") != manifest_hash
        ):
            raise ValueError(f"detector report 未绑定正式 {split} manifest")
        if (
            split == "test"
            and isinstance(report_manifests, dict)
            and (
                not isinstance(report_manifests.get(split), dict)
                or report_manifests[split].get("sha256") != manifest_hash
            )
        ):
            raise ValueError("review report 的 test manifest 绑定不一致")
        if split == "test" and isinstance(report_manifests, dict):
            report_manifest_path = _resolve_report_reference(
                review_report,
                report_manifests[split].get("path"),
                "review test manifest",
            )
            if sha256_file(report_manifest_path) != manifest_hash:
                raise ValueError("review report 的 test manifest 路径绑定不一致")
        manifest_rows = _read_csv(
            manifest_path,
            (
                "image",
                "image_sha256",
                "class_index",
                "class_name",
                "video_path",
            ),
        )
        if summary.get("written_samples") != len(manifest_rows):
            raise ValueError(f"{split} manifest 样本数与 preparation 不一致")
        split_manifest_hashes[split] = manifest_hash
        for row in manifest_rows:
            image = _safe_relative(row.get("image"), "source.image")
            key = image.casefold()
            if key in all_source_rows:
                raise ValueError(f"正式 manifests 出现重复 image：{image}")
            all_source_rows[key] = {
                **row,
                "image": image,
                "_split": split,
                "_manifest_sha256": manifest_hash,
            }

    detector = detector_payload.get("model")
    if not isinstance(detector, dict):
        raise ValueError("detector report 缺少 model")
    expected_detector = {
        "name": first.detector,
        "version": first.detector_version,
        "sha256": first.model_sha256,
    }
    if any(detector.get(key) != value for key, value in expected_detector.items()):
        raise ValueError("detector report 的 model provenance 与 review 不一致")
    model_path = _resolve_report_reference(
        detector_report_path,
        detector.get("path"),
        "detector model",
    )
    if sha256_file(model_path) != first.model_sha256:
        raise ValueError("detector model 实际 SHA-256 与报告不一致")
    detector_preparation = detector_payload.get("source_preparation_report")
    if (
        not isinstance(detector_preparation, dict)
        or detector_preparation.get("sha256")
        != first.preparation_report_sha256
    ):
        raise ValueError("detector report 未绑定同一 preparation report")
    detector_preparation_path = _resolve_report_reference(
        detector_report_path,
        detector_preparation.get("path"),
        "detector source preparation report",
    )
    if (
        sha256_file(detector_preparation_path)
        != first.preparation_report_sha256
    ):
        raise ValueError("detector report 的 preparation report 路径绑定不一致")

    detector_csv_hash = sha256_file(detector_csv)
    if detector_csv_hash != first.detector_csv_sha256:
        raise ValueError("显式 detector CSV 与 review manifest SHA-256 不一致")
    report_csv_path = _resolve_report_reference(
        review_report,
        detector_descriptor.get("csv_path"),
        "detector CSV",
    )
    if sha256_file(report_csv_path) != detector_csv_hash:
        raise ValueError("review report 引用的 detector CSV 不一致")
    detector_output = detector_payload.get("output_manifest")
    detector_rows = _read_csv(detector_csv, DETECTION_FIELDS)
    if (
        not isinstance(detector_output, dict)
        or detector_output.get("sha256") != detector_csv_hash
        or detector_output.get("row_count") != len(detector_rows)
    ):
        raise ValueError("detector report 的 output_manifest 无法复算")
    detector_output_path = _resolve_report_reference(
        detector_report_path,
        detector_output.get("path"),
        "detector output CSV",
    )
    if sha256_file(detector_output_path) != detector_csv_hash:
        raise ValueError("detector report 的 output CSV 路径绑定不一致")
    detected_images: set[str] = set()
    for line_number, row in enumerate(detector_rows, start=2):
        image = _safe_relative(row.get("image"), "detector.image")
        source_row = all_source_rows.get(image.casefold())
        if source_row is None:
            raise ValueError(f"detector CSV 第 {line_number} 行不在正式 manifests")
        if (
            str(row.get("source_image_sha256", "")).strip().casefold()
            != str(source_row.get("image_sha256", "")).strip().casefold()
            or str(row.get("detector", "")).strip() != first.detector
            or str(row.get("detector_version", "")).strip()
            != first.detector_version
            or str(row.get("model_sha256", "")).strip().casefold()
            != first.model_sha256
        ):
            raise ValueError(
                f"detector CSV 第 {line_number} 行 provenance 不一致"
            )
        detected_images.add(image.casefold())
    actual_images_with_detections = len(detected_images)
    if detector_output.get("images_with_detections") != actual_images_with_detections:
        raise ValueError("detector output 图片覆盖数无法复算")
    coverage = detector_payload.get("coverage")
    coverage_fields = (
        "expected_images",
        "attempted_images",
        "succeeded_images",
        "failed_images",
        "missing_checkpoint_images",
        "zero_person_images",
        "images_with_detections",
    )
    if (
        not isinstance(coverage, dict)
        or any(
            not isinstance(coverage.get(field), int)
            or isinstance(coverage.get(field), bool)
            or coverage[field] < 0
            for field in coverage_fields
        )
    ):
        raise ValueError("detector report coverage 字段无效")
    expected_images = len(all_source_rows)
    if (
        coverage["expected_images"] != expected_images
        or coverage["attempted_images"] + coverage["missing_checkpoint_images"]
        != expected_images
        or coverage["succeeded_images"] + coverage["failed_images"]
        != coverage["attempted_images"]
        or coverage["images_with_detections"] + coverage["zero_person_images"]
        != coverage["succeeded_images"]
        or coverage["images_with_detections"]
        != actual_images_with_detections
    ):
        raise ValueError("detector report coverage 无法独立复算")
    detector_coverage_gate_passed = (
        coverage["attempted_images"] == expected_images
        and coverage["succeeded_images"] == expected_images
        and coverage["failed_images"] == 0
        and coverage["missing_checkpoint_images"] == 0
        and coverage["zero_person_images"] == 0
        and actual_images_with_detections == expected_images
    )
    if (
        payload.get("detector_coverage_gate_passed")
        is not detector_coverage_gate_passed
    ):
        raise ValueError("review report 的 detector coverage gate 自报值不一致")

    selection = payload.get("selection")
    if not isinstance(selection, dict):
        raise ValueError("review report 缺少 selection")
    sampling_mode = str(selection.get("sampling_mode", ""))
    formal_uniform_verified = False
    for item in review_items:
        source_row = all_source_rows.get(item.image.casefold())
        if source_row is None:
            raise ValueError(f"review image 不在正式 manifests：{item.image}")
        if (
            item.source_image_sha256
            != str(source_row.get("image_sha256", "")).strip().casefold()
            or item.split != source_row["_split"]
            or item.class_index
            != int(str(source_row.get("class_index", "")).strip())
            or item.class_name != str(source_row.get("class_name", "")).strip()
            or item.video_path != _safe_relative(
                source_row.get("video_path"),
                "source.video_path",
            )
            or item.source_manifest_sha256
            != source_row["_manifest_sha256"]
        ):
            raise ValueError(f"review source row 与正式 manifest 不一致：{item.image}")
        source_image_path = (
            preparation_path.parent / "frames" / item.image
        ).resolve()
        try:
            source_image_path.relative_to(
                (preparation_path.parent / "frames").resolve()
            )
        except ValueError as exc:
            raise ValueError("review source image 路径超出 frames") from exc
        if (
            not source_image_path.is_file()
            or sha256_file(source_image_path) != item.source_image_sha256
        ):
            raise ValueError(
                f"review source image 字节无法复核：{item.image}"
            )
    if sampling_mode == FORMAL_SAMPLING_MODE:
        test_rows = [
            row for row in all_source_rows.values() if row["_split"] == "test"
        ]
        expected_rows = sorted(
            test_rows,
            key=lambda row: (
                _formal_uniform_rank(
                    row["image"],
                    str(row.get("image_sha256", "")).strip().casefold(),
                ),
                row["image"],
            ),
        )[:FORMAL_SAMPLE_SIZE]
        expected_images_in_order = [row["image"] for row in expected_rows]
        actual_images_in_order = [item.image for item in review_items]
        thresholds = selection.get("thresholds")
        threshold_values = (
            {
                key: _parse_finite(thresholds.get(key))
                for key in (
                    "low_confidence",
                    "small_area_ratio",
                    "border_ratio",
                    "extreme_aspect_ratio",
                )
            }
            if isinstance(thresholds, dict)
            else {}
        )
        formal_thresholds = (
            isinstance(thresholds, dict)
            and all(value is not None for value in threshold_values.values())
            and math.isclose(
                float(threshold_values["low_confidence"]),
                0.5,
                abs_tol=1e-12,
            )
            and math.isclose(
                float(threshold_values["small_area_ratio"]),
                0.10,
                abs_tol=1e-12,
            )
            and math.isclose(
                float(threshold_values["border_ratio"]),
                0.01,
                abs_tol=1e-12,
            )
            and math.isclose(
                float(threshold_values["extreme_aspect_ratio"]),
                1.5,
                abs_tol=1e-12,
            )
        )
        if (
            selection.get("algorithm") != FORMAL_SAMPLING_ALGORITHM
            or selection.get("seed") != FORMAL_SEED
            or selection.get("splits") != ["test"]
            or selection.get("requested_images") != FORMAL_SAMPLE_SIZE
            or selection.get("selected_images") != FORMAL_SAMPLE_SIZE
            or selection.get("candidate_population") != len(test_rows)
            or not math.isclose(
                float(selection.get("inclusion_probability", -1.0)),
                FORMAL_SAMPLE_SIZE / len(test_rows),
                rel_tol=0.0,
                abs_tol=1e-15,
            )
            or selection.get("outcome_independent") is not True
            or not formal_thresholds
            or len(review_items) != FORMAL_SAMPLE_SIZE
            or any(item.sampling_mode != FORMAL_SAMPLING_MODE for item in review_items)
            or any(item.split != "test" for item in review_items)
            or actual_images_in_order != expected_images_in_order
        ):
            raise ValueError("formal uniform test 抽样无法独立重放")
        for item in review_items:
            if item.review_id != _expected_review_id(
                item.image,
                item.source_image_sha256,
            ):
                raise ValueError("formal review_id 无法独立重放")
        formal_uniform_verified = True
    elif payload.get("formal_eligible") is True:
        raise ValueError("非 uniform 诊断抽样不得声明 formal_eligible=true")

    payload["_verification"] = {
        "artifact_integrity_verified": True,
        "source_formal_verified": source_formal,
        "formal_uniform_verified": formal_uniform_verified,
        "detector_coverage_gate_passed": detector_coverage_gate_passed,
        "blinded_annotation_manifest_sha256": sha256_file(blinded_path),
    }
    return payload


def _parse_detection(
    row: dict[str, str],
    review: ReviewItem,
) -> ParsedDetection:
    reasons: list[str] = []
    if str(row.get("category", "")).strip().casefold() != "person":
        reasons.append("category_not_person")
    if str(row.get("coordinate_space", "")).strip() != "pixel_xyxy":
        reasons.append("coordinate_space_not_pixel_xyxy")
    try:
        width = int(str(row.get("image_width", "")).strip())
        height = int(str(row.get("image_height", "")).strip())
    except ValueError:
        width = height = -1
    if width != review.image_width or height != review.image_height:
        reasons.append("image_size_mismatch")
    coordinates = tuple(
        _parse_finite(row.get(field)) for field in ("x1", "y1", "x2", "y2")
    )
    confidence = _parse_finite(row.get("confidence"))
    if any(value is None for value in coordinates):
        reasons.append("non_finite_coordinate")
        box = None
    else:
        x1, y1, x2, y2 = coordinates
        assert x1 is not None and y1 is not None
        assert x2 is not None and y2 is not None
        box = Box(x1=x1, y1=y1, x2=x2, y2=y2)
        if (
            x1 < 0.0
            or y1 < 0.0
            or x2 > review.image_width
            or y2 > review.image_height
            or x2 <= x1
            or y2 <= y1
        ):
            reasons.append("out_of_bounds_or_empty")
    if confidence is None or not 0.0 <= confidence <= 1.0:
        reasons.append("invalid_confidence")
    return ParsedDetection(
        box=box,
        confidence=confidence,
        invalid_reason=";".join(dict.fromkeys(reasons)) if reasons else None,
    )


def load_review_detections(
    detector_csv: Path,
    review_items: Sequence[ReviewItem],
) -> dict[str, tuple[ParsedDetection, ...]]:
    detector_sha256 = sha256_file(detector_csv)
    declared_hashes = {item.detector_csv_sha256 for item in review_items}
    if declared_hashes != {detector_sha256}:
        raise ValueError("检测 CSV SHA-256 与 review manifest 绑定值不一致")
    by_image = {item.image.casefold(): item for item in review_items}
    grouped: dict[str, list[ParsedDetection]] = defaultdict(list)
    rows = _read_csv(detector_csv, DETECTION_FIELDS)
    for line_number, row in enumerate(rows, start=2):
        image = _safe_relative(row.get("image"), "detector.image")
        review = by_image.get(image.casefold())
        if review is None:
            continue
        source_hash = str(row.get("source_image_sha256", "")).strip().casefold()
        model_hash = str(row.get("model_sha256", "")).strip().casefold()
        detector = str(row.get("detector", "")).strip()
        version = str(row.get("detector_version", "")).strip()
        if (
            source_hash != review.source_image_sha256
            or model_hash != review.model_sha256
            or detector != review.detector
            or version != review.detector_version
        ):
            raise ValueError(
                f"检测 CSV 第 {line_number} 行 provenance 与 review manifest 不一致"
            )
        grouped[review.review_id].append(_parse_detection(row, review))
    return {key: tuple(value) for key, value in grouped.items()}


def _validate_gt_box(
    row: dict[str, str],
    review: ReviewItem,
    line_number: int,
) -> Box:
    if str(row.get("coordinate_space", "")).strip() != "pixel_xyxy":
        raise ValueError(f"GT 第 {line_number} 行必须使用 pixel_xyxy")
    coordinates = tuple(
        _parse_finite(row.get(field)) for field in ("x1", "y1", "x2", "y2")
    )
    if any(value is None for value in coordinates):
        raise ValueError(f"GT 第 {line_number} 行坐标不是有限数")
    x1, y1, x2, y2 = coordinates
    assert x1 is not None and y1 is not None
    assert x2 is not None and y2 is not None
    if (
        x1 < 0.0
        or y1 < 0.0
        or x2 > review.image_width
        or y2 > review.image_height
        or x2 <= x1
        or y2 <= y1
    ):
        raise ValueError(f"GT 第 {line_number} 行坐标越界或为空框")
    return Box(x1=x1, y1=y1, x2=x2, y2=y2)


def load_ground_truth(
    ground_truth: Path,
    review_manifest: Path,
    review_items: Sequence[ReviewItem],
    *,
    blinded_annotation_manifest_sha256: str | None,
) -> tuple[
    dict[str, tuple[Box, ...]],
    dict[str, Box | None],
    set[str],
]:
    rows = _read_csv(ground_truth, GT_FIELDS)
    review_manifest_sha256 = sha256_file(review_manifest)
    by_id = {item.review_id: item for item in review_items}
    grouped: dict[str, list[Box]] = defaultdict(list)
    targets: dict[str, list[Box]] = defaultdict(list)
    categories: dict[str, list[str]] = defaultdict(list)
    annotators: set[str] = set()
    annotators_by_id: dict[str, set[str]] = defaultdict(set)
    gt_blinded_hashes: set[str] = set()
    covered: set[str] = set()
    for line_number, row in enumerate(rows, start=2):
        review_id = str(row.get("review_id", "")).strip()
        review = by_id.get(review_id)
        if review is None:
            raise ValueError(f"GT 第 {line_number} 行 review_id 不在复核清单内")
        image = _safe_relative(row.get("image"), "gt.image")
        if image != review.image:
            raise ValueError(f"GT 第 {line_number} 行 image 与 review_id 不一致")
        gt_blinded_hash = str(
            row.get("blinded_annotation_manifest_sha256", "")
        ).strip().casefold()
        if not _is_sha256(gt_blinded_hash):
            raise ValueError(f"GT 第 {line_number} 行 blinded manifest SHA-256 无效")
        gt_blinded_hashes.add(gt_blinded_hash)
        if (
            str(row.get("source_image_sha256", "")).strip().casefold()
            != review.source_image_sha256
            or str(row.get("review_manifest_sha256", "")).strip().casefold()
            != review_manifest_sha256
            or (
                blinded_annotation_manifest_sha256 is not None
                and gt_blinded_hash
                != blinded_annotation_manifest_sha256
            )
        ):
            raise ValueError(f"GT 第 {line_number} 行证据绑定不一致")
        if str(row.get("annotation_state", "")).strip().casefold() != "complete":
            raise ValueError(f"GT 第 {line_number} 行尚未标记为 complete")
        annotator = str(row.get("annotator", "")).strip()
        if not annotator:
            raise ValueError(f"GT 第 {line_number} 行缺少 annotator")
        annotators.add(annotator)
        annotators_by_id[review_id].add(annotator)
        try:
            width = int(str(row.get("image_width", "")).strip())
            height = int(str(row.get("image_height", "")).strip())
        except ValueError as exc:
            raise ValueError(f"GT 第 {line_number} 行图片尺寸无效") from exc
        if width != review.image_width or height != review.image_height:
            raise ValueError(f"GT 第 {line_number} 行图片尺寸与复核清单不一致")
        category = str(row.get("category", "")).strip().casefold()
        if category not in {"target_person", "person", "no_person"}:
            raise ValueError(
                f"GT 第 {line_number} 行 category 必须是 "
                "target_person、person 或 no_person"
            )
        if str(row.get("coordinate_space", "")).strip() != "pixel_xyxy":
            raise ValueError(f"GT 第 {line_number} 行必须使用 pixel_xyxy")
        categories[review_id].append(category)
        covered.add(review_id)
        if category in {"target_person", "person"}:
            box = _validate_gt_box(row, review, line_number)
            grouped[review_id].append(box)
            if category == "target_person":
                targets[review_id].append(box)
        elif any(str(row.get(field, "")).strip() for field in ("x1", "y1", "x2", "y2")):
            raise ValueError(f"GT 第 {line_number} 行 no_person 不应填写坐标")
    missing = sorted(set(by_id) - covered)
    if missing:
        raise ValueError(
            f"GT 未覆盖 review manifest 全部图片，缺少 {len(missing)} 张"
        )
    if len(gt_blinded_hashes) != 1:
        raise ValueError("GT 的 blinded annotation manifest SHA-256 不唯一")
    for review_id, values in categories.items():
        if len(annotators_by_id[review_id]) != 1:
            raise ValueError(f"GT 的 {review_id} 必须由同一 annotator 标注")
        no_person_count = values.count("no_person")
        person_count = values.count("person")
        target_count = values.count("target_person")
        if no_person_count:
            if (
                no_person_count != 1
                or person_count != 0
                or target_count != 0
                or len(values) != 1
            ):
                raise ValueError(
                    f"GT 的 {review_id} 无人图只能保留一行 no_person"
                )
        elif target_count != 1:
            raise ValueError(
                f"GT 的 {review_id} 有人图必须且只能有一个 target_person"
            )
        boxes = grouped.get(review_id, [])
        serialized = {
            (box.x1, box.y1, box.x2, box.y2)
            for box in boxes
        }
        if len(serialized) != len(boxes):
            raise ValueError(f"GT 的 {review_id} 出现重复人体框")
    return (
        {item.review_id: tuple(grouped.get(item.review_id, ())) for item in review_items},
        {
            item.review_id: (
                targets[item.review_id][0]
                if targets.get(item.review_id)
                else None
            )
            for item in review_items
        },
        annotators,
    )


def box_iou(left: Box, right: Box) -> float:
    intersection_width = max(
        0.0,
        min(left.x2, right.x2) - max(left.x1, right.x1),
    )
    intersection_height = max(
        0.0,
        min(left.y2, right.y2) - max(left.y1, right.y1),
    )
    intersection = intersection_width * intersection_height
    union = left.area + right.area - intersection
    return intersection / union if union > 0.0 else 0.0


def maximum_iou_matching(
    ground_truth: Sequence[Box],
    detections: Sequence[Box],
    *,
    iou_threshold: float,
) -> tuple[tuple[int, int, float], ...]:
    """计算 IoU 门限下的最大基数一对一匹配。"""

    adjacency: dict[int, list[tuple[int, float]]] = {}
    for gt_index, gt_box in enumerate(ground_truth):
        candidates = [
            (det_index, box_iou(gt_box, detection))
            for det_index, detection in enumerate(detections)
        ]
        adjacency[gt_index] = sorted(
            (
                (det_index, iou)
                for det_index, iou in candidates
                if iou >= iou_threshold
            ),
            key=lambda item: (-item[1], item[0]),
        )
    detector_to_gt: dict[int, int] = {}

    def augment(gt_index: int, seen_detectors: set[int]) -> bool:
        for detector_index, _iou in adjacency[gt_index]:
            if detector_index in seen_detectors:
                continue
            seen_detectors.add(detector_index)
            previous_gt = detector_to_gt.get(detector_index)
            if previous_gt is None or augment(previous_gt, seen_detectors):
                detector_to_gt[detector_index] = gt_index
                return True
        return False

    ordered_gt = sorted(
        range(len(ground_truth)),
        key=lambda index: (len(adjacency[index]), index),
    )
    for gt_index in ordered_gt:
        augment(gt_index, set())
    return tuple(
        sorted(
            (
                gt_index,
                detector_index,
                box_iou(ground_truth[gt_index], detections[detector_index]),
            )
            for detector_index, gt_index in detector_to_gt.items()
        )
    )


def wilson_interval(
    successes: int,
    trials: int,
    *,
    confidence_level: float = 0.95,
) -> dict[str, float | int | str] | None:
    """计算 95% Wilson score 区间；当前只支持常用的 95% 置信水平。"""

    if trials <= 0:
        return None
    if successes < 0 or successes > trials:
        raise ValueError("Wilson 区间的 successes/trials 无效")
    if not math.isclose(confidence_level, 0.95, abs_tol=1e-12):
        raise ValueError("当前 Wilson 实现仅支持 confidence_level=0.95")
    z = 1.959963984540054
    proportion = successes / trials
    denominator = 1.0 + z * z / trials
    center = (proportion + z * z / (2.0 * trials)) / denominator
    margin = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / trials
            + z * z / (4.0 * trials * trials)
        )
        / denominator
    )
    return {
        "method": "Wilson score",
        "confidence_level": confidence_level,
        "successes": successes,
        "trials": trials,
        "lower": max(0.0, center - margin),
        "upper": min(1.0, center + margin),
    }


def _percentile(sorted_values: Sequence[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("分位数输入不能为空")
    position = (len(sorted_values) - 1) * probability
    lower_index = int(math.floor(position))
    upper_index = int(math.ceil(position))
    if lower_index == upper_index:
        return sorted_values[lower_index]
    weight = position - lower_index
    return (
        sorted_values[lower_index] * (1.0 - weight)
        + sorted_values[upper_index] * weight
    )


def cluster_bootstrap_recall(
    image_counts: Sequence[tuple[int, int]],
    *,
    iterations: int = 2000,
    seed: int = 20260729,
) -> dict[str, float | int | str] | None:
    """以图片为 cluster 重采样，保留同图多人体框之间的相关性。"""

    eligible = [(matched, total) for matched, total in image_counts if total >= 0]
    if not eligible or sum(total for _, total in eligible) == 0:
        return None
    if iterations < 100:
        raise ValueError("bootstrap iterations 不得少于 100")
    rng = random.Random(seed)
    values: list[float] = []
    image_count = len(eligible)
    for _ in range(iterations):
        matched_sum = 0
        total_sum = 0
        for _sample in range(image_count):
            matched, total = eligible[rng.randrange(image_count)]
            matched_sum += matched
            total_sum += total
        if total_sum > 0:
            values.append(matched_sum / total_sum)
    if not values:
        return None
    values.sort()
    return {
        "method": "image-cluster percentile bootstrap",
        "confidence_level": 0.95,
        "iterations_requested": iterations,
        "iterations_effective": len(values),
        "seed": seed,
        "lower": _percentile(values, 0.025),
        "upper": _percentile(values, 0.975),
    }


def video_cluster_bootstrap_metrics(
    results: Sequence[ImageResult],
    *,
    iterations: int = 2000,
    seed: int = FORMAL_SEED,
) -> dict[str, Any] | None:
    """按 source video 重采样，作为同片段相关样本的主置信区间。"""

    if not results:
        return None
    if iterations < 100:
        raise ValueError("bootstrap iterations 不得少于 100")
    grouped: dict[str, list[ImageResult]] = defaultdict(list)
    for result in results:
        grouped[result.review.video_path].append(result)
    cluster_keys = sorted(grouped)
    cluster_stats: list[dict[str, int]] = []
    for key in cluster_keys:
        group = grouped[key]
        cluster_stats.append(
            {
                "tp": sum(result.matched for result in group),
                "fp": sum(result.unmatched_detections for result in group),
                "fn": sum(result.missed for result in group),
                "images": len(group),
                "target": sum(
                    result.target_box is not None for result in group
                ),
                "selected_success": sum(
                    result.selected_target_success for result in group
                ),
                "wrong_selection": sum(
                    result.wrong_selection for result in group
                ),
            }
        )
    rng = random.Random(seed)
    samples: dict[str, list[float]] = defaultdict(list)
    cluster_count = len(cluster_stats)
    for _ in range(iterations):
        totals = {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "images": 0,
            "target": 0,
            "selected_success": 0,
            "wrong_selection": 0,
        }
        for _sample in range(cluster_count):
            stat = cluster_stats[rng.randrange(cluster_count)]
            for field in totals:
                totals[field] += stat[field]
        recall_trials = totals["tp"] + totals["fn"]
        precision_trials = totals["tp"] + totals["fp"]
        recall = (
            totals["tp"] / recall_trials if recall_trials > 0 else None
        )
        precision = (
            totals["tp"] / precision_trials
            if precision_trials > 0
            else 0.0
            if recall_trials > 0
            else None
        )
        if recall is not None:
            samples["person_recall"].append(recall)
        if precision is not None:
            samples["person_precision"].append(precision)
        if (
            recall is not None
            and precision is not None
            and recall + precision > 0.0
        ):
            samples["person_f1"].append(
                2.0 * recall * precision / (recall + precision)
            )
        elif recall is not None and precision is not None:
            samples["person_f1"].append(0.0)
        if totals["images"] > 0:
            samples["false_positive_boxes_per_image"].append(
                totals["fp"] / totals["images"]
            )
        if totals["target"] > 0:
            samples["selected_target_recall"].append(
                totals["selected_success"] / totals["target"]
            )
            samples["wrong_selection_rate_over_target_images"].append(
                totals["wrong_selection"] / totals["target"]
            )
        selection_trials = (
            totals["selected_success"] + totals["wrong_selection"]
        )
        if selection_trials > 0:
            samples["wrong_selection_rate"].append(
                totals["wrong_selection"] / selection_trials
            )
    intervals: dict[str, dict[str, float | int]] = {}
    for metric, values in sorted(samples.items()):
        values.sort()
        intervals[metric] = {
            "samples": len(values),
            "lower": _percentile(values, 0.025),
            "upper": _percentile(values, 0.975),
        }
    return {
        "method": "source-video-cluster percentile bootstrap",
        "confidence_level": 0.95,
        "cluster_count": cluster_count,
        "iterations_requested": iterations,
        "seed": seed,
        "intervals": intervals,
    }


def _aggregate_metrics(results: Sequence[ImageResult]) -> dict[str, Any]:
    gt_boxes = sum(len(result.gt_boxes) for result in results)
    matched = sum(result.matched for result in results)
    missed = sum(result.missed for result in results)
    valid_detections = sum(len(result.valid_detections) for result in results)
    illegal_boxes = sum(len(result.illegal_reasons) for result in results)
    detector_rows = valid_detections + illegal_boxes
    unmatched = sum(result.unmatched_detections for result in results)
    precision_trials = matched + unmatched
    recall = matched / gt_boxes if gt_boxes else None
    precision = (
        matched / precision_trials
        if precision_trials
        else 0.0
        if gt_boxes
        else None
    )
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision is not None
        and recall is not None
        and precision + recall > 0.0
        else 0.0
        if precision is not None and recall is not None
        else None
    )
    target_images = sum(result.target_box is not None for result in results)
    selected_success = sum(
        result.selected_target_success for result in results
    )
    wrong_selection = sum(result.wrong_selection for result in results)
    no_selection = sum(result.no_selection for result in results)
    avoidable_wrong = sum(
        result.avoidable_wrong_selection for result in results
    )
    selection_trials = selected_success + wrong_selection
    return {
        "review_images": len(results),
        "gt_person_boxes": gt_boxes,
        "matched_person_boxes": matched,
        "missed_person_boxes": missed,
        "true_positive_person_boxes": matched,
        "false_positive_person_boxes": unmatched,
        "false_negative_person_boxes": missed,
        "person_recall": recall,
        "person_recall_ci95_wilson": wilson_interval(matched, gt_boxes),
        "person_precision": precision,
        "person_precision_ci95_wilson": wilson_interval(
            matched,
            precision_trials,
        ),
        "person_f1": f1,
        "false_positive_boxes_per_image": (
            unmatched / len(results) if results else None
        ),
        "miss_rate": missed / gt_boxes if gt_boxes else None,
        "miss_rate_ci95_wilson": wilson_interval(missed, gt_boxes),
        "detector_rows": detector_rows,
        "valid_detector_boxes": valid_detections,
        "illegal_detector_boxes": illegal_boxes,
        "illegal_detector_box_rate": (
            illegal_boxes / detector_rows if detector_rows else None
        ),
        "illegal_detector_box_rate_ci95_wilson": wilson_interval(
            illegal_boxes,
            detector_rows,
        ),
        "unmatched_valid_detector_boxes": unmatched,
        "target_person_images": target_images,
        "selected_target_successes": selected_success,
        "selected_target_recall": (
            selected_success / target_images if target_images else None
        ),
        "selected_target_recall_ci95_wilson": wilson_interval(
            selected_success,
            target_images,
        ),
        "wrong_selection_images": wrong_selection,
        "wrong_selection_rate": (
            wrong_selection / selection_trials if selection_trials else None
        ),
        "wrong_selection_rate_ci95_wilson": wilson_interval(
            wrong_selection,
            selection_trials,
        ),
        "wrong_selection_rate_over_target_images": (
            wrong_selection / target_images if target_images else None
        ),
        "wrong_selection_rate_over_target_images_ci95_wilson": wilson_interval(
            wrong_selection,
            target_images,
        ),
        "no_selection_images": no_selection,
        "avoidable_wrong_selection_images": avoidable_wrong,
    }


def _breakdown(
    results: Sequence[ImageResult],
    attribute: str,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[ImageResult]] = defaultdict(list)
    for result in results:
        grouped[str(getattr(result.review, attribute))].append(result)
    return [
        {"group": key, **_aggregate_metrics(group)}
        for key, group in sorted(grouped.items())
    ]


def evaluate_bbox_accuracy(
    *,
    review_manifest: Path,
    detector_csv: Path,
    output_report: Path,
    ground_truth: Path | None = None,
    review_report: Path | None = None,
    iou_threshold: float = 0.5,
    bootstrap_iterations: int = 2000,
    bootstrap_seed: int = 20260729,
    minimum_review_images: int = 200,
) -> dict[str, Any]:
    """核验证据链；GT 完整时复算准确率，否则只生成待标注状态报告。"""

    if (
        not math.isfinite(iou_threshold)
        or iou_threshold <= 0.0
        or iou_threshold > 1.0
    ):
        raise ValueError("iou_threshold 必须位于 (0, 1]")
    if minimum_review_images < 200:
        raise ValueError("minimum_review_images 硬下限为 200，只能提高")
    review_manifest = review_manifest.resolve()
    detector_csv = detector_csv.resolve()
    output_report = output_report.resolve()
    ground_truth = ground_truth.resolve() if ground_truth is not None else None
    if review_report is not None:
        review_report = review_report.resolve()

    review_items = load_review_manifest(review_manifest)
    review_payload = _validate_review_report(
        review_report,
        review_manifest,
        detector_csv,
        review_items,
    )
    verification = (
        review_payload.get("_verification")
        if isinstance(review_payload, dict)
        else None
    )
    artifact_integrity_verified = (
        isinstance(verification, dict)
        and verification.get("artifact_integrity_verified") is True
    )
    detector_coverage_gate_passed = (
        verification.get("detector_coverage_gate_passed") is True
        if isinstance(verification, dict)
        else False
    )
    detections = load_review_detections(detector_csv, review_items)
    base_report: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA,
        "created_at": utc_now(),
        "artifact_integrity_verified": artifact_integrity_verified,
        "detector_coverage_gate_passed": detector_coverage_gate_passed,
        "configuration": {
            "iou_threshold": iou_threshold,
            "matching": "maximum-cardinality-one-to-one-at-iou-threshold",
            "precision_zero_division": 0,
            "roi_selection_rule": "largest-area-then-confidence",
            "bootstrap_iterations": bootstrap_iterations,
            "bootstrap_seed": bootstrap_seed,
            "minimum_formal_review_images": minimum_review_images,
        },
        "evidence": {
            "review_manifest": {
                "path": _report_reference(
                    review_manifest,
                    output_report.parent,
                ),
                "sha256": sha256_file(review_manifest),
                "images": len(review_items),
            },
            "review_report": (
                {
                    "path": _report_reference(
                        review_report,
                        output_report.parent,
                    ),
                    "sha256": sha256_file(review_report),
                    "artifact_integrity_verified": (
                        artifact_integrity_verified
                    ),
                }
                if review_report is not None and review_payload is not None
                else None
            ),
            "detector_csv": {
                "path": _report_reference(
                    detector_csv,
                    output_report.parent,
                ),
                "sha256": sha256_file(detector_csv),
            },
            "model_sha256": review_items[0].model_sha256,
            "preparation_report_sha256": (
                review_items[0].preparation_report_sha256
            ),
        },
    }
    if ground_truth is None:
        report = {
            **base_report,
            "status": "awaiting_human_annotation",
            "formal_eligible": False,
            "ground_truth": None,
            "metrics": None,
            "note": (
                "未提供人工 GT，因此没有计算 Recall、漏检率或准确率；"
                "检测框不能替代人工真值。"
            ),
        }
        _write_json_atomic(output_report, report)
        return report

    if (
        isinstance(verification, dict)
        and verification.get("formal_uniform_verified") is True
        and (
            not math.isclose(iou_threshold, 0.5, abs_tol=1e-12)
            or bootstrap_iterations < 2000
            or bootstrap_seed != FORMAL_SEED
        )
    ):
        raise ValueError(
            "正式 bbox 准确率固定要求 IoU=0.5、bootstrap_iterations>=2000 "
            "且 bootstrap_seed=20260729"
        )

    gt_by_review, target_by_review, annotators = load_ground_truth(
        ground_truth,
        review_manifest,
        review_items,
        blinded_annotation_manifest_sha256=(
            str(verification["blinded_annotation_manifest_sha256"])
            if isinstance(verification, dict)
            and _is_sha256(
                verification.get("blinded_annotation_manifest_sha256")
            )
            else None
        ),
    )
    results: list[ImageResult] = []
    missed_examples: list[dict[str, Any]] = []
    illegal_examples: list[dict[str, Any]] = []
    selected_target_failure_examples: list[dict[str, Any]] = []
    illegal_reason_counts: Counter[str] = Counter()
    for review in review_items:
        parsed = detections.get(review.review_id, ())
        valid = tuple(item for item in parsed if item.valid)
        illegal_boxes = tuple(
            item.invalid_reason
            for item in parsed
            if item.invalid_reason is not None
        )
        illegal_reasons = tuple(
            reason
            for entry in illegal_boxes
            for reason in entry.split(";")
        )
        illegal_reason_counts.update(illegal_reasons)
        valid_boxes = tuple(
            item.box for item in valid if item.box is not None
        )
        gt_boxes = gt_by_review[review.review_id]
        target_box = target_by_review[review.review_id]
        matches = maximum_iou_matching(
            gt_boxes,
            valid_boxes,
            iou_threshold=iou_threshold,
        )
        matched_gt = {match[0] for match in matches}
        for index, gt_box in enumerate(gt_boxes):
            if index not in matched_gt and len(missed_examples) < 50:
                missed_examples.append(
                    {
                        "review_id": review.review_id,
                        "image": review.image,
                        "split": review.split,
                        "class_name": review.class_name,
                        "difficulty_type": review.difficulty_type,
                        "gt_box": {
                            "x1": gt_box.x1,
                            "y1": gt_box.y1,
                            "x2": gt_box.x2,
                            "y2": gt_box.y2,
                        },
                    }
                )
        if illegal_boxes and len(illegal_examples) < 50:
            illegal_examples.append(
                {
                    "review_id": review.review_id,
                    "image": review.image,
                    "reasons": list(illegal_reasons),
                }
            )
        selected_detection = (
            max(
                valid,
                key=lambda item: (
                    item.box.area if item.box is not None else -1.0,
                    item.confidence
                    if item.confidence is not None
                    else -1.0,
                ),
            )
            if valid
            else None
        )
        selected_target_iou = (
            box_iou(selected_detection.box, target_box)
            if selected_detection is not None
            and selected_detection.box is not None
            and target_box is not None
            else None
        )
        selected_success = int(
            target_box is not None
            and selected_target_iou is not None
            and selected_target_iou >= iou_threshold
        )
        wrong_selection = int(
            target_box is not None
            and selected_detection is not None
            and not selected_success
        )
        no_selection = int(
            target_box is not None and selected_detection is None
        )
        best_target_iou = (
            max((box_iou(box, target_box) for box in valid_boxes), default=0.0)
            if target_box is not None
            else None
        )
        avoidable_wrong_selection = int(
            bool(wrong_selection)
            and best_target_iou is not None
            and best_target_iou >= iou_threshold
        )
        if (
            target_box is not None
            and not selected_success
            and len(selected_target_failure_examples) < 50
        ):
            selected_target_failure_examples.append(
                {
                    "review_id": review.review_id,
                    "image": review.image,
                    "video_path": review.video_path,
                    "failure_type": (
                        "no_selection"
                        if no_selection
                        else "wrong_largest_area_selection"
                    ),
                    "selected_target_iou": selected_target_iou,
                    "best_available_target_iou": best_target_iou,
                    "avoidable_wrong_selection": bool(
                        avoidable_wrong_selection
                    ),
                    "selected_box": (
                        {
                            "x1": selected_detection.box.x1,
                            "y1": selected_detection.box.y1,
                            "x2": selected_detection.box.x2,
                            "y2": selected_detection.box.y2,
                            "confidence": selected_detection.confidence,
                        }
                        if selected_detection is not None
                        and selected_detection.box is not None
                        else None
                    ),
                }
            )
        results.append(
            ImageResult(
                review=review,
                gt_boxes=gt_boxes,
                target_box=target_box,
                valid_detections=valid,
                illegal_reasons=illegal_boxes,
                matched=len(matches),
                missed=len(gt_boxes) - len(matches),
                unmatched_detections=len(valid_boxes) - len(matches),
                selected_target_success=selected_success,
                wrong_selection=wrong_selection,
                no_selection=no_selection,
                avoidable_wrong_selection=avoidable_wrong_selection,
                selected_target_iou=selected_target_iou,
            )
        )

    overall = _aggregate_metrics(results)
    overall["person_recall_ci95_image_cluster_bootstrap"] = (
        cluster_bootstrap_recall(
            [(result.matched, len(result.gt_boxes)) for result in results],
            iterations=bootstrap_iterations,
            seed=bootstrap_seed,
        )
    )
    overall["primary_ci95_source_video_cluster_bootstrap"] = (
        video_cluster_bootstrap_metrics(
            results,
            iterations=bootstrap_iterations,
            seed=bootstrap_seed,
        )
    )
    gt_person_boxes = int(overall["gt_person_boxes"])
    formal_eligible = (
        len(review_items) >= minimum_review_images
        and minimum_review_images >= 200
        and math.isclose(iou_threshold, 0.5, abs_tol=1e-12)
        and gt_person_boxes > 0
        and bootstrap_iterations >= 2000
        and bootstrap_seed == FORMAL_SEED
        and artifact_integrity_verified
        and isinstance(verification, dict)
        and verification.get("source_formal_verified") is True
        and verification.get("formal_uniform_verified") is True
    )
    report = {
        **base_report,
        "status": "completed",
        "formal_eligible": formal_eligible,
        "ground_truth": {
            "path": _report_reference(
                ground_truth,
                output_report.parent,
            ),
            "sha256": sha256_file(ground_truth),
            "coverage_complete": True,
            "review_images": len(review_items),
            "annotators": sorted(annotators),
            "coordinate_space": "pixel_xyxy",
        },
        "metrics": {
            "overall": overall,
            "by_split": _breakdown(results, "split"),
            "by_class": _breakdown(results, "class_name"),
            "by_difficulty": _breakdown(results, "difficulty_type"),
            "illegal_reason_counts": dict(sorted(illegal_reason_counts.items())),
            "missed_examples": missed_examples,
            "illegal_examples": illegal_examples,
            "selected_target_failure_examples": (
                selected_target_failure_examples
            ),
        },
        "note": (
            "所有人工 GT 人体框用于 Recall/Precision/F1；同图框采用 IoU "
            "门限下最大基数一对一匹配。下游目标指标严格复用"
            "largest-area-then-confidence 唯一选框规则；主 Bootstrap "
            "以 source video 为 cluster，Wilson 仅作框级辅助。"
        ),
    }
    _write_json_atomic(output_report, report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "复算人体检测框人工准确率；未提供 --ground-truth 时只核验证据链，"
            "不生成伪准确率。"
        )
    )
    parser.add_argument(
        "--review-manifest",
        type=Path,
        default=Path("evidence/bbox/review_set/review_manifest.csv"),
    )
    parser.add_argument(
        "--review-report",
        type=Path,
        required=True,
        help="必须显式传入 review_report.json，以复算其全部上游绑定",
    )
    parser.add_argument(
        "--detector-csv",
        type=Path,
        default=Path("data/omnifall/person_detections.csv"),
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        help="人工完成的 pixel_xyxy GT CSV；不提供则明确不计算指标",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("evidence/bbox/bbox_accuracy.json"),
    )
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260729)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = evaluate_bbox_accuracy(
        review_manifest=args.review_manifest,
        review_report=args.review_report,
        detector_csv=args.detector_csv,
        ground_truth=args.ground_truth,
        output_report=args.output,
        iou_threshold=args.iou_threshold,
        bootstrap_iterations=args.bootstrap_iterations,
        bootstrap_seed=args.bootstrap_seed,
    )
    if report["metrics"] is None:
        print("未提供人工 GT：证据链已核验，准确率指标未计算。")
    else:
        overall = report["metrics"]["overall"]
        print(
            "bbox 人工复核完成："
            f"GT={overall['gt_person_boxes']}，"
            f"missed={overall['missed_person_boxes']}，"
            f"recall={overall['person_recall']}，"
            f"illegal={overall['illegal_detector_boxes']}。"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
