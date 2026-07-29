"""构建可复核、可追溯的人体框人工标注抽样包。

该工具只负责抽样和准备空白 GT 模板，不会把检测框当成人工真值，也不会
生成任何准确率指标。正式模式固定从 test manifest 做 outcome-independent
SHA-256 均匀抽样；按 split、类别、困难类型分层的模式仅供诊断。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np


REVIEW_SCHEMA = "phasefall-bbox-review-set-v1"
PREPARATION_SCHEMA = "phasefall-omnifall-preparation-v1"
DETECTOR_SCHEMA = "phasefall-person-detection-v1"
SHA256_CHARS = frozenset("0123456789abcdef")
SPLIT_ORDER = {"train": 0, "val": 1, "test": 2}
FORMAL_SAMPLING_MODE = "formal_uniform_test"
DIAGNOSTIC_SAMPLING_MODE = "diagnostic_stratified"
FORMAL_SEED = 20260729
FORMAL_SAMPLE_SIZE = 240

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
REVIEW_FIELDS = (
    "review_id",
    "image",
    "package_image",
    "source_image_sha256",
    "split",
    "class_index",
    "class_name",
    "video_path",
    "sampling_mode",
    "difficulty_type",
    "difficulty_score",
    "detector_person_count",
    "detector_invalid_count",
    "detector_selected_confidence",
    "detector_selected_area_ratio",
    "detector_selected_aspect_ratio",
    "detector_selected_touches_border",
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
GT_TEMPLATE_FIELDS = (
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
    "notes",
)


@dataclass(frozen=True)
class SourceItem:
    image: str
    source_image_sha256: str
    split: str
    class_index: int
    class_name: str
    video_path: str
    source_manifest_sha256: str


@dataclass(frozen=True)
class DetectorBox:
    image: str
    source_image_sha256: str
    x1: float | None
    y1: float | None
    x2: float | None
    y2: float | None
    image_width: int | None
    image_height: int | None
    confidence: float | None
    detector: str
    detector_version: str
    model_sha256: str
    invalid_reason: str | None

    @property
    def valid(self) -> bool:
        return self.invalid_reason is None

    @property
    def width(self) -> float:
        if self.x1 is None or self.x2 is None:
            return 0.0
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        if self.y1 is None or self.y2 is None:
            return 0.0
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    @property
    def area_ratio(self) -> float:
        if not self.valid or not self.image_width or not self.image_height:
            return 0.0
        return self.area / float(self.image_width * self.image_height)

    @property
    def aspect_ratio(self) -> float:
        if self.height <= 0.0:
            return 0.0
        return self.width / self.height

    def touches_border(self, border_ratio: float) -> bool:
        if (
            not self.valid
            or self.x1 is None
            or self.y1 is None
            or self.x2 is None
            or self.y2 is None
            or self.image_width is None
            or self.image_height is None
        ):
            return False
        margin_x = max(2.0, self.image_width * border_ratio)
        margin_y = max(2.0, self.image_height * border_ratio)
        return (
            self.x1 <= margin_x
            or self.y1 <= margin_y
            or self.x2 >= self.image_width - margin_x
            or self.y2 >= self.image_height - margin_y
        )


@dataclass(frozen=True)
class Candidate:
    source: SourceItem
    boxes: tuple[DetectorBox, ...]
    difficulty_type: str
    difficulty_score: float
    selected_box: DetectorBox | None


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


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"找不到{label}：{path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label}不是有效的 UTF-8 JSON：{path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label}根节点必须是 JSON object：{path}")
    return payload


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


def _write_csv_atomic(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[dict[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _reference_path(path: Path, report_parent: Path) -> str:
    """优先记录相对 review report 的可移植路径，跨盘时保留绝对路径。"""

    try:
        return Path(
            os.path.relpath(path.resolve(), report_parent.resolve())
        ).as_posix()
    except ValueError:
        return str(path.resolve())


def _load_formal_sources(
    data_root: Path,
    preparation_report: Path,
    splits: Sequence[str],
) -> tuple[list[SourceItem], dict[str, str], dict[str, Any]]:
    payload = _read_json_object(preparation_report, "正式数据准备报告")
    if payload.get("schema_version") != PREPARATION_SCHEMA:
        raise ValueError("数据准备报告 schema_version 不受支持")
    dataset = payload.get("dataset")
    if not isinstance(dataset, dict) or dataset.get("formal_eligible") is not True:
        raise ValueError("仅允许从 formal_eligible=true 的正式数据清单抽样")
    class_names = payload.get("configuration", {}).get("class_names")
    if (
        not isinstance(class_names, list)
        or not class_names
        or not all(isinstance(item, str) and item for item in class_names)
    ):
        raise ValueError("数据准备报告缺少 configuration.class_names")
    split_reports = payload.get("splits")
    if not isinstance(split_reports, dict):
        raise ValueError("数据准备报告缺少 splits")

    items: list[SourceItem] = []
    manifest_hashes: dict[str, str] = {}
    seen_images: set[str] = set()
    for split in splits:
        if split not in SPLIT_ORDER:
            raise ValueError(f"不支持的数据划分：{split}")
        summary = split_reports.get(split)
        if not isinstance(summary, dict):
            raise ValueError(f"数据准备报告缺少 {split} 摘要")
        manifest_name = _safe_relative(
            summary.get("manifest", f"{split}_manifest.csv"),
            f"{split}.manifest",
        )
        manifest_path = (data_root / manifest_name).resolve()
        try:
            manifest_path.relative_to(data_root.resolve())
        except ValueError as exc:
            raise ValueError(f"{split} manifest 超出 data_root") from exc
        actual_hash = sha256_file(manifest_path)
        if summary.get("manifest_sha256") != actual_hash:
            raise ValueError(f"{split} manifest SHA-256 与正式报告不一致")
        rows = _read_csv(
            manifest_path,
            (
                "image",
                "image_sha256",
                "class_index",
                "class_name",
                "video_path",
            ),
        )
        if summary.get("written_samples") != len(rows):
            raise ValueError(f"{split} manifest 样本数与正式报告不一致")
        if summary.get("failures") != 0:
            raise ValueError(f"{split} 正式抽帧报告仍包含失败记录")
        manifest_hashes[split] = actual_hash
        for line_number, row in enumerate(rows, start=2):
            image = _safe_relative(row.get("image"), "image")
            if image.split("/", 1)[0] != split:
                raise ValueError(
                    f"{split} manifest 第 {line_number} 行 image 划分不一致"
                )
            image_key = image.casefold()
            if image_key in seen_images:
                raise ValueError(f"正式 manifests 出现重复 image：{image}")
            seen_images.add(image_key)
            image_hash = str(row.get("image_sha256", "")).strip().casefold()
            if not _is_sha256(image_hash):
                raise ValueError(
                    f"{split} manifest 第 {line_number} 行 image_sha256 无效"
                )
            try:
                class_index = int(str(row.get("class_index", "")).strip())
            except ValueError as exc:
                raise ValueError(
                    f"{split} manifest 第 {line_number} 行 class_index 无效"
                ) from exc
            class_name = str(row.get("class_name", "")).strip()
            if (
                not 0 <= class_index < len(class_names)
                or class_names[class_index] != class_name
            ):
                raise ValueError(
                    f"{split} manifest 第 {line_number} 行类别索引与名称不一致"
                )
            video_path = _safe_relative(row.get("video_path"), "video_path")
            items.append(
                SourceItem(
                    image=image,
                    source_image_sha256=image_hash,
                    split=split,
                    class_index=class_index,
                    class_name=class_name,
                    video_path=video_path,
                    source_manifest_sha256=actual_hash,
                )
            )
    return items, manifest_hashes, payload


def _parse_finite(value: object) -> float | None:
    try:
        parsed = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _parse_positive_int(value: object) -> int | None:
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _parse_detector_box(
    row: dict[str, str],
    *,
    expected_detector: str,
    expected_version: str,
    expected_model_sha256: str,
) -> DetectorBox:
    image = _safe_relative(row.get("image"), "detector.image")
    source_hash = str(row.get("source_image_sha256", "")).strip().casefold()
    detector = str(row.get("detector", "")).strip()
    detector_version = str(row.get("detector_version", "")).strip()
    model_sha256 = str(row.get("model_sha256", "")).strip().casefold()
    if (
        detector != expected_detector
        or detector_version != expected_version
        or model_sha256 != expected_model_sha256
    ):
        raise ValueError(f"检测行 provenance 与检测报告不一致：{image}")

    x1 = _parse_finite(row.get("x1"))
    y1 = _parse_finite(row.get("y1"))
    x2 = _parse_finite(row.get("x2"))
    y2 = _parse_finite(row.get("y2"))
    confidence = _parse_finite(row.get("confidence"))
    image_width = _parse_positive_int(row.get("image_width"))
    image_height = _parse_positive_int(row.get("image_height"))
    reasons: list[str] = []
    if str(row.get("category", "")).strip().casefold() != "person":
        reasons.append("category_not_person")
    if str(row.get("coordinate_space", "")).strip() != "pixel_xyxy":
        reasons.append("coordinate_space_not_pixel_xyxy")
    if None in (x1, y1, x2, y2):
        reasons.append("non_finite_coordinate")
    if confidence is None or not 0.0 <= confidence <= 1.0:
        reasons.append("invalid_confidence")
    if image_width is None or image_height is None:
        reasons.append("invalid_image_size")
    if (
        not reasons
        and x1 is not None
        and y1 is not None
        and x2 is not None
        and y2 is not None
        and image_width is not None
        and image_height is not None
        and (
            x1 < 0.0
            or y1 < 0.0
            or x2 > image_width
            or y2 > image_height
            or x2 <= x1
            or y2 <= y1
        )
    ):
        reasons.append("out_of_bounds_or_empty")
    return DetectorBox(
        image=image,
        source_image_sha256=source_hash,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        image_width=image_width,
        image_height=image_height,
        confidence=confidence,
        detector=detector,
        detector_version=detector_version,
        model_sha256=model_sha256,
        invalid_reason=";".join(reasons) if reasons else None,
    )


def _load_detector_boxes(
    detector_csv: Path,
    detector_report: Path,
    preparation_report: Path,
    sources: Sequence[SourceItem],
    manifest_hashes: dict[str, str],
) -> tuple[
    dict[str, tuple[DetectorBox, ...]],
    dict[str, str],
    dict[str, Any],
]:
    payload = _read_json_object(detector_report, "人体检测报告")
    if payload.get("schema_version") != DETECTOR_SCHEMA:
        raise ValueError("人体检测报告 schema_version 不受支持")
    preparation_descriptor = payload.get("source_preparation_report")
    if not isinstance(preparation_descriptor, dict):
        raise ValueError("人体检测报告缺少 source_preparation_report")
    if preparation_descriptor.get("sha256") != sha256_file(preparation_report):
        raise ValueError("人体检测报告绑定的数据准备报告 SHA-256 不一致")

    model = payload.get("model")
    if not isinstance(model, dict):
        raise ValueError("人体检测报告缺少 model")
    model_sha256 = str(model.get("sha256", "")).strip().casefold()
    detector_name = str(model.get("name", "")).strip()
    detector_version = str(model.get("version", "")).strip()
    if not _is_sha256(model_sha256) or not detector_name or not detector_version:
        raise ValueError("人体检测报告的模型 provenance 不完整")

    report_manifests = payload.get("source_manifests")
    if not isinstance(report_manifests, dict):
        raise ValueError("人体检测报告缺少 source_manifests")
    for split, expected_hash in manifest_hashes.items():
        descriptor = report_manifests.get(split)
        if (
            not isinstance(descriptor, dict)
            or descriptor.get("sha256") != expected_hash
        ):
            raise ValueError(f"人体检测报告绑定的 {split} manifest 不一致")

    output_manifest = payload.get("output_manifest")
    if not isinstance(output_manifest, dict):
        raise ValueError("人体检测报告缺少 output_manifest")
    detector_csv_sha256 = sha256_file(detector_csv)
    if output_manifest.get("sha256") != detector_csv_sha256:
        raise ValueError("检测 CSV SHA-256 与检测报告不一致")
    rows = _read_csv(detector_csv, DETECTION_FIELDS)
    if output_manifest.get("row_count") != len(rows):
        raise ValueError("检测 CSV 行数与检测报告不一致")

    coverage = payload.get("coverage")
    if not isinstance(coverage, dict):
        raise ValueError("人体检测报告缺少 coverage")
    expected_images = len(sources)
    coverage_fields = (
        "expected_images",
        "attempted_images",
        "succeeded_images",
        "failed_images",
        "missing_checkpoint_images",
        "zero_person_images",
        "images_with_detections",
    )
    if any(
        not isinstance(coverage.get(field), int)
        or isinstance(coverage.get(field), bool)
        or int(coverage[field]) < 0
        for field in coverage_fields
    ):
        raise ValueError("人体检测报告 coverage 字段不完整或无效")
    if coverage["expected_images"] != expected_images:
        raise ValueError("人体检测报告 expected_images 与正式 manifests 不一致")
    if (
        coverage["attempted_images"] + coverage["missing_checkpoint_images"]
        != expected_images
        or coverage["succeeded_images"] + coverage["failed_images"]
        != coverage["attempted_images"]
        or coverage["images_with_detections"] + coverage["zero_person_images"]
        != coverage["succeeded_images"]
    ):
        raise ValueError("人体检测报告 coverage 内部计数不守恒")

    source_by_image = {item.image.casefold(): item for item in sources}
    grouped: dict[str, list[DetectorBox]] = defaultdict(list)
    for line_number, row in enumerate(rows, start=2):
        box = _parse_detector_box(
            row,
            expected_detector=detector_name,
            expected_version=detector_version,
            expected_model_sha256=model_sha256,
        )
        source = source_by_image.get(box.image.casefold())
        if source is None:
            raise ValueError(
                f"检测 CSV 第 {line_number} 行引用了正式 manifests 外的图片"
            )
        if box.source_image_sha256 != source.source_image_sha256:
            raise ValueError(
                f"检测 CSV 第 {line_number} 行 source_image_sha256 不一致"
            )
        grouped[source.image.casefold()].append(box)
    actual_images_with_detections = len(grouped)
    if (
        output_manifest.get("images_with_detections")
        != actual_images_with_detections
        or coverage["images_with_detections"] != actual_images_with_detections
    ):
        raise ValueError("检测 CSV 图片覆盖数与检测报告不一致")
    coverage_gate_passed = (
        coverage["attempted_images"] == expected_images
        and coverage["succeeded_images"] == expected_images
        and coverage["failed_images"] == 0
        and coverage["missing_checkpoint_images"] == 0
        and coverage["zero_person_images"] == 0
        and actual_images_with_detections == expected_images
    )
    return (
        {key: tuple(value) for key, value in grouped.items()},
        {
            "detector": detector_name,
            "detector_version": detector_version,
            "model_sha256": model_sha256,
            "detector_csv_sha256": detector_csv_sha256,
            "detector_report_sha256": sha256_file(detector_report),
            "detector_coverage_gate_passed": coverage_gate_passed,
        },
        payload,
    )


def classify_difficulty(
    boxes: Sequence[DetectorBox],
    *,
    low_confidence_threshold: float = 0.5,
    small_area_ratio: float = 0.10,
    border_ratio: float = 0.01,
    extreme_aspect_ratio: float = 1.5,
) -> tuple[str, float, DetectorBox | None]:
    """将一张图片归入唯一困难类型，顺序体现人工复核优先级。"""

    invalid_count = sum(not box.valid for box in boxes)
    valid = [box for box in boxes if box.valid]
    if invalid_count:
        return "invalid_box", float(invalid_count), None
    if not valid:
        return "no_detection", 1.0, None
    selected = max(
        valid,
        key=lambda box: (
            box.area,
            box.confidence if box.confidence is not None else -1.0,
        ),
    )
    if len(valid) > 1:
        return "multi_person", float(len(valid)), selected
    confidence = selected.confidence or 0.0
    if confidence < low_confidence_threshold:
        return "low_confidence", 1.0 - confidence, selected
    if selected.area_ratio < small_area_ratio:
        return "small_person", 1.0 - selected.area_ratio, selected
    if selected.touches_border(border_ratio):
        return "border_touch", 1.0, selected
    aspect = selected.aspect_ratio
    if aspect >= extreme_aspect_ratio or (
        aspect > 0.0 and aspect <= 1.0 / extreme_aspect_ratio
    ):
        return "extreme_aspect", max(aspect, 1.0 / aspect), selected
    return "nominal", 0.0, selected


def _stable_rank(seed: int, candidate: Candidate) -> str:
    key = (
        f"{seed}\0{candidate.source.split}\0{candidate.source.class_name}"
        f"\0{candidate.difficulty_type}\0{candidate.source.image}"
        f"\0{candidate.source.source_image_sha256}"
    )
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _uniform_rank(seed: int, candidate: Candidate) -> str:
    """正式均匀抽样只依赖固定 seed 与源样本身份，不读取检测结果。"""

    source = candidate.source
    key = (
        f"phasefall-formal-uniform-test-v1\0{seed}\0{source.image}"
        f"\0{source.source_image_sha256}"
    )
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def select_uniform_candidates(
    candidates: Sequence[Candidate],
    *,
    sample_size: int,
    seed: int,
) -> list[Candidate]:
    """按源样本 SHA 排名做等概率无放回抽样，检测 outcome 不参与排序。"""

    if sample_size <= 0 or sample_size > len(candidates):
        raise ValueError("uniform 抽样数量必须位于候选总体范围内")
    ranked = sorted(
        candidates,
        key=lambda candidate: (
            _uniform_rank(seed, candidate),
            candidate.source.image,
        ),
    )
    return ranked[:sample_size]


def select_stratified_candidates(
    candidates: Sequence[Candidate],
    *,
    sample_size: int,
    seed: int,
    minimum_sample_size: int = 200,
) -> list[Candidate]:
    """按 split/class/difficulty 分层轮询抽样，保证结果稳定且不重复。"""

    if sample_size < minimum_sample_size:
        raise ValueError(
            f"正式人工复核集至少需要 {minimum_sample_size} 张，"
            f"当前请求 {sample_size} 张"
        )
    if len(candidates) < sample_size:
        raise ValueError(
            f"候选图片仅 {len(candidates)} 张，无法抽取 {sample_size} 张"
        )
    groups: dict[tuple[str, int, str], list[Candidate]] = defaultdict(list)
    for candidate in candidates:
        key = (
            candidate.source.split,
            candidate.source.class_index,
            candidate.difficulty_type,
        )
        groups[key].append(candidate)
    for group in groups.values():
        group.sort(key=lambda item: (_stable_rank(seed, item), item.source.image))
    group_keys = sorted(
        groups,
        key=lambda key: (SPLIT_ORDER.get(key[0], 99), key[1], key[2]),
    )
    positions = {key: 0 for key in group_keys}
    selected: list[Candidate] = []
    while len(selected) < sample_size:
        added = 0
        for key in group_keys:
            position = positions[key]
            if position >= len(groups[key]):
                continue
            selected.append(groups[key][position])
            positions[key] += 1
            added += 1
            if len(selected) == sample_size:
                break
        if added == 0:
            raise RuntimeError("分层抽样提前耗尽候选图片")
    return sorted(
        selected,
        key=lambda item: (
            SPLIT_ORDER.get(item.source.split, 99),
            item.source.class_index,
            item.difficulty_type,
            item.source.image,
        ),
    )


def _decode_image(payload: bytes, image: str) -> tuple[int, int]:
    frame = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"正式源图片无法解码：{image}")
    height, width = frame.shape[:2]
    return int(width), int(height)


def _review_id(seed: int, source: SourceItem) -> str:
    payload = (
        f"phasefall-bbox-review-v1\0{seed}\0{source.image}"
        f"\0{source.source_image_sha256}"
    )
    return f"bbox-{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:20]}"


def build_bbox_review_set(
    *,
    data_root: Path,
    detector_csv: Path,
    detector_report: Path,
    preparation_report: Path,
    output_dir: Path,
    splits: Sequence[str] = ("test",),
    sample_size: int = FORMAL_SAMPLE_SIZE,
    seed: int = FORMAL_SEED,
    minimum_sample_size: int = 200,
    sampling_mode: str = FORMAL_SAMPLING_MODE,
    copy_images: bool = True,
    low_confidence_threshold: float = 0.5,
    small_area_ratio: float = 0.10,
    border_ratio: float = 0.01,
    extreme_aspect_ratio: float = 1.5,
) -> dict[str, Any]:
    """构建 review manifest、空白 GT 模板和证据报告。"""

    data_root = data_root.resolve()
    detector_csv = detector_csv.resolve()
    detector_report = detector_report.resolve()
    preparation_report = preparation_report.resolve()
    output_dir = output_dir.resolve()
    normalized_splits = tuple(dict.fromkeys(splits))
    if not normalized_splits:
        raise ValueError("至少需要一个 split")
    if minimum_sample_size < 200:
        raise ValueError("minimum_sample_size 硬下限为 200，只能提高")
    if sampling_mode not in {
        FORMAL_SAMPLING_MODE,
        DIAGNOSTIC_SAMPLING_MODE,
    }:
        raise ValueError(f"不支持的 sampling_mode：{sampling_mode}")
    for name, value in (
        ("low_confidence_threshold", low_confidence_threshold),
        ("small_area_ratio", small_area_ratio),
        ("border_ratio", border_ratio),
        ("extreme_aspect_ratio", extreme_aspect_ratio),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} 必须是有限正数")
    if low_confidence_threshold > 1.0 or small_area_ratio >= 1.0:
        raise ValueError("置信度和面积比例阈值必须位于合理范围")
    if border_ratio >= 0.5 or extreme_aspect_ratio <= 1.0:
        raise ValueError("边界比例或极端宽高比阈值无效")
    formal_thresholds = (
        math.isclose(low_confidence_threshold, 0.5, abs_tol=1e-12)
        and math.isclose(small_area_ratio, 0.10, abs_tol=1e-12)
        and math.isclose(border_ratio, 0.01, abs_tol=1e-12)
        and math.isclose(extreme_aspect_ratio, 1.5, abs_tol=1e-12)
    )
    if sampling_mode == FORMAL_SAMPLING_MODE and (
        normalized_splits != ("test",)
        or sample_size != FORMAL_SAMPLE_SIZE
        or seed != FORMAL_SEED
        or not formal_thresholds
    ):
        raise ValueError(
            "formal_uniform_test 固定要求：仅 test、sample_size=240、"
            "seed=20260729，且困难类型阈值保持默认值；"
            "其他配置请使用 diagnostic_stratified"
        )

    all_sources, manifest_hashes, preparation_payload = _load_formal_sources(
        data_root,
        preparation_report,
        ("train", "val", "test"),
    )
    boxes_by_image, detector_binding, detector_payload = _load_detector_boxes(
        detector_csv,
        detector_report,
        preparation_report,
        all_sources,
        manifest_hashes,
    )
    selected_splits = set(normalized_splits)
    sources = [
        source for source in all_sources if source.split in selected_splits
    ]
    candidates: list[Candidate] = []
    for source in sources:
        boxes = boxes_by_image.get(source.image.casefold(), ())
        difficulty, score, selected_box = classify_difficulty(
            boxes,
            low_confidence_threshold=low_confidence_threshold,
            small_area_ratio=small_area_ratio,
            border_ratio=border_ratio,
            extreme_aspect_ratio=extreme_aspect_ratio,
        )
        candidates.append(
            Candidate(
                source=source,
                boxes=boxes,
                difficulty_type=difficulty,
                difficulty_score=score,
                selected_box=selected_box,
            )
        )
    if sampling_mode == FORMAL_SAMPLING_MODE:
        selected = select_uniform_candidates(
            candidates,
            sample_size=sample_size,
            seed=seed,
        )
    else:
        selected = select_stratified_candidates(
            candidates,
            sample_size=sample_size,
            seed=seed,
            minimum_sample_size=minimum_sample_size,
        )

    preparation_sha256 = sha256_file(preparation_report)
    review_rows: list[dict[str, object]] = []
    copied_images = 0
    for candidate in selected:
        source = candidate.source
        source_path = (data_root / "frames" / source.image).resolve()
        try:
            source_path.relative_to((data_root / "frames").resolve())
        except ValueError as exc:
            raise ValueError(f"源图片路径超出 frames：{source.image}") from exc
        if not source_path.is_file():
            raise FileNotFoundError(f"找不到正式源图片：{source_path}")
        payload = source_path.read_bytes()
        actual_image_hash = hashlib.sha256(payload).hexdigest()
        if actual_image_hash != source.source_image_sha256:
            raise ValueError(f"正式源图片 SHA-256 与 manifest 不一致：{source.image}")
        image_width, image_height = _decode_image(payload, source.image)
        for box in candidate.boxes:
            if (
                box.image_width is not None
                and box.image_height is not None
                and (
                    box.image_width != image_width
                    or box.image_height != image_height
                )
            ):
                raise ValueError(f"检测框尺寸与源图片不一致：{source.image}")
        package_image = ""
        if copy_images:
            destination = output_dir / "images" / source.image
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_path, destination)
            if sha256_file(destination) != source.source_image_sha256:
                raise RuntimeError(f"标注包图片复制后 SHA-256 不一致：{source.image}")
            package_image = (Path("images") / source.image).as_posix()
            copied_images += 1
        selected_box = candidate.selected_box
        review_rows.append(
            {
                "review_id": _review_id(seed, source),
                "image": source.image,
                "package_image": package_image,
                "source_image_sha256": source.source_image_sha256,
                "split": source.split,
                "class_index": source.class_index,
                "class_name": source.class_name,
                "video_path": source.video_path,
                "sampling_mode": sampling_mode,
                "difficulty_type": candidate.difficulty_type,
                "difficulty_score": f"{candidate.difficulty_score:.8f}",
                "detector_person_count": sum(
                    box.valid for box in candidate.boxes
                ),
                "detector_invalid_count": sum(
                    not box.valid for box in candidate.boxes
                ),
                "detector_selected_confidence": (
                    f"{selected_box.confidence:.8f}"
                    if selected_box is not None
                    and selected_box.confidence is not None
                    else ""
                ),
                "detector_selected_area_ratio": (
                    f"{selected_box.area_ratio:.8f}"
                    if selected_box is not None
                    else ""
                ),
                "detector_selected_aspect_ratio": (
                    f"{selected_box.aspect_ratio:.8f}"
                    if selected_box is not None
                    else ""
                ),
                "detector_selected_touches_border": (
                    str(selected_box.touches_border(border_ratio)).lower()
                    if selected_box is not None
                    else ""
                ),
                "image_width": image_width,
                "image_height": image_height,
                "source_manifest_sha256": source.source_manifest_sha256,
                "preparation_report_sha256": preparation_sha256,
                **{
                    key: value
                    for key, value in detector_binding.items()
                    if key != "detector_coverage_gate_passed"
                },
            }
        )

    review_manifest = output_dir / "review_manifest.csv"
    _write_csv_atomic(review_manifest, REVIEW_FIELDS, review_rows)
    review_manifest_sha256 = sha256_file(review_manifest)
    blinded_rows = [
        {field: row[field] for field in BLINDED_REVIEW_FIELDS}
        for row in review_rows
    ]
    blinded_manifest = output_dir / "blinded_annotation_manifest.csv"
    _write_csv_atomic(
        blinded_manifest,
        BLINDED_REVIEW_FIELDS,
        blinded_rows,
    )
    blinded_manifest_sha256 = sha256_file(blinded_manifest)
    gt_template_rows = [
        {
            "review_id": row["review_id"],
            "image": row["image"],
            "source_image_sha256": row["source_image_sha256"],
            "review_manifest_sha256": review_manifest_sha256,
            "blinded_annotation_manifest_sha256": (
                blinded_manifest_sha256
            ),
            "annotation_state": "pending",
            "category": "",
            "x1": "",
            "y1": "",
            "x2": "",
            "y2": "",
            "image_width": row["image_width"],
            "image_height": row["image_height"],
            "coordinate_space": "pixel_xyxy",
            "annotator": "",
            "notes": "",
        }
        for row in review_rows
    ]
    gt_template = output_dir / "ground_truth_template.csv"
    _write_csv_atomic(gt_template, GT_TEMPLATE_FIELDS, gt_template_rows)

    selected_strata = Counter(
        (
            candidate.source.split,
            candidate.source.class_name,
            candidate.difficulty_type,
        )
        for candidate in selected
    )
    candidate_difficulties = Counter(
        candidate.difficulty_type for candidate in candidates
    )
    report = {
        "schema_version": REVIEW_SCHEMA,
        "formal_eligible": (
            sampling_mode == FORMAL_SAMPLING_MODE
            and len(review_rows) == FORMAL_SAMPLE_SIZE
            and preparation_payload.get("dataset", {}).get("formal_eligible")
            is True
        ),
        "review_ready": len(review_rows) >= 200,
        "artifact_integrity_verified": True,
        "detector_coverage_gate_passed": detector_binding[
            "detector_coverage_gate_passed"
        ],
        "created_at": utc_now(),
        "metrics_status": "not_computed_without_human_ground_truth",
        "note": (
            "本报告仅证明抽样与证据绑定，不代表人体框准确率；"
            "被测 detector 的覆盖门禁与证据完整性分别记录，覆盖门禁失败"
            "不会阻止固定 test 均匀样本产出正式失败指标。"
        ),
        "selection": {
            "sampling_mode": sampling_mode,
            "algorithm": (
                "stable-uniform-source-sha256-without-replacement-v1"
                if sampling_mode == FORMAL_SAMPLING_MODE
                else "stable-stratified-round-robin-sha256-v1"
            ),
            "seed": seed,
            "requested_images": sample_size,
            "selected_images": len(review_rows),
            "minimum_formal_images": 200,
            "splits": list(normalized_splits),
            "candidate_population": len(candidates),
            "inclusion_probability": sample_size / len(candidates),
            "outcome_independent": sampling_mode == FORMAL_SAMPLING_MODE,
            "strata_dimensions": (
                []
                if sampling_mode == FORMAL_SAMPLING_MODE
                else ["split", "class_name", "difficulty_type"]
            ),
            "thresholds": {
                "low_confidence": low_confidence_threshold,
                "small_area_ratio": small_area_ratio,
                "border_ratio": border_ratio,
                "extreme_aspect_ratio": extreme_aspect_ratio,
            },
            "candidate_difficulty_counts": dict(
                sorted(candidate_difficulties.items())
            ),
            "selected_strata": [
                {
                    "split": key[0],
                    "class_name": key[1],
                    "difficulty_type": key[2],
                    "images": count,
                }
                for key, count in sorted(selected_strata.items())
            ],
        },
        "source": {
            "data_root": _reference_path(data_root, output_dir),
            "preparation_report": {
                "path": _reference_path(preparation_report, output_dir),
                "sha256": preparation_sha256,
                "schema_version": PREPARATION_SCHEMA,
            },
            "manifests": {
                split: {
                    "path": _reference_path(
                        data_root / f"{split}_manifest.csv",
                        output_dir,
                    ),
                    "sha256": manifest_hashes[split],
                }
                for split in normalized_splits
            },
        },
        "detector": {
            **detector_binding,
            "csv_path": _reference_path(detector_csv, output_dir),
            "report_path": _reference_path(detector_report, output_dir),
            "report_declared_formal_eligible": detector_payload.get(
                "formal_eligible"
            )
            is True,
            "coverage": detector_payload.get("coverage"),
        },
        "outputs": {
            "review_manifest": {
                "path": review_manifest.name,
                "sha256": review_manifest_sha256,
                "rows": len(review_rows),
            },
            "blinded_annotation_manifest": {
                "path": blinded_manifest.name,
                "sha256": blinded_manifest_sha256,
                "rows": len(blinded_rows),
                "excluded_fields": [
                    "difficulty_type",
                    "detector_person_count",
                    "detector_selected_confidence",
                    "detector_selected_area_ratio",
                    "detector_selected_aspect_ratio",
                ],
            },
            "ground_truth_template": {
                "path": gt_template.name,
                "sha256": sha256_file(gt_template),
                "rows": len(gt_template_rows),
            },
            "copied_images": copied_images,
        },
    }
    _write_json_atomic(output_dir / "review_report.json", report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "从正式 OF-Syn test manifest 固定均匀抽取人体框人工复核包；"
            "本命令不会生成准确率。"
        )
    )
    parser.add_argument("--data-root", type=Path, default=Path("data/omnifall"))
    parser.add_argument(
        "--detector-csv",
        type=Path,
        default=Path("data/omnifall/person_detections.csv"),
    )
    parser.add_argument(
        "--detector-report",
        type=Path,
        default=Path("data/omnifall/person_detections.report.json"),
    )
    parser.add_argument(
        "--preparation-report",
        type=Path,
        default=Path("data/omnifall/preparation_report.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evidence/bbox/review_set"),
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "val", "test"),
        default=("test",),
    )
    parser.add_argument(
        "--sampling-mode",
        choices=(FORMAL_SAMPLING_MODE, DIAGNOSTIC_SAMPLING_MODE),
        default=FORMAL_SAMPLING_MODE,
        help=(
            "formal_uniform_test 固定对 test 做 outcome-independent 均匀抽样；"
            "diagnostic_stratified 仅用于诊断，永不具备正式资格"
        ),
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=FORMAL_SAMPLE_SIZE,
        help="复核图片数，正式复核不得少于 200",
    )
    parser.add_argument("--seed", type=int, default=FORMAL_SEED)
    parser.add_argument(
        "--no-copy-images",
        action="store_true",
        help="只生成清单，不把图片复制到标注包；源图片仍会逐张校验",
    )
    parser.add_argument("--low-confidence-threshold", type=float, default=0.5)
    parser.add_argument("--small-area-ratio", type=float, default=0.10)
    parser.add_argument("--border-ratio", type=float, default=0.01)
    parser.add_argument("--extreme-aspect-ratio", type=float, default=1.5)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = build_bbox_review_set(
        data_root=args.data_root,
        detector_csv=args.detector_csv,
        detector_report=args.detector_report,
        preparation_report=args.preparation_report,
        output_dir=args.output_dir,
        splits=args.splits,
        sample_size=args.sample_size,
        seed=args.seed,
        sampling_mode=args.sampling_mode,
        copy_images=not args.no_copy_images,
        low_confidence_threshold=args.low_confidence_threshold,
        small_area_ratio=args.small_area_ratio,
        border_ratio=args.border_ratio,
        extreme_aspect_ratio=args.extreme_aspect_ratio,
    )
    print(
        "人工 bbox 待标注包已生成："
        f"images={report['selection']['selected_images']}，"
        f"formal_eligible={report['formal_eligible']}，"
        "准确率尚未计算。"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
