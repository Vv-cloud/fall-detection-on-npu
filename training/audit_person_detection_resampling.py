"""审计 train/val 零检出样本在同一标注片段内重选帧的可行性。

本工具只产生诊断 JSON，不保存候选帧，也不修改正式图片、manifest 或
preparation report。候选结果不能直接作为正式数据源，后续若要采用，必须由
独立的数据派生流程重新生成并校验全部证据。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Protocol, Sequence

import cv2
import numpy as np

from evaluation.classifier_accuracy import normalize_manifest_image_path
from training.generate_person_detections import sha256_file, utc_now
from training.image_artifacts import encode_jpeg_bytes
from training.omnifall_archive import (
    OFFICIAL_ARCHIVE_SHA256,
    OFFICIAL_ARCHIVE_SIZE_BYTES,
    logical_video_path,
    normalize_expected_video_path,
    open_concatenated_tar,
)
from training.prepare_omnifall import (
    load_split_paths,
    resize_for_storage,
)


AUDIT_SCHEMA = "phasefall-person-resampling-audit-v1"
BOUNDARY = "diagnostic_not_formal_source"
BASELINE_THRESHOLD = 0.25
DEFAULT_CANDIDATE_RATIOS = tuple(index / 20.0 for index in range(1, 20))
SHA256_CHARS = frozenset("0123456789abcdef")
DYNAMIC_SOURCE_LABELS = frozenset({1, 3, 5, 7, 10, 12, 15})
DYNAMIC_CANDIDATE_RATIO_RANGE = (0.35, 0.85)
MAX_DYNAMIC_TIMESTAMP_DRIFT_S = 0.75
SEEK_TOLERANCE_FRAMES = 1.1
MIN_RAW_CANDIDATE_AREA_RATIO = 0.01
MAX_RAW_CANDIDATE_AREA_RATIO = 0.90
MIN_VALID_KEYPOINTS = 3
KEYPOINT_CONFIDENCE_THRESHOLD = 0.25
EDGE_TOLERANCE_PX = 1.0


class DetectionLike(Protocol):
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    keypoints: Sequence[Any]


class DetectorLike(Protocol):
    model_sha256: str
    confidence_threshold: float
    nms_iou_threshold: float
    model_path: Path
    include_keypoints: bool
    runtime_metadata: dict[str, Any]

    def detect(self, frame_bgr: np.ndarray) -> Sequence[DetectionLike]:
        ...


def _portable_path(path: Path) -> str:
    """优先记录项目相对路径；项目外输入只记录文件名。"""

    resolved = path.resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return resolved.name


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in SHA256_CHARS for character in value.casefold())
    )


def _expected_sha256(value: object, label: str) -> str:
    if not _is_sha256(value):
        raise ValueError(f"{label} 必须是 64 位 SHA-256")
    return str(value).casefold()


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"找不到{label}：{path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label}不是有效 UTF-8 JSON：{path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label}根节点必须是 JSON object")
    return payload


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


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
            "job": "audit_person_detection_resampling",
            "status": status,
            "pid": os.getpid(),
            "started_at": started_at,
            "updated_at": utc_now(),
            **details,
        },
    )


def _resolve_reference(
    owner_path: Path,
    value: object,
    label: str,
) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label}路径不能为空")
    candidate = Path(value.strip())
    if not candidate.is_absolute():
        candidate = owner_path.parent / candidate
    return candidate.resolve()


def _positive_finite(value: object, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label}必须是有限正数")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}必须是有限正数") from exc
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{label}必须是有限正数")
    return number


def _candidate_ratios(values: Sequence[float]) -> tuple[float, ...]:
    normalized: set[float] = set()
    for value in values:
        if isinstance(value, bool):
            raise ValueError("候选比例必须是 (0, 1) 内的有限数")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("候选比例必须是 (0, 1) 内的有限数") from exc
        if not math.isfinite(number) or not 0.0 < number < 1.0:
            raise ValueError("候选比例必须是 (0, 1) 内的有限数")
        normalized.add(round(number, 10))
    if not normalized:
        raise ValueError("至少需要一个候选比例")
    return tuple(sorted(normalized))


def _validate_baseline(
    baseline_report_path: Path,
    expected_baseline_report_sha256: str,
    model_path: Path,
    provider: str,
) -> tuple[dict[str, Any], str, str, float, int]:
    expected_report_hash = _expected_sha256(
        expected_baseline_report_sha256,
        "基线检测报告期望 SHA-256",
    )
    actual_report_hash = sha256_file(baseline_report_path)
    if actual_report_hash != expected_report_hash:
        raise ValueError(
            "基线检测报告 SHA-256 不一致："
            f"实际 {actual_report_hash}，期望 {expected_report_hash}"
        )
    baseline = _load_json_object(baseline_report_path, "基线检测报告")
    if baseline.get("schema_version") != "phasefall-person-detection-v1":
        raise ValueError("基线检测报告 schema_version 不受支持")

    model = baseline.get("model")
    configuration = baseline.get("configuration")
    if not isinstance(model, dict) or not isinstance(configuration, dict):
        raise ValueError("基线检测报告缺少 model 或 configuration")
    actual_model_hash = sha256_file(model_path)
    expected_model_hash = _expected_sha256(
        model.get("sha256"),
        "基线模型 SHA-256",
    )
    if actual_model_hash != expected_model_hash:
        raise ValueError("模型 SHA-256 与基线检测报告不一致")
    reported_size = model.get("size_bytes")
    if reported_size is not None and reported_size != model_path.stat().st_size:
        raise ValueError("模型文件大小与基线检测报告不一致")

    threshold = _positive_finite(
        configuration.get("confidence_threshold"),
        "基线人体检测阈值",
    )
    if not math.isclose(threshold, BASELINE_THRESHOLD, abs_tol=1e-12):
        raise ValueError(
            f"重选帧审计只接受原始 {BASELINE_THRESHOLD:.2f} 人体检测阈值"
        )
    nms_iou_threshold = _positive_finite(
        configuration.get("nms_iou_threshold"),
        "基线 NMS IoU 阈值",
    )
    if nms_iou_threshold >= 1.0:
        raise ValueError("基线 NMS IoU 阈值必须小于 1")
    if (
        not isinstance(provider, str)
        or not provider.strip()
        or configuration.get("provider") != provider
    ):
        raise ValueError("基线 configuration.provider 与 CLI Provider 不一致")
    input_size = configuration.get("input_size")
    if (
        isinstance(input_size, bool)
        or not isinstance(input_size, int)
        or input_size != 640
    ):
        raise ValueError("基线 configuration.input_size 必须是固定值 640")
    selection = configuration.get("selection")
    if (
        not isinstance(selection, dict)
        or selection.get("splits") != ["train", "val", "test"]
        or selection.get("sample_per_class") is not None
        or selection.get("limit") is not None
    ):
        raise ValueError(
            "基线检测必须是 train/val/test 全量运行，"
            "sample_per_class 与 limit 必须为 null"
        )
    return (
        baseline,
        actual_report_hash,
        actual_model_hash,
        nms_iou_threshold,
        input_size,
    )


def _validate_preparation(
    *,
    data_root: Path,
    baseline_report_path: Path,
    baseline: dict[str, Any],
) -> tuple[
    Path,
    str,
    dict[str, Any],
    Path,
    str,
    int,
    dict[str, dict[str, Any]],
]:
    reference = baseline.get("source_preparation_report")
    if not isinstance(reference, dict):
        raise ValueError("基线检测报告缺少 source_preparation_report")
    preparation_path = _resolve_reference(
        baseline_report_path,
        reference.get("path"),
        "数据准备报告",
    )
    expected_hash = _expected_sha256(
        reference.get("sha256"),
        "数据准备报告 SHA-256",
    )
    actual_hash = sha256_file(preparation_path)
    if actual_hash != expected_hash:
        raise ValueError("数据准备报告 SHA-256 与基线检测报告不一致")
    preparation = _load_json_object(preparation_path, "数据准备报告")
    schema_version = preparation.get("schema_version")
    if (
        schema_version != "phasefall-omnifall-preparation-v1"
        or reference.get("schema_version") != schema_version
    ):
        raise ValueError("数据准备报告 schema_version 与基线检测报告不一致")
    dataset = preparation.get("dataset")
    configuration = preparation.get("configuration")
    if not isinstance(dataset, dict) or not isinstance(configuration, dict):
        raise ValueError("数据准备报告缺少 dataset 或 configuration")
    if dataset.get("formal_eligible") is not True:
        raise ValueError("数据准备报告未通过正式数据门禁")
    jpeg_quality = configuration.get("jpeg_quality")
    if (
        isinstance(jpeg_quality, bool)
        or not isinstance(jpeg_quality, int)
        or not 0 <= jpeg_quality <= 100
    ):
        raise ValueError("数据准备报告 JPEG 质量无效")

    metadata = dataset.get("metadata")
    if not isinstance(metadata, list):
        raise ValueError("数据准备报告缺少 metadata 证据")
    metadata_by_path = {
        str(item.get("path", "")).replace("\\", "/").casefold(): item
        for item in metadata
        if isinstance(item, dict)
        and isinstance(item.get("path"), str)
    }
    required_metadata = {
        "labels/of-syn.csv",
        "splits/syn/random/train.csv",
        "splits/syn/random/val.csv",
        "splits/syn/random/test.csv",
    }
    if set(metadata_by_path) != required_metadata:
        raise ValueError("数据准备报告 metadata 证据集合不完整或含意外文件")
    label_items = [
        metadata_by_path["labels/of-syn.csv"]
    ]
    if len(label_items) != 1:
        raise ValueError("数据准备报告无法唯一定位 labels/of-syn.csv")
    labels_path = (data_root / "labels/of-syn.csv").resolve()
    labels_expected_hash = _expected_sha256(
        label_items[0].get("sha256"),
        "labels/of-syn.csv SHA-256",
    )
    labels_actual_hash = sha256_file(labels_path)
    if labels_actual_hash != labels_expected_hash:
        raise ValueError("labels/of-syn.csv SHA-256 与数据准备报告不一致")
    return (
        preparation_path,
        actual_hash,
        preparation,
        labels_path,
        labels_actual_hash,
        jpeg_quality,
        metadata_by_path,
    )


def _load_official_split_sets(
    *,
    data_root: Path,
    metadata_by_path: dict[str, dict[str, Any]],
) -> tuple[dict[str, set[str]], dict[str, dict[str, Any]]]:
    split_sets: dict[str, set[str]] = {}
    evidence: dict[str, dict[str, Any]] = {}
    for split in ("train", "val", "test"):
        relative = f"splits/syn/random/{split}.csv"
        path = (data_root / relative).resolve()
        item = metadata_by_path.get(relative)
        if item is None:
            raise ValueError(f"数据准备报告缺少 {relative} 哈希证据")
        expected_hash = _expected_sha256(
            item.get("sha256"),
            f"{relative} SHA-256",
        )
        actual_hash = sha256_file(path)
        if actual_hash != expected_hash:
            raise ValueError(f"{relative} SHA-256 与数据准备报告不一致")
        split_sets[split] = load_split_paths(path)
        evidence[split] = {
            "path": _portable_path(path),
            "sha256": actual_hash,
            "video_paths": len(split_sets[split]),
            "sha256_verified": True,
        }
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = split_sets[left] & split_sets[right]
        if overlap:
            raise ValueError(
                f"官方 split CSV 存在 {left}/{right} 视频重叠："
                f"{sorted(overlap)[:5]}"
            )
    return split_sets, evidence


def _load_source_rows(
    *,
    baseline_report_path: Path,
    baseline: dict[str, Any],
    preparation: dict[str, Any],
    official_split_sets: dict[str, set[str]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    source_manifests = baseline.get("source_manifests")
    preparation_splits = preparation.get("splits")
    if (
        not isinstance(source_manifests, dict)
        or set(source_manifests) != {"train", "val", "test"}
        or not isinstance(preparation_splits, dict)
    ):
        raise ValueError("基线报告必须包含完整 train/val/test source_manifests")

    rows_by_image: dict[str, dict[str, Any]] = {}
    manifest_evidence: dict[str, dict[str, Any]] = {}
    required_fields = {
        "image",
        "image_sha256",
        "class_name",
        "source_label",
        "video_path",
        "timestamp_s",
    }
    for split in ("train", "val", "test"):
        evidence = source_manifests.get(split)
        summary = preparation_splits.get(split)
        if not isinstance(evidence, dict) or not isinstance(summary, dict):
            raise ValueError(f"{split} manifest 证据结构无效")
        manifest_path = _resolve_reference(
            baseline_report_path,
            evidence.get("path"),
            f"{split} manifest",
        )
        expected_hash = _expected_sha256(
            evidence.get("sha256"),
            f"{split} manifest SHA-256",
        )
        actual_hash = sha256_file(manifest_path)
        if actual_hash != expected_hash:
            raise ValueError(f"{split} manifest SHA-256 与基线检测报告不一致")
        if (
            Path(str(summary.get("manifest", ""))).name != manifest_path.name
            or summary.get("manifest_sha256") != actual_hash
        ):
            raise ValueError(f"{split} manifest 与数据准备报告不一致")

        with manifest_path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as handle:
            reader = csv.DictReader(handle)
            if not required_fields <= set(reader.fieldnames or ()):
                raise ValueError(
                    f"{split} manifest 缺少重选帧审计字段："
                    f"{sorted(required_fields - set(reader.fieldnames or ()))}"
                )
            rows = list(reader)
        if (
            isinstance(evidence.get("samples"), bool)
            or evidence.get("samples") != len(rows)
            or summary.get("written_samples") != len(rows)
            or summary.get("selected_segments") != len(rows)
            or summary.get("failures") != 0
        ):
            raise ValueError(f"{split} manifest 样本数或抽帧失败数不一致")

        for line_number, raw_row in enumerate(rows, start=2):
            image = normalize_manifest_image_path(raw_row.get("image"))
            key = image.casefold()
            if key in rows_by_image:
                raise ValueError(f"跨划分 manifest 图片重复：{image}")
            image_hash = _expected_sha256(
                raw_row.get("image_sha256"),
                f"{split} manifest 第 {line_number} 行图片 SHA-256",
            )
            try:
                source_label = int(str(raw_row.get("source_label", "")).strip())
                timestamp_s = float(str(raw_row.get("timestamp_s", "")).strip())
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{split} manifest 第 {line_number} 行来源字段无效"
                ) from exc
            if not math.isfinite(timestamp_s) or timestamp_s < 0.0:
                raise ValueError(
                    f"{split} manifest 第 {line_number} 行 timestamp_s 无效"
                )
            video_path = normalize_expected_video_path(
                str(raw_row.get("video_path", ""))
            )
            if video_path not in official_split_sets[split]:
                actual_splits = [
                    name
                    for name, paths in official_split_sets.items()
                    if video_path in paths
                ]
                raise ValueError(
                    f"{split} manifest 第 {line_number} 行 video_path "
                    f"不属于官方 {split} split：{video_path}，"
                    f"实际归属 {actual_splits}"
                )
            rows_by_image[key] = {
                "image": image,
                "split": split,
                "class_name": str(raw_row.get("class_name", "")).strip(),
                "image_sha256": image_hash,
                "source_label": source_label,
                "video_path": video_path,
                "timestamp_s": timestamp_s,
            }
        manifest_evidence[split] = {
            "path": _portable_path(manifest_path),
            "sha256": actual_hash,
            "samples": len(rows),
            "verified_against_baseline_and_preparation": True,
        }
    return rows_by_image, manifest_evidence


def _zero_source_rows(
    *,
    data_root: Path,
    baseline: dict[str, Any],
    rows_by_image: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    coverage = baseline.get("coverage")
    if not isinstance(coverage, dict):
        raise ValueError("基线检测报告缺少 coverage")
    count_fields = (
        "expected_images",
        "attempted_images",
        "succeeded_images",
        "failed_images",
        "missing_checkpoint_images",
        "zero_person_images",
        "images_with_detections",
        "rows",
    )
    if not all(
        isinstance(coverage.get(field), int)
        and not isinstance(coverage.get(field), bool)
        and coverage[field] >= 0
        for field in count_fields
    ):
        raise ValueError("基线 coverage 数量字段必须是非负整数")
    examples = coverage.get("zero_person_examples")
    reported_count = coverage.get("zero_person_images")
    if (
        not isinstance(examples, list)
        or isinstance(reported_count, bool)
        or not isinstance(reported_count, int)
        or reported_count <= 0
        or reported_count != len(examples)
    ):
        raise ValueError(
            "zero_person_examples 必须完整覆盖 zero_person_images，禁止审计截断列表"
        )

    frames_root = (data_root / "frames").resolve()
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for value in examples:
        image = normalize_manifest_image_path(value)
        key = image.casefold()
        if key in seen:
            raise ValueError(f"zero_person_examples 图片重复：{image}")
        seen.add(key)
        metadata = rows_by_image.get(key)
        if metadata is None:
            raise ValueError(f"零检出图片不在 source_manifests：{image}")
        if metadata["split"] == "test":
            raise ValueError(
                f"拒绝使用 test 零检出样本参与候选选择：{image}"
            )
        if metadata["split"] not in {"train", "val"}:
            raise ValueError(f"零检出图片划分无效：{image}")
        image_path = (frames_root / image).resolve()
        if frames_root not in image_path.parents or not image_path.is_file():
            raise FileNotFoundError(f"找不到零检出原图：{image_path}")
        actual_hash = sha256_file(image_path)
        if actual_hash != metadata["image_sha256"]:
            raise ValueError(f"零检出原图 SHA-256 与 manifest 不一致：{image}")
        payload = image_path.read_bytes()
        decoded = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            raise ValueError(f"OpenCV 无法解码零检出原图：{image}")
        selected.append(
            {
                **metadata,
                "image_path": _portable_path(image_path),
                "image_width": int(decoded.shape[1]),
                "image_height": int(decoded.shape[0]),
                "image_sha256_verified": True,
            }
        )
    return sorted(selected, key=lambda item: item["image"])


def _validate_full_checkpoint(
    *,
    baseline_report_path: Path,
    baseline: dict[str, Any],
    rows_by_image: dict[str, dict[str, Any]],
    zero_rows: Sequence[dict[str, Any]],
    manifest_evidence: dict[str, dict[str, Any]],
    model_sha256: str,
    nms_iou_threshold: float,
    input_size: int,
    provider: str,
) -> tuple[Path, dict[str, Any], dict[str, dict[str, Any]]]:
    checkpoint = baseline.get("checkpoint")
    if not isinstance(checkpoint, dict):
        raise ValueError("基线检测报告缺少 checkpoint 证据")
    checkpoint_path = _resolve_reference(
        baseline_report_path,
        checkpoint.get("path"),
        "人体检测 checkpoint",
    )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"找不到人体检测 checkpoint：{_portable_path(checkpoint_path)}"
        )
    expected_hash = _expected_sha256(
        checkpoint.get("sha256"),
        "人体检测 checkpoint SHA-256",
    )
    actual_hash = sha256_file(checkpoint_path)
    if actual_hash != expected_hash:
        raise ValueError("人体检测 checkpoint SHA-256 与基线报告不一致")

    latest: dict[str, dict[str, Any]] = {}
    image_record_count = 0
    with checkpoint_path.open("r", encoding="utf-8") as handle:
        first_line = handle.readline()
        if not first_line.strip():
            raise ValueError("人体检测 checkpoint 缺少 header")
        try:
            header = json.loads(first_line)
        except json.JSONDecodeError as exc:
            raise ValueError("人体检测 checkpoint header 不是有效 JSON") from exc
        if (
            not isinstance(header, dict)
            or header.get("schema_version")
            != "phasefall-person-detection-checkpoint-v1"
            or header.get("kind") != "header"
        ):
            raise ValueError("人体检测 checkpoint header 结构无效")
        identity = header.get("identity")
        selected_images = [
            item["image"] for item in rows_by_image.values()
        ]
        selection_hash = hashlib.sha256(
            ("\n".join(selected_images) + "\n").encode("utf-8")
        ).hexdigest()
        expected_source_manifests = {
            split: {
                "samples": evidence["samples"],
                "sha256": evidence["sha256"],
            }
            for split, evidence in manifest_evidence.items()
        }
        if (
            not isinstance(identity, dict)
            or identity.get("model_sha256") != model_sha256
            or identity.get("confidence_threshold") != BASELINE_THRESHOLD
            or identity.get("nms_iou_threshold") != nms_iou_threshold
            or identity.get("input_size") != input_size
            or identity.get("provider") != provider
            or identity.get("splits") != ["train", "val", "test"]
            or identity.get("selected_images") != len(selected_images)
            or identity.get("selected_images_sha256") != selection_hash
            or identity.get("source_manifests")
            != expected_source_manifests
        ):
            raise ValueError("人体检测 checkpoint header identity 与全量基线不一致")

        for line_number, line in enumerate(handle, start=2):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"人体检测 checkpoint 第 {line_number} 行不是有效 JSON"
                ) from exc
            if (
                not isinstance(item, dict)
                or item.get("kind") != "image"
                or not isinstance(item.get("image"), str)
            ):
                raise ValueError(
                    f"人体检测 checkpoint 第 {line_number} 行结构无效"
                )
            raw_image = item["image"]
            image = normalize_manifest_image_path(raw_image)
            key = image.casefold()
            source = rows_by_image.get(key)
            if source is None:
                raise ValueError(
                    f"人体检测 checkpoint 含意外图片：{image}"
                )
            if raw_image != image or raw_image != source["image"]:
                raise ValueError(
                    "人体检测 checkpoint image 必须与 manifest canonical "
                    f"路径逐字符一致：{raw_image!r}"
                )
            if (
                str(item.get("source_image_sha256", "")).casefold()
                != source["image_sha256"]
            ):
                raise ValueError(
                    f"人体检测 checkpoint 源图 SHA-256 不一致：{image}"
                )
            if "error" not in item:
                raise ValueError(
                    f"人体检测 checkpoint 缺少 error 字段：{image}"
                )
            if item["error"] is not None and (
                not isinstance(item["error"], str) or not item["error"]
            ):
                raise ValueError(
                    f"人体检测 checkpoint error 字段无效：{image}"
                )
            detections = item.get("detections")
            if not isinstance(detections, list) or any(
                not isinstance(detection, dict)
                for detection in detections
            ):
                raise ValueError(
                    f"人体检测 checkpoint detections 结构无效：{image}"
                )
            latest[key] = item
            image_record_count += 1
    if set(latest) != set(rows_by_image):
        missing = sorted(set(rows_by_image) - set(latest))
        unexpected = sorted(set(latest) - set(rows_by_image))
        raise ValueError(
            "人体检测 checkpoint 全量覆盖集合不一致："
            f"缺少 {missing[:5]}，意外 {unexpected[:5]}"
        )
    validated_latest: dict[str, dict[str, Any]] = {}
    for key, item in latest.items():
        source = rows_by_image[key]
        if item["error"] is not None:
            raise ValueError(
                f"人体检测 checkpoint latest 记录仍失败：{source['image']}"
            )
        width = item.get("image_width")
        height = item.get("image_height")
        if (
            isinstance(width, bool)
            or not isinstance(width, int)
            or width <= 0
            or isinstance(height, bool)
            or not isinstance(height, int)
            or height <= 0
        ):
            raise ValueError(
                "人体检测 checkpoint latest 成功记录尺寸无效："
                f"{source['image']}"
            )
        normalized_detections: list[dict[str, float]] = []
        for detection_index, detection in enumerate(item["detections"]):
            required = {"x1", "y1", "x2", "y2", "confidence"}
            if not required <= set(detection):
                raise ValueError(
                    "人体检测 checkpoint detection 缺少字段："
                    f"{source['image']}#{detection_index}"
                )
            values: dict[str, float] = {}
            for field in required:
                value = detection[field]
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                ):
                    raise ValueError(
                        "人体检测 checkpoint detection 数值无效："
                        f"{source['image']}#{detection_index}/{field}"
                    )
                values[field] = float(value)
            if (
                values["x1"] < 0.0
                or values["y1"] < 0.0
                or values["x2"] > width
                or values["y2"] > height
                or values["x2"] <= values["x1"]
                or values["y2"] <= values["y1"]
            ):
                raise ValueError(
                    "人体检测 checkpoint detection 越界或退化："
                    f"{source['image']}#{detection_index}"
                )
            if not BASELINE_THRESHOLD <= values["confidence"] <= 1.0:
                raise ValueError(
                    "人体检测 checkpoint detection 置信度越界："
                    f"{source['image']}#{detection_index}"
                )
            normalized_detections.append(values)
        validated_latest[key] = {
            "image": source["image"],
            "image_width": width,
            "image_height": height,
            "detections": normalized_detections,
        }
    actual_zero = {
        key
        for key, item in validated_latest.items()
        if item["detections"] == []
    }
    expected_zero = {item["image"].casefold() for item in zero_rows}
    if actual_zero != expected_zero:
        raise ValueError("人体检测 checkpoint 零检出集合与基线报告不一致")
    return checkpoint_path, {
        "path": _portable_path(checkpoint_path),
        "sha256": actual_hash,
        "header_identity_verified": True,
        "latest_images": len(latest),
        "image_records": image_record_count,
        "duplicate_or_resumed_records": image_record_count - len(latest),
        "zero_person_images": len(actual_zero),
        "full_checkpoint_verified": True,
    }, validated_latest


def _validate_full_baseline_output(
    *,
    baseline_report_path: Path,
    baseline: dict[str, Any],
    rows_by_image: dict[str, dict[str, Any]],
    zero_rows: Sequence[dict[str, Any]],
    model_sha256: str,
    checkpoint_results: dict[str, dict[str, Any]],
) -> tuple[Path, dict[str, Any]]:
    total_images = len(rows_by_image)
    coverage = baseline.get("coverage")
    if not isinstance(coverage, dict):
        raise ValueError("基线检测报告缺少 coverage")
    required_equal_total = (
        "expected_images",
        "attempted_images",
        "succeeded_images",
    )
    if any(coverage.get(field) != total_images for field in required_equal_total):
        raise ValueError(
            "基线检测 expected/attempted/succeeded 必须等于三份 manifest 总样本数"
        )
    if (
        coverage.get("failed_images") != 0
        or coverage.get("missing_checkpoint_images") != 0
        or coverage.get("failed_examples") != []
    ):
        raise ValueError("基线检测存在失败图片或缺失 checkpoint 结果")
    zero_keys = {item["image"].casefold() for item in zero_rows}
    if coverage.get("zero_person_images") != len(zero_keys):
        raise ValueError("基线 coverage 零检出数量不一致")
    if zero_keys and baseline.get("formal_eligible") is not False:
        raise ValueError("含零检出的基线报告 formal_eligible 必须为 false")

    output = baseline.get("output_manifest")
    if not isinstance(output, dict):
        raise ValueError("基线检测报告缺少 output_manifest")
    for field in ("row_count", "images_with_detections"):
        if (
            not isinstance(output.get(field), int)
            or isinstance(output.get(field), bool)
            or output[field] < 0
        ):
            raise ValueError(f"output_manifest.{field} 必须是非负整数")
    output_path = _resolve_reference(
        baseline_report_path,
        output.get("path"),
        "人体检测输出 CSV",
    )
    expected_hash = _expected_sha256(
        output.get("sha256"),
        "人体检测输出 CSV SHA-256",
    )
    actual_hash = sha256_file(output_path)
    if actual_hash != expected_hash:
        raise ValueError("人体检测输出 CSV SHA-256 与基线报告不一致")

    required_fields = {
        "image",
        "source_image_sha256",
        "model_sha256",
        "x1",
        "y1",
        "x2",
        "y2",
        "image_width",
        "image_height",
        "confidence",
        "track_id",
        "category",
        "coordinate_space",
    }
    detected_keys: set[str] = set()
    csv_boxes: dict[str, list[dict[str, Any]]] = {}
    row_count = 0
    with output_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not required_fields <= set(reader.fieldnames or ()):
            raise ValueError("人体检测输出 CSV 缺少来源完整性字段")
        for line_number, row in enumerate(reader, start=2):
            raw_image = row.get("image")
            image = normalize_manifest_image_path(raw_image)
            key = image.casefold()
            source = rows_by_image.get(key)
            if source is None:
                raise ValueError(
                    f"人体检测输出 CSV 第 {line_number} 行含意外图片：{image}"
                )
            if raw_image != image or raw_image != source["image"]:
                raise ValueError(
                    "人体检测输出 CSV image 与 manifest canonical 路径不一致："
                    f"第 {line_number} 行"
                )
            if key in zero_keys:
                raise ValueError(f"零检出图片不应出现在人体检测输出 CSV：{image}")
            if (
                str(row.get("source_image_sha256", "")).casefold()
                != source["image_sha256"]
            ):
                raise ValueError(
                    f"人体检测输出 CSV 第 {line_number} 行源图 SHA-256 不一致"
                )
            if str(row.get("model_sha256", "")).casefold() != model_sha256:
                raise ValueError(
                    f"人体检测输出 CSV 第 {line_number} 行模型 SHA-256 不一致"
                )
            if (
                row.get("category") != "person"
                or row.get("coordinate_space") != "pixel_xyxy"
            ):
                raise ValueError(
                    f"人体检测输出 CSV 第 {line_number} 行检测语义无效"
                )
            try:
                values = {
                    field: float(str(row.get(field, "")).strip())
                    for field in ("x1", "y1", "x2", "y2", "confidence")
                }
                width = int(str(row.get("image_width", "")).strip())
                height = int(str(row.get("image_height", "")).strip())
                track_id = int(str(row.get("track_id", "")).strip())
            except ValueError as exc:
                raise ValueError(
                    f"人体检测输出 CSV 第 {line_number} 行框字段无效"
                ) from exc
            if (
                not all(math.isfinite(value) for value in values.values())
                or width <= 0
                or height <= 0
                or track_id < 0
                or values["x1"] < 0.0
                or values["y1"] < 0.0
                or values["x2"] > width
                or values["y2"] > height
                or values["x2"] <= values["x1"]
                or values["y2"] <= values["y1"]
                or not BASELINE_THRESHOLD <= values["confidence"] <= 1.0
            ):
                raise ValueError(
                    f"人体检测输出 CSV 第 {line_number} 行框越界或退化"
                )
            csv_boxes.setdefault(key, []).append(
                {
                    **values,
                    "image_width": width,
                    "image_height": height,
                    "track_id": track_id,
                }
            )
            detected_keys.add(key)
            row_count += 1
    expected_detected = set(rows_by_image) - zero_keys
    if detected_keys != expected_detected:
        missing = sorted(expected_detected - detected_keys)
        unexpected = sorted(detected_keys - expected_detected)
        raise ValueError(
            "人体检测输出 CSV 图片覆盖集合不完整："
            f"缺少 {missing[:5]}，意外 {unexpected[:5]}"
        )
    for key in sorted(expected_detected):
        checkpoint_item = checkpoint_results.get(key)
        if checkpoint_item is None:
            raise ValueError("checkpoint 与 CSV 图片集合不一致")
        rows = sorted(csv_boxes.get(key, []), key=lambda item: item["track_id"])
        detections = checkpoint_item["detections"]
        if (
            len(rows) != len(detections)
            or [item["track_id"] for item in rows] != list(range(len(rows)))
        ):
            raise ValueError(
                "人体检测输出 CSV 与 checkpoint 框数量或 track_id 不一致："
                f"{checkpoint_item['image']}"
            )
        for index, (row, detection) in enumerate(zip(rows, detections)):
            if (
                row["image_width"] != checkpoint_item["image_width"]
                or row["image_height"] != checkpoint_item["image_height"]
                or any(
                    not math.isclose(
                        row[field],
                        detection[field],
                        rel_tol=0.0,
                        abs_tol=1e-8,
                    )
                    for field in ("x1", "y1", "x2", "y2", "confidence")
                )
            ):
                raise ValueError(
                    "人体检测输出 CSV 与 checkpoint 逐框不一致："
                    f"{checkpoint_item['image']}#{index}"
                )
    if (
        output.get("row_count") != row_count
        or output.get("images_with_detections") != len(detected_keys)
        or coverage.get("rows") != row_count
        or coverage.get("images_with_detections") != len(detected_keys)
    ):
        raise ValueError("人体检测输出 CSV 行数或图片覆盖数与基线报告不一致")
    return output_path, {
        "path": _portable_path(output_path),
        "sha256": actual_hash,
        "row_count": row_count,
        "images_with_detections": len(detected_keys),
        "expected_images": total_images,
        "zero_person_images": len(zero_keys),
        "coverage_set_verified": True,
        "checkpoint_csv_boxes_verified": True,
    }


def _load_label_segments(
    labels_path: Path,
    relevant_keys: set[tuple[str, int]],
) -> dict[tuple[str, int], list[dict[str, Any]]]:
    segments: dict[tuple[str, int], list[dict[str, Any]]] = {}
    with labels_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"path", "label", "start", "end"}
        if not required <= set(reader.fieldnames or ()):
            raise ValueError("labels/of-syn.csv 缺少 path/label/start/end")
        for line_number, row in enumerate(reader, start=2):
            try:
                video_path = normalize_expected_video_path(str(row.get("path", "")))
                source_label = int(str(row.get("label", "")).strip())
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"labels/of-syn.csv 第 {line_number} 行定位字段无效"
                ) from exc
            key = (video_path, source_label)
            if key not in relevant_keys:
                # metadata 文件已经由 preparation report SHA-256 锁定；这里只需
                # 解析本次 12 个零检出样本相关的片段，避免无关的短/空片段阻断审计。
                continue
            try:
                start_s = float(str(row.get("start", "")).strip())
                end_s = float(str(row.get("end", "")).strip())
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"labels/of-syn.csv 第 {line_number} 行片段边界字段无效"
                ) from exc
            if (
                not math.isfinite(start_s)
                or not math.isfinite(end_s)
                or start_s < 0.0
                or end_s <= start_s
            ):
                raise ValueError(
                    f"labels/of-syn.csv 第 {line_number} 行片段边界无效"
                )
            segments.setdefault(key, []).append(
                {
                    "start_s": start_s,
                    "end_s": end_s,
                    "line_number": line_number,
                }
            )
    for values in segments.values():
        values.sort(
            key=lambda item: (
                item["start_s"],
                item["end_s"],
                item["line_number"],
            )
        )
    return segments


def _locate_segment(
    metadata: dict[str, Any],
    label_segments: dict[tuple[str, int], list[dict[str, Any]]],
) -> dict[str, Any]:
    matches = label_segments.get(
        (metadata["video_path"], metadata["source_label"]),
        [],
    )
    # manifest 时间戳保留 4 位小数，允许不超过 1 ms 的序列化误差。
    tolerance = 0.001
    containing = [
        item
        for item in matches
        if item["start_s"] - tolerance
        <= metadata["timestamp_s"]
        <= item["end_s"] + tolerance
    ]
    if len(containing) != 1:
        raise ValueError(
            "无法用 video_path + source_label + timestamp_s 唯一定位标注片段："
            f"{metadata['image']}，候选 {len(matches)}，命中 {len(containing)}"
        )
    selected = dict(containing[0])
    sample_ratio = (
        0.60 if metadata["source_label"] in DYNAMIC_SOURCE_LABELS else 0.50
    )
    expected_timestamp_s = (
        selected["start_s"]
        + (selected["end_s"] - selected["start_s"]) * sample_ratio
    )
    if not math.isclose(
        metadata["timestamp_s"],
        expected_timestamp_s,
        abs_tol=0.00011,
    ):
        raise ValueError(
            "manifest timestamp_s 不符合 prepare_omnifall.sample_time_s："
            f"{metadata['image']}，实际 {metadata['timestamp_s']:.6f}，"
            f"预期 {expected_timestamp_s:.6f}"
        )
    selected["expected_sample_ratio"] = sample_ratio
    selected["expected_sample_timestamp_s"] = expected_timestamp_s
    selected["dynamic_segment"] = (
        metadata["source_label"] in DYNAMIC_SOURCE_LABELS
    )
    return selected


def _validate_archive_and_selected_videos(
    *,
    data_root: Path,
    archive_path: Path,
    preparation: dict[str, Any],
    video_paths: set[str],
    require_official_archive: bool,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    dataset = preparation.get("dataset")
    archive_evidence = (
        dataset.get("archive") if isinstance(dataset, dict) else None
    )
    if not isinstance(archive_evidence, dict):
        raise ValueError("数据准备报告缺少 archive 证据")
    expected_hash = _expected_sha256(
        archive_evidence.get("sha256"),
        "OmniFall 归档 SHA-256",
    )
    expected_size = archive_evidence.get("size_bytes")
    if (
        isinstance(expected_size, bool)
        or not isinstance(expected_size, int)
        or expected_size <= 0
    ):
        raise ValueError("数据准备报告归档大小无效")
    if archive_path.stat().st_size != expected_size:
        raise ValueError("OmniFall 归档大小与数据准备报告不一致")
    actual_hash = sha256_file(archive_path)
    if actual_hash != expected_hash:
        raise ValueError("OmniFall 归档 SHA-256 与数据准备报告不一致")
    if require_official_archive and (
        expected_size != OFFICIAL_ARCHIVE_SIZE_BYTES
        or expected_hash != OFFICIAL_ARCHIVE_SHA256
        or archive_evidence.get("formal_eligible") is not True
        or archive_evidence.get("official_size_verified") is not True
        or archive_evidence.get("official_sha256_verified") is not True
    ):
        raise ValueError("正式重选帧审计必须使用已验证的官方 OmniFall 归档")

    member_by_video: dict[str, Any] = {}
    try:
        with open_concatenated_tar(archive_path) as archive:
            for member in archive:
                if not member.isfile():
                    continue
                logical = logical_video_path(member.name)
                if logical not in video_paths:
                    continue
                if logical in member_by_video:
                    raise ValueError(f"归档含重复目标视频成员：{logical}")
                member_by_video[logical] = member
            missing = sorted(video_paths - set(member_by_video))
            if missing:
                raise ValueError(f"归档缺少零检出目标视频：{missing[:5]}")

            videos_root = (data_root / "selected_videos").resolve()
            verified: dict[str, dict[str, Any]] = {}
            for logical in sorted(video_paths):
                member = member_by_video[logical]
                selected_path = (videos_root / f"{logical}.mp4").resolve()
                if (
                    videos_root not in selected_path.parents
                    or not selected_path.is_file()
                ):
                    raise FileNotFoundError(f"找不到入选视频：{selected_path}")
                if selected_path.stat().st_size != member.size:
                    raise ValueError(
                        f"入选视频大小与官方归档成员不一致：{logical}"
                    )
                source = archive.extractfile(member)
                if source is None:
                    raise RuntimeError(f"无法读取归档视频成员：{member.name}")
                archive_digest = hashlib.sha256()
                selected_digest = hashlib.sha256()
                with source, selected_path.open("rb") as selected_handle:
                    while True:
                        archive_chunk = source.read(1024 * 1024)
                        selected_chunk = selected_handle.read(1024 * 1024)
                        if archive_chunk != selected_chunk:
                            raise ValueError(
                                f"入选视频内容与官方归档成员不一致：{logical}"
                            )
                        if not archive_chunk:
                            break
                        archive_digest.update(archive_chunk)
                        selected_digest.update(selected_chunk)
                member_hash = archive_digest.hexdigest()
                if member_hash != selected_digest.hexdigest():
                    raise ValueError(f"入选视频成员哈希复算不一致：{logical}")
                verified[logical] = {
                    "path": _portable_path(selected_path),
                    "_resolved_path": str(selected_path),
                    "size_bytes": member.size,
                    "sha256": member_hash,
                    "archive_member_name": member.name,
                    "archive_member_sha256": member_hash,
                    "archive_member_hash_verified": True,
                }
    except (OSError, EOFError) as exc:
        raise ValueError("无法完整读取 OmniFall 串接 TAR") from exc
    return verified, {
        "path": _portable_path(archive_path),
        "size_bytes": expected_size,
        "sha256": actual_hash,
        "sha256_verified_against_preparation": True,
        "official_archive_verified": require_official_archive,
        "verified_selected_video_members": len(verified),
    }


def _detection_summary(
    raw_detections: Sequence[DetectionLike],
    *,
    width: int,
    height: int,
    image_label: str,
) -> dict[str, Any]:
    detections: list[dict[str, Any]] = []
    for index, detection in enumerate(raw_detections):
        values = {
            "x1": float(detection.x1),
            "y1": float(detection.y1),
            "x2": float(detection.x2),
            "y2": float(detection.y2),
            "confidence": float(detection.confidence),
        }
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError(f"{image_label} 第 {index} 个检测框含非有限数")
        if (
            values["x1"] < 0.0
            or values["y1"] < 0.0
            or values["x2"] > width
            or values["y2"] > height
            or values["x2"] <= values["x1"]
            or values["y2"] <= values["y1"]
        ):
            raise ValueError(f"{image_label} 第 {index} 个检测框越界或退化")
        if values["confidence"] < BASELINE_THRESHOLD or values["confidence"] > 1.0:
            raise ValueError(
                f"{image_label} 第 {index} 个检测框置信度不符合 0.25 基线阈值"
            )
        values["area_ratio"] = (
            (values["x2"] - values["x1"])
            * (values["y2"] - values["y1"])
            / float(width * height)
        )
        edge_contacts = {
            "left": values["x1"] <= EDGE_TOLERANCE_PX,
            "top": values["y1"] <= EDGE_TOLERANCE_PX,
            "right": values["x2"] >= width - EDGE_TOLERANCE_PX,
            "bottom": values["y2"] >= height - EDGE_TOLERANCE_PX,
        }
        raw_keypoints = getattr(detection, "keypoints", None)
        if not isinstance(raw_keypoints, (list, tuple)):
            raise ValueError(
                f"{image_label} 第 {index} 个检测框缺少 Pose 关键点"
            )
        valid_keypoints = 0
        for keypoint_index, keypoint in enumerate(raw_keypoints):
            try:
                x = float(keypoint.x)
                y = float(keypoint.y)
                confidence = float(keypoint.confidence)
            except (AttributeError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"{image_label} 第 {index} 个框第 {keypoint_index} "
                    "个关键点结构无效"
                ) from exc
            if not all(math.isfinite(value) for value in (x, y, confidence)):
                raise ValueError(
                    f"{image_label} 第 {index} 个框含非有限关键点"
                )
            if not 0.0 <= confidence <= 1.0:
                raise ValueError(
                    f"{image_label} 第 {index} 个框含越界关键点置信度"
                )
            if (
                0.0 <= x <= width
                and 0.0 <= y <= height
                and confidence >= KEYPOINT_CONFIDENCE_THRESHOLD
            ):
                valid_keypoints += 1
        rejection_reasons: list[str] = []
        if not (
            MIN_RAW_CANDIDATE_AREA_RATIO
            <= values["area_ratio"]
            <= MAX_RAW_CANDIDATE_AREA_RATIO
        ):
            rejection_reasons.append("bbox_area_ratio_out_of_range")
        if any(edge_contacts.values()):
            rejection_reasons.append("bbox_touches_image_edge")
        if valid_keypoints < MIN_VALID_KEYPOINTS:
            rejection_reasons.append("insufficient_valid_keypoints")
        values["edge_contacts"] = edge_contacts
        values["valid_keypoints"] = valid_keypoints
        values["total_keypoints"] = len(raw_keypoints)
        values["passes_raw_candidate_gate"] = not rejection_reasons
        values["rejection_reasons"] = rejection_reasons
        detections.append(values)
    detections.sort(
        key=lambda item: (
            -item["confidence"],
            -item["area_ratio"],
            item["x1"],
            item["y1"],
            item["x2"],
            item["y2"],
        )
    )
    passed = [
        item for item in detections if item["passes_raw_candidate_gate"]
    ]
    selected = passed[0] if passed else None
    def serialized(item: dict[str, Any]) -> dict[str, Any]:
        return {
            key: (
                round(value, 8)
                if isinstance(value, float)
                else value
            )
            for key, value in item.items()
        }
    return {
        "count": len(detections),
        "raw_candidate_count": len(passed),
        "max_confidence": (
            round(max(item["confidence"] for item in detections), 8)
            if detections
            else None
        ),
        "max_area_ratio": (
            round(max(item["area_ratio"] for item in detections), 8)
            if detections
            else None
        ),
        "selected": (
            serialized(selected)
            if selected is not None
            else None
        ),
        "detections": [serialized(item) for item in detections],
    }


def _audit_video_candidates(
    *,
    data_root: Path,
    metadata: dict[str, Any],
    segment: dict[str, Any],
    ratios: Sequence[float],
    jpeg_quality: int,
    detector: DetectorLike,
    verified_video_evidence: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, dict[str, Any]]:
    videos_root = (data_root / "selected_videos").resolve()
    video_path = (videos_root / f"{metadata['video_path']}.mp4").resolve()
    if videos_root not in video_path.parents or not video_path.is_file():
        raise FileNotFoundError(f"找不到入选视频：{video_path}")
    if (
        verified_video_evidence.get("_resolved_path") != str(video_path)
        or verified_video_evidence.get("archive_member_hash_verified") is not True
    ):
        raise ValueError(f"入选视频没有通过归档成员哈希绑定：{video_path}")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV 无法打开入选视频：{video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0.0:
        capture.release()
        raise ValueError(f"视频 FPS 无效：{video_path}")
    frame_count_value = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if (
        not math.isfinite(frame_count_value)
        or frame_count_value <= 0.0
        or not math.isclose(frame_count_value, round(frame_count_value))
    ):
        capture.release()
        raise ValueError(f"视频帧数无效：{video_path}")
    frame_count = int(round(frame_count_value))
    try:
        backend_name = capture.getBackendName()
    except cv2.error:
        backend_name = None

    duration_s = segment["end_s"] - segment["start_s"]
    eligible_ratios = [
        ratio
        for ratio in ratios
        if (
            not segment["dynamic_segment"]
            or (
                DYNAMIC_CANDIDATE_RATIO_RANGE[0]
                <= ratio
                <= DYNAMIC_CANDIDATE_RATIO_RANGE[1]
                and abs(
                    segment["start_s"] + duration_s * ratio
                    - metadata["timestamp_s"]
                )
                <= MAX_DYNAMIC_TIMESTAMP_DRIFT_S
            )
        )
    ]
    if not eligible_ratios:
        capture.release()
        raise ValueError(f"动态片段窗口过滤后没有候选比例：{metadata['image']}")
    candidates: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []
    seen_frame_indices: set[int] = set()
    seen_jpeg_hashes: set[str] = set()
    try:
        for ratio in eligible_ratios:
            requested_timestamp_s = segment["start_s"] + duration_s * ratio
            if not capture.set(
                cv2.CAP_PROP_POS_MSEC,
                requested_timestamp_s * 1000.0,
            ):
                raise RuntimeError(
                    f"视频定位失败：{metadata['image']}，比例 {ratio:.4f}"
                )
            ok, raw_frame = capture.read()
            if not ok or raw_frame is None:
                raise RuntimeError(
                    f"候选帧读取失败：{metadata['image']}，比例 {ratio:.4f}"
                )
            frame_index = int(round(capture.get(cv2.CAP_PROP_POS_FRAMES) - 1.0))
            capture_pos_msec_s = (
                float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
            )
            if frame_index < 0 or frame_index >= frame_count:
                raise RuntimeError(
                    f"候选帧序号无效：{metadata['image']}，比例 {ratio:.4f}"
                )
            if (
                not math.isfinite(capture_pos_msec_s)
                or capture_pos_msec_s < 0.0
            ):
                raise RuntimeError(
                    f"CAP_PROP_POS_MSEC 无效：{metadata['image']}，比例 {ratio:.4f}"
                )
            frame_index_timestamp_s = frame_index / fps
            seek_tolerance_s = SEEK_TOLERANCE_FRAMES / fps + 1e-6
            if (
                abs(frame_index_timestamp_s - requested_timestamp_s)
                > seek_tolerance_s
                or abs(capture_pos_msec_s - frame_index_timestamp_s)
                > seek_tolerance_s
            ):
                raise RuntimeError(
                    f"视频 seek 偏差超过 {SEEK_TOLERANCE_FRAMES} 帧："
                    f"{metadata['image']}，请求 {requested_timestamp_s:.6f}s，"
                    f"frame/FPS {frame_index_timestamp_s:.6f}s，"
                    f"POS_MSEC {capture_pos_msec_s:.6f}s"
                )
            if (
                frame_index_timestamp_s < segment["start_s"] - seek_tolerance_s
                or frame_index_timestamp_s > segment["end_s"] + seek_tolerance_s
                or capture_pos_msec_s < segment["start_s"] - seek_tolerance_s
                or capture_pos_msec_s > segment["end_s"] + seek_tolerance_s
            ):
                raise RuntimeError(
                    f"候选帧落在标注片段外：{metadata['image']}，"
                    f"frame/FPS {frame_index_timestamp_s:.6f}s，"
                    f"POS_MSEC {capture_pos_msec_s:.6f}s"
                )

            resized = resize_for_storage(raw_frame)
            jpeg_payload = encode_jpeg_bytes(resized, jpeg_quality)
            jpeg_sha256 = hashlib.sha256(jpeg_payload).hexdigest()
            duplicate_reasons = []
            if frame_index in seen_frame_indices:
                duplicate_reasons.append("duplicate_frame_index")
            if jpeg_sha256 in seen_jpeg_hashes:
                duplicate_reasons.append("duplicate_jpeg_sha256")
            if duplicate_reasons:
                duplicates.append(
                    {
                        "candidate_ratio": ratio,
                        "requested_timestamp_s": round(
                            requested_timestamp_s,
                            8,
                        ),
                        "frame_index": frame_index,
                        "jpeg_sha256": jpeg_sha256,
                        "reasons": duplicate_reasons,
                    }
                )
                continue
            seen_frame_indices.add(frame_index)
            seen_jpeg_hashes.add(jpeg_sha256)
            decoded = cv2.imdecode(
                np.frombuffer(jpeg_payload, dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            if decoded is None:
                raise RuntimeError(
                    f"候选 JPEG 回读失败：{metadata['image']}，比例 {ratio:.4f}"
                )
            height, width = decoded.shape[:2]
            summary = _detection_summary(
                detector.detect(decoded),
                width=width,
                height=height,
                image_label=f"{metadata['image']}@{ratio:.4f}",
            )
            candidates.append(
                {
                    "candidate_ratio": ratio,
                    "requested_timestamp_s": round(requested_timestamp_s, 8),
                    "capture_pos_msec_timestamp_s": round(
                        capture_pos_msec_s,
                        8,
                    ),
                    "frame_index_timestamp_s": round(
                        frame_index_timestamp_s,
                        8,
                    ),
                    "seek_error_requested_to_frame_s": round(
                        abs(frame_index_timestamp_s - requested_timestamp_s),
                        8,
                    ),
                    "seek_error_pos_msec_to_frame_s": round(
                        abs(capture_pos_msec_s - frame_index_timestamp_s),
                        8,
                    ),
                    "frame_index": frame_index,
                    "jpeg_sha256": jpeg_sha256,
                    "width": int(width),
                    "height": int(height),
                    "detection_summary": summary,
                }
            )
    finally:
        capture.release()

    detectable = [
        item
        for item in candidates
        if item["detection_summary"]["raw_candidate_count"] > 0
    ]
    recommended = (
        max(
            detectable,
            key=lambda item: (
                -abs(
                    item["frame_index_timestamp_s"]
                    - metadata["timestamp_s"]
                ),
                item["detection_summary"]["selected"]["confidence"],
                item["detection_summary"]["selected"]["area_ratio"],
                -item["candidate_ratio"],
            ),
        )
        if detectable
        else None
    )
    recommendation = (
        {
            "candidate_ratio": recommended["candidate_ratio"],
            "requested_timestamp_s": recommended["requested_timestamp_s"],
            "capture_pos_msec_timestamp_s": (
                recommended["capture_pos_msec_timestamp_s"]
            ),
            "frame_index_timestamp_s": (
                recommended["frame_index_timestamp_s"]
            ),
            "frame_index": recommended["frame_index"],
            "jpeg_sha256": recommended["jpeg_sha256"],
            "detection_summary": recommended["detection_summary"],
            "selection_rule": (
                "最接近原时间戳，其次最高置信度，再次最大面积占比，"
                "最后选择较早候选比例；这只是原始检测器候选，"
                "必须人工目视复核，不能直接采用"
            ),
        }
        if recommended is not None
        else None
    )
    return (
        candidates,
        recommendation,
        {
            **{
                key: value
                for key, value in verified_video_evidence.items()
                if not key.startswith("_")
            },
            "fps": fps,
            "frame_count": frame_count,
            "opencv_backend": backend_name,
            "eligible_candidate_ratios": eligible_ratios,
            "skipped_duplicate_candidates": duplicates,
            "seek_tolerance_frames": SEEK_TOLERANCE_FRAMES,
        },
    )


def _validate_detector(
    *,
    detector: DetectorLike,
    model_path: Path,
    model_sha256: str,
    nms_iou_threshold: float,
    input_size: int,
    provider: str,
    injected_test_detector: bool,
) -> dict[str, Any]:
    detector_model_path = getattr(detector, "model_path", None)
    if detector_model_path is None or Path(detector_model_path).resolve() != model_path:
        raise ValueError("审计检测器 model_path 与固定模型路径不一致")
    detector_model_hash = _expected_sha256(
        getattr(detector, "model_sha256", None),
        "审计检测器模型 SHA-256",
    )
    if detector_model_hash != model_sha256:
        raise ValueError("审计检测器模型 SHA-256 与模型文件不一致")
    detector_threshold = _positive_finite(
        getattr(detector, "confidence_threshold", None),
        "审计检测器置信度阈值",
    )
    if not math.isclose(detector_threshold, BASELINE_THRESHOLD, abs_tol=1e-12):
        raise ValueError("审计检测器必须使用原始 0.25 置信度阈值")
    detector_nms = _positive_finite(
        getattr(detector, "nms_iou_threshold", None),
        "审计检测器 NMS IoU 阈值",
    )
    if not math.isclose(detector_nms, nms_iou_threshold, abs_tol=1e-12):
        raise ValueError("审计检测器 NMS IoU 阈值与基线不一致")
    if getattr(detector, "include_keypoints", None) is not True:
        raise ValueError("审计检测器必须启用 include_keypoints=True")
    if getattr(detector, "input_size", None) != input_size:
        raise ValueError("审计检测器 input_size 与基线不一致")
    runtime = getattr(detector, "runtime_metadata", None)
    if not isinstance(runtime, dict):
        raise ValueError("审计检测器缺少 runtime_metadata")
    providers = runtime.get("providers")
    if (
        not isinstance(providers, list)
        or not providers
        or providers[0] != provider
    ):
        raise ValueError("审计检测器实际 Provider 与请求不一致")
    if not injected_test_detector and (
        runtime.get("runtime") != "onnxruntime"
        or not isinstance(runtime.get("runtime_version"), str)
        or not runtime["runtime_version"]
    ):
        raise ValueError("正式审计检测器必须提供有效 ONNX Runtime 元数据")
    return {
        **runtime,
        "requested_provider": provider,
        "provider_verified": True,
        "model_path_verified": True,
        "model_sha256_verified": True,
        "confidence_threshold_verified": True,
        "nms_iou_threshold_verified": True,
        "input_size": input_size,
        "input_size_verified": True,
        "include_keypoints": True,
        "injected_test_detector": injected_test_detector,
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
    }


def audit_resampling(
    *,
    data_root: Path,
    baseline_report_path: Path,
    expected_baseline_report_sha256: str,
    model_path: Path,
    archive_path: Path,
    candidate_ratios: Sequence[float] = DEFAULT_CANDIDATE_RATIOS,
    provider: str = "CPUExecutionProvider",
    detector: DetectorLike | None = None,
    allow_injected_test_detector: bool = False,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """只读审计 train/val 零检出样本的同片段候选帧。"""

    data_root = data_root.resolve()
    baseline_report_path = baseline_report_path.resolve()
    model_path = model_path.resolve()
    archive_path = archive_path.resolve()
    if not data_root.is_dir():
        raise FileNotFoundError(f"找不到数据根目录：{data_root}")
    if not model_path.is_file():
        raise FileNotFoundError(f"找不到人体检测模型：{model_path}")
    if not archive_path.is_file():
        raise FileNotFoundError(f"找不到 OmniFall 归档：{archive_path}")
    if (
        output_path is not None
        and output_path.resolve()
        in {baseline_report_path, model_path, archive_path}
    ):
        raise ValueError("诊断报告输出路径不得覆盖任何输入文件")
    injected_test_detector = detector is not None
    if injected_test_detector and not allow_injected_test_detector:
        raise ValueError("注入 detector 只允许单元测试显式启用")
    if not injected_test_detector and allow_injected_test_detector:
        raise ValueError("未注入 detector 时不得启用测试注入标志")
    ratios = _candidate_ratios(candidate_ratios)
    (
        baseline,
        baseline_sha256,
        model_sha256,
        nms_iou_threshold,
        input_size,
    ) = _validate_baseline(
        baseline_report_path,
        expected_baseline_report_sha256,
        model_path,
        provider,
    )
    (
        preparation_path,
        preparation_sha256,
        preparation,
        labels_path,
        labels_sha256,
        jpeg_quality,
        metadata_by_path,
    ) = _validate_preparation(
        data_root=data_root,
        baseline_report_path=baseline_report_path,
        baseline=baseline,
    )
    official_split_sets, split_evidence = _load_official_split_sets(
        data_root=data_root,
        metadata_by_path=metadata_by_path,
    )
    rows_by_image, manifest_evidence = _load_source_rows(
        baseline_report_path=baseline_report_path,
        baseline=baseline,
        preparation=preparation,
        official_split_sets=official_split_sets,
    )
    zero_rows = _zero_source_rows(
        data_root=data_root,
        baseline=baseline,
        rows_by_image=rows_by_image,
    )
    (
        checkpoint_path,
        checkpoint_evidence,
        checkpoint_results,
    ) = _validate_full_checkpoint(
        baseline_report_path=baseline_report_path,
        baseline=baseline,
        rows_by_image=rows_by_image,
        zero_rows=zero_rows,
        manifest_evidence=manifest_evidence,
        model_sha256=model_sha256,
        nms_iou_threshold=nms_iou_threshold,
        input_size=input_size,
        provider=provider,
    )
    baseline_output_path, baseline_output_evidence = (
        _validate_full_baseline_output(
            baseline_report_path=baseline_report_path,
            baseline=baseline,
            rows_by_image=rows_by_image,
            zero_rows=zero_rows,
            model_sha256=model_sha256,
            checkpoint_results=checkpoint_results,
        )
    )
    baseline_output_evidence["checkpoint"] = checkpoint_evidence
    baseline_output_evidence["full_baseline_verified"] = True
    relevant_segment_keys = {
        (item["video_path"], item["source_label"])
        for item in zero_rows
    }
    label_segments = _load_label_segments(
        labels_path,
        relevant_segment_keys,
    )
    missing_segment_keys = sorted(relevant_segment_keys - set(label_segments))
    if missing_segment_keys:
        raise ValueError(
            "labels/of-syn.csv 缺少零检出样本片段："
            f"{missing_segment_keys[:5]}"
        )

    video_paths = {item["video_path"] for item in zero_rows}
    verified_videos, archive_evidence = _validate_archive_and_selected_videos(
        data_root=data_root,
        archive_path=archive_path,
        preparation=preparation,
        video_paths=video_paths,
        require_official_archive=not injected_test_detector,
    )
    input_paths = {
        baseline_report_path,
        model_path,
        archive_path,
        preparation_path,
        labels_path,
        baseline_output_path,
        checkpoint_path,
        *(
            _resolve_reference(
                baseline_report_path,
                baseline["source_manifests"][split]["path"],
                f"{split} manifest",
            )
            for split in ("train", "val", "test")
        ),
        *(
            (data_root / f"splits/syn/random/{split}.csv").resolve()
            for split in ("train", "val", "test")
        ),
        *(
            Path(item["_resolved_path"]).resolve()
            for item in verified_videos.values()
        ),
    }
    if output_path is not None:
        resolved_output = output_path.resolve()
        if resolved_output in input_paths:
            raise ValueError("诊断报告输出路径不得覆盖任何输入文件")
        if resolved_output == data_root or data_root in resolved_output.parents:
            raise ValueError("诊断报告禁止写入正式数据根目录")

    if detector is None:
        from training.yolov8_pose_onnx import YoloV8PoseOnnxDetector

        detector = YoloV8PoseOnnxDetector(
            model_path=model_path,
            confidence_threshold=BASELINE_THRESHOLD,
            nms_iou_threshold=nms_iou_threshold,
            provider=provider,
            include_keypoints=True,
        )
    runtime_evidence = _validate_detector(
        detector=detector,
        model_path=model_path,
        model_sha256=model_sha256,
        nms_iou_threshold=nms_iou_threshold,
        input_size=input_size,
        provider=provider,
        injected_test_detector=injected_test_detector,
    )

    image_results: list[dict[str, Any]] = []
    for metadata in zero_rows:
        segment = _locate_segment(metadata, label_segments)
        candidates, recommendation, video_evidence = _audit_video_candidates(
            data_root=data_root,
            metadata=metadata,
            segment=segment,
            ratios=ratios,
            jpeg_quality=jpeg_quality,
            detector=detector,
            verified_video_evidence=verified_videos[metadata["video_path"]],
        )
        image_results.append(
            {
                "original": metadata,
                "segment": {
                    "video_path": metadata["video_path"],
                    "source_label": metadata["source_label"],
                    "start_s": segment["start_s"],
                    "end_s": segment["end_s"],
                    "duration_s": round(
                        segment["end_s"] - segment["start_s"],
                        8,
                    ),
                    "labels_csv_line": segment["line_number"],
                    "dynamic_segment": segment["dynamic_segment"],
                    "expected_sample_ratio": (
                        segment["expected_sample_ratio"]
                    ),
                    "expected_sample_timestamp_s": round(
                        segment["expected_sample_timestamp_s"],
                        8,
                    ),
                    "manifest_timestamp_verified": True,
                },
                "source_video": video_evidence,
                "candidates": candidates,
                "raw_detector_candidate": recommendation,
                "status": (
                    "raw_detector_candidate_found"
                    if recommendation is not None
                    else "no_raw_detector_candidate"
                ),
                "boundary": BOUNDARY,
                "manual_visual_review_required": True,
            }
        )

    recommendations = sum(
        item["raw_detector_candidate"] is not None
        for item in image_results
    )
    return {
        "schema_version": AUDIT_SCHEMA,
        "created_at": utc_now(),
        "boundary": BOUNDARY,
        "accuracy_claim": False,
        "formal_source_modified": False,
        "candidate_frames_persisted": False,
        "candidate_adoption_authorized": False,
        "manual_visual_review_required": True,
        "injected_test_detector": injected_test_detector,
        "real_audit_eligible": not injected_test_detector,
        "conclusion": (
            "结果只报告原始检测器候选；即使通过自动几何与关键点门禁，"
            "仍必须逐帧人工目视复核，任何候选都不能直接替换正式数据，"
            "必须另行生成可复现的数据派生报告、manifest 与全量哈希证据。"
        ),
        "split_policy": {
            "allowed_splits": ["train", "val"],
            "test_used_for_candidate_selection": False,
            "test_zero_examples_are_rejected": True,
        },
        "baseline_report": {
            "path": _portable_path(baseline_report_path),
            "sha256": baseline_sha256,
            "expected_sha256": expected_baseline_report_sha256.casefold(),
            "sha256_verified": True,
            "zero_person_images": len(zero_rows),
        },
        "model": {
            "path": _portable_path(model_path),
            "sha256": model_sha256,
            "sha256_verified": True,
        },
        "source_preparation_report": {
            "path": _portable_path(preparation_path),
            "sha256": preparation_sha256,
            "sha256_verified": True,
        },
        "source_manifests": manifest_evidence,
        "baseline_detection_output": baseline_output_evidence,
        "official_splits": split_evidence,
        "labels": {
            "path": _portable_path(labels_path),
            "sha256": labels_sha256,
            "sha256_verified": True,
        },
        "archive": archive_evidence,
        "runtime": runtime_evidence,
        "configuration": {
            "candidate_ratios": list(ratios),
            "confidence_threshold": BASELINE_THRESHOLD,
            "nms_iou_threshold": nms_iou_threshold,
            "input_size": input_size,
            "provider": provider,
            "jpeg_quality": jpeg_quality,
            "resize_rule": "prepare_omnifall.resize_for_storage(max_side=720)",
            "candidate_hash": "正式 JPEG 参数编码后的字节 SHA-256",
            "dynamic_source_labels": sorted(DYNAMIC_SOURCE_LABELS),
            "dynamic_candidate_ratio_range": list(
                DYNAMIC_CANDIDATE_RATIO_RANGE
            ),
            "max_dynamic_timestamp_drift_s": (
                MAX_DYNAMIC_TIMESTAMP_DRIFT_S
            ),
            "quality_gate": {
                "confidence_min": BASELINE_THRESHOLD,
                "area_ratio_min": MIN_RAW_CANDIDATE_AREA_RATIO,
                "area_ratio_max": MAX_RAW_CANDIDATE_AREA_RATIO,
                "edge_tolerance_px": EDGE_TOLERANCE_PX,
                "minimum_valid_keypoints": MIN_VALID_KEYPOINTS,
                "keypoint_confidence_min": KEYPOINT_CONFIDENCE_THRESHOLD,
            },
        },
        "summary": {
            "audited_zero_images": len(image_results),
            "images_with_raw_detector_candidate": recommendations,
            "images_without_raw_detector_candidate": (
                len(image_results) - recommendations
            ),
            "all_images_have_raw_detector_candidate": (
                recommendations == len(image_results)
            ),
        },
        "verified_input_paths": sorted(
            _portable_path(path) for path in input_paths
        ),
        "images": image_results,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "只读审计 train/val 零检出样本在同一标注片段内重选帧的可行性"
        )
    )
    parser.add_argument("--data-root", type=Path, default=Path("data/omnifall"))
    parser.add_argument("--baseline-report", type=Path, required=True)
    parser.add_argument(
        "--baseline-report-sha256",
        required=True,
        help="外部固定的基线检测报告 SHA-256",
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--archive",
        type=Path,
        required=True,
        help="与 preparation report 哈希一致的完整 OmniFall 串接 TAR",
    )
    parser.add_argument(
        "--candidate-ratios",
        type=float,
        nargs="+",
        default=DEFAULT_CANDIDATE_RATIOS,
        help="片段内部候选比例，默认 0.05 到 0.95，步长 0.05",
    )
    parser.add_argument("--provider", default="CPUExecutionProvider")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--job-state",
        type=Path,
        help="可选后台任务状态 JSON；运行、成功和失败均原子更新",
    )
    return parser


def _portable_command(args: argparse.Namespace) -> list[str]:
    command = [
        "python",
        "-m",
        "training.audit_person_detection_resampling",
        "--data-root",
        _portable_path(args.data_root),
        "--baseline-report",
        _portable_path(args.baseline_report),
        "--baseline-report-sha256",
        args.baseline_report_sha256.casefold(),
        "--model",
        _portable_path(args.model),
        "--archive",
        _portable_path(args.archive),
        "--candidate-ratios",
        *(str(value) for value in args.candidate_ratios),
        "--provider",
        args.provider,
        "--output",
        _portable_path(args.output),
    ]
    if args.job_state is not None:
        command.extend(["--job-state", _portable_path(args.job_state)])
    return command


def _minimal_job_identity(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "command": _portable_command(args),
        "input_hashes": {
            "baseline_report": args.baseline_report_sha256.casefold(),
            "model": None,
            "archive_declared": None,
        },
        "input_paths": {
            "baseline_report": _portable_path(args.baseline_report),
            "model": _portable_path(args.model),
            "archive": _portable_path(args.archive),
        },
        "output": {
            "path": _portable_path(args.output),
            "preexisting_sha256": None,
        },
    }


def _preflight_protected_paths(args: argparse.Namespace) -> set[Path]:
    baseline_path = args.baseline_report.resolve()
    protected = {
        baseline_path,
        args.model.resolve(),
        args.archive.resolve(),
    }
    try:
        baseline = _load_json_object(baseline_path, "基线检测报告")
    except (FileNotFoundError, ValueError):
        return protected
    for key in ("source_preparation_report", "output_manifest", "checkpoint"):
        item = baseline.get(key)
        if isinstance(item, dict) and isinstance(item.get("path"), str):
            try:
                protected.add(
                    _resolve_reference(baseline_path, item["path"], key)
                )
            except ValueError:
                pass
    source_manifests = baseline.get("source_manifests")
    if isinstance(source_manifests, dict):
        for split, item in source_manifests.items():
            if isinstance(item, dict) and isinstance(item.get("path"), str):
                try:
                    protected.add(
                        _resolve_reference(
                            baseline_path,
                            item["path"],
                            f"{split} manifest",
                        )
                    )
                except ValueError:
                    pass
    return protected


def _initial_job_identity(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], set[Path]]:
    baseline_path = args.baseline_report.resolve()
    model_path = args.model.resolve()
    archive_path = args.archive.resolve()
    output_path = args.output.resolve()
    baseline = _load_json_object(baseline_path, "基线检测报告")
    preparation_reference = baseline.get("source_preparation_report")
    preparation_path = (
        _resolve_reference(
            baseline_path,
            preparation_reference.get("path"),
            "数据准备报告",
        )
        if isinstance(preparation_reference, dict)
        else None
    )
    preparation = (
        _load_json_object(preparation_path, "数据准备报告")
        if preparation_path is not None
        else {}
    )
    dataset = preparation.get("dataset")
    archive_evidence = (
        dataset.get("archive") if isinstance(dataset, dict) else {}
    )
    additional_paths: dict[str, Path] = {}
    additional_hashes: dict[str, Any] = {}
    source_manifests = baseline.get("source_manifests")
    if isinstance(source_manifests, dict):
        for split, item in source_manifests.items():
            if isinstance(item, dict) and isinstance(item.get("path"), str):
                additional_paths[f"{split}_manifest"] = _resolve_reference(
                    baseline_path,
                    item["path"],
                    f"{split} manifest",
                )
                additional_hashes[f"{split}_manifest"] = item.get("sha256")
    for key in ("output_manifest", "checkpoint"):
        item = baseline.get(key)
        if isinstance(item, dict) and isinstance(item.get("path"), str):
            additional_paths[key] = _resolve_reference(
                baseline_path,
                item["path"],
                key,
            )
            additional_hashes[key] = item.get("sha256")
    metadata = dataset.get("metadata") if isinstance(dataset, dict) else None
    metadata_hashes = {
        str(item.get("path")): item.get("sha256")
        for item in metadata
        if isinstance(item, dict) and isinstance(item.get("path"), str)
    } if isinstance(metadata, list) else {}
    for relative in (
        "labels/of-syn.csv",
        "splits/syn/random/train.csv",
        "splits/syn/random/val.csv",
        "splits/syn/random/test.csv",
    ):
        additional_paths[relative] = (
            args.data_root.resolve() / relative
        )
    protected = {
        baseline_path,
        model_path,
        archive_path,
        *(path.resolve() for path in additional_paths.values()),
    }
    if preparation_path is not None:
        protected.add(preparation_path)
    return {
        "command": _portable_command(args),
        "input_hashes": {
            "baseline_report": args.baseline_report_sha256.casefold(),
            "model": sha256_file(model_path),
            "preparation_report": (
                preparation_reference.get("sha256")
                if isinstance(preparation_reference, dict)
                else None
            ),
            "archive_declared": (
                archive_evidence.get("sha256")
                if isinstance(archive_evidence, dict)
                else None
            ),
            **additional_hashes,
            **metadata_hashes,
        },
        "input_paths": {
            "baseline_report": _portable_path(baseline_path),
            "model": _portable_path(model_path),
            "archive": _portable_path(archive_path),
            "preparation_report": (
                _portable_path(preparation_path)
                if preparation_path is not None
                else None
            ),
            **{
                key: _portable_path(path)
                for key, path in additional_paths.items()
            },
        },
        "output": {
            "path": _portable_path(output_path),
            "preexisting_sha256": (
                sha256_file(output_path) if output_path.is_file() else None
            ),
        },
    }, protected


def _portable_error(exc: Exception, args: argparse.Namespace) -> str:
    message = str(exc)
    paths = {
        args.data_root.resolve(),
        args.baseline_report.resolve(),
        args.model.resolve(),
        args.archive.resolve(),
        args.output.resolve(),
    }
    if args.job_state is not None:
        paths.add(args.job_state.resolve())
    for path in sorted(paths, key=lambda item: len(str(item)), reverse=True):
        message = message.replace(str(path), _portable_path(path))
    message = message.replace(str(Path.cwd().resolve()), ".")
    return message


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    data_root = args.data_root.resolve()
    output_path = args.output.resolve()
    job_state_path = (
        args.job_state.resolve() if args.job_state is not None else None
    )
    background_logs_root = (data_root / "background_logs").resolve()
    started_at = utc_now()
    identity = _minimal_job_identity(args)
    direct_protected = _preflight_protected_paths(args)
    job_state_safe = (
        job_state_path is not None
        and job_state_path != output_path
        and job_state_path not in direct_protected
        and (
            data_root not in job_state_path.parents
            or background_logs_root in job_state_path.parents
        )
    )
    try:
        if job_state_path is not None and job_state_path == output_path:
            raise ValueError("job-state 与诊断报告输出路径不能相同")
        if output_path == data_root or data_root in output_path.parents:
            raise ValueError("诊断报告禁止写入正式数据根目录")
        if (
            job_state_path is not None
            and data_root in job_state_path.parents
            and background_logs_root not in job_state_path.parents
        ):
            raise ValueError(
                "数据根目录内的 job-state 只能写入 background_logs 子目录"
            )
        identity, protected = _initial_job_identity(args)
        if job_state_path is not None and job_state_path in protected:
            job_state_safe = False
            raise ValueError("job-state 路径不得覆盖任何输入文件")
        if output_path in protected:
            raise ValueError("诊断报告输出路径不得覆盖任何输入文件")
        _write_job_state(
            job_state_path,
            status="running",
            started_at=started_at,
            details=identity,
        )
        report = audit_resampling(
            data_root=data_root,
            baseline_report_path=args.baseline_report,
            expected_baseline_report_sha256=args.baseline_report_sha256,
            model_path=args.model,
            archive_path=args.archive,
            candidate_ratios=args.candidate_ratios,
            provider=args.provider,
            output_path=output_path,
        )
        _write_json_atomic(output_path, report)
        report_sha256 = sha256_file(output_path)
        _write_job_state(
            job_state_path,
            status="completed",
            started_at=started_at,
            details={
                **identity,
                "summary": report.get("summary"),
                "report_sha256": report_sha256,
            },
        )
    except Exception as exc:
        _write_job_state(
            job_state_path if job_state_safe else None,
            status="failed",
            started_at=started_at,
            details={
                **identity,
                "error_type": type(exc).__name__,
                "error": _portable_error(exc, args),
            },
        )
        raise
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
