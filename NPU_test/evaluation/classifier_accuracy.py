from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import time
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from fall_detection_mvp import (
    REVIEW_CLASSES,
    OpenCvOnnxReviewBackend,
    SkeletonFeatures,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
        rows = [dict(row) for row in reader]
    if not rows:
        raise ValueError("测试清单没有样本")
    return rows


def _resolve_image_path(data_root: Path, image: str) -> Path:
    relative = Path(image.strip().replace("\\", "/"))
    if not str(relative) or relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"图片相对路径无效：{image!r}")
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
) -> dict[str, Any]:
    """核对数据准备报告，防止正式复测误用被替换或不完整的清单。"""

    preparation_report = preparation_report.resolve()
    manifest_path = manifest_path.resolve()
    if not preparation_report.is_file():
        raise FileNotFoundError(f"找不到数据准备报告：{preparation_report}")
    payload = json.loads(preparation_report.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "phasefall-omnifall-preparation-v1":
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
    dataset = payload.get("dataset")
    archive = dataset.get("archive") if isinstance(dataset, dict) else None
    archive_hash = archive.get("sha256") if isinstance(archive, dict) else None
    if (
        not isinstance(archive_hash, str)
        or len(archive_hash) != 64
        or any(character not in "0123456789abcdef" for character in archive_hash.lower())
    ):
        raise ValueError("数据准备报告缺少有效的 archive SHA-256")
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
    return {
        "path": portable_path(preparation_report),
        "sha256": sha256_file(preparation_report),
        "schema_version": payload["schema_version"],
        "split": split,
        "manifest_verified": True,
        "coverage_verified": coverage_verified,
        "class_coverage": class_coverage,
        "low_support_exceptions": exceptions if coverage_verified else {},
        "archive": archive,
        "metadata": dataset.get("metadata") if isinstance(dataset, dict) else None,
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
) -> dict[str, Any]:
    data_root = data_root.resolve()
    manifest_path = manifest_path.resolve()
    model_path = model_path.resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"找不到 ONNX 模型：{model_path}")
    if limit is not None and limit <= 0:
        raise ValueError("limit 必须大于 0")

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
        )
        if preparation_report is not None
        else None
    )
    selected_rows = rows[:limit] if limit is not None else rows
    image_records: list[tuple[Path, int, str]] = []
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
        image_records.append((image_path, class_index, image))

    backend = OpenCvOnnxReviewBackend(model_path)
    backend.warmup(224, 10)
    confusion = np.zeros((len(REVIEW_CLASSES), len(REVIEW_CLASSES)), dtype=np.int64)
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
        predicted = int(np.argmax(probabilities))
        confusion[actual, predicted] += 1
        if predicted != actual and len(misclassified) < 200:
            misclassified.append(
                {
                    "image": image_name,
                    "actual": REVIEW_CLASSES[actual],
                    "predicted": REVIEW_CLASSES[predicted],
                    "confidence": round(float(probabilities[predicted]), 6),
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
        },
        "dataset": {
            "root": portable_path(data_root),
            "manifest": portable_path(manifest_path),
            "manifest_sha256": manifest_hash,
            "manifest_samples": len(rows),
            "evaluated_samples": len(image_records),
            "limited": limit is not None,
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
