from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from fall_detection_mvp import (
    REVIEW_CLASSES,
    OpenCvOnnxReviewBackend,
    SkeletonFeatures,
)


FALLING_INDEX = REVIEW_CLASSES.index("falling")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_content_sha256(root: Path, metadata_path: Path) -> tuple[str, int]:
    """用相对路径和文件内容共同生成稳定的数据集指纹。"""

    files = [metadata_path, *root.glob("frames/*/*.jpg")]
    ordered = sorted(files, key=lambda path: path.relative_to(root).as_posix())
    digest = hashlib.sha256()
    for path in ordered:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest(), len(ordered)


def portable_path(path: Path) -> str:
    """尽量记录相对当前工作目录的路径，避免证据绑定到个人电脑。"""

    try:
        return path.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(path)


def load_video_labels(metadata_path: Path) -> list[dict[str, Any]]:
    """读取视频级标签；缺少视频标签时拒绝生成准确率。"""

    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload:
        raise ValueError("ground_truth.json 必须是非空数组")
    labels: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ValueError(f"第 {index} 条 metadata 不是对象")
        missing = {"vid_id", "has_fall", "n_frames"} - set(item)
        if missing:
            raise ValueError(f"第 {index} 条 metadata 缺少字段：{sorted(missing)}")
        video_id = item["vid_id"]
        has_fall = item["has_fall"]
        frame_count = item["n_frames"]
        if not isinstance(video_id, str) or not video_id.strip():
            raise ValueError(f"第 {index} 条 vid_id 无效")
        if video_id in seen:
            raise ValueError(f"vid_id 重复：{video_id}")
        if not isinstance(has_fall, bool):
            raise ValueError(f"{video_id} 的 has_fall 必须为布尔值")
        if not isinstance(frame_count, int) or frame_count <= 0:
            raise ValueError(f"{video_id} 的 n_frames 必须为正整数")
        seen.add(video_id)
        labels.append(
            {
                "vid_id": video_id,
                "has_fall": has_fall,
                "n_frames": frame_count,
                "env": item.get("env"),
            }
        )
    return labels


def aggregate_video_predictions(
    probabilities: Sequence[Sequence[float]],
    threshold: float = 0.5,
) -> dict[str, bool | float]:
    """返回两种固定的视频级 falling-vs-rest 聚合结果。"""

    array = np.asarray(probabilities, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] <= 0:
        raise ValueError("每个视频必须至少包含一帧概率")
    if array.shape[1] != len(REVIEW_CLASSES):
        raise ValueError(
            f"每帧应有 {len(REVIEW_CLASSES)} 个类别概率，实际为 {array.shape[1]}"
        )
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold 必须位于 [0, 1]")
    falling_scores = array[:, FALLING_INDEX]
    video_score = float(np.max(falling_scores))
    return {
        "max_falling_probability": video_score,
        "threshold_prediction": video_score >= threshold,
        "argmax_any": bool(np.any(np.argmax(array, axis=1) == FALLING_INDEX)),
    }


def binary_confusion_metrics(
    actual: Sequence[bool],
    predicted: Sequence[bool],
) -> dict[str, Any]:
    """计算 actual=[normal, fall]、predicted=[normal, fall] 的二分类指标。"""

    if len(actual) != len(predicted) or not actual:
        raise ValueError("actual 与 predicted 必须等长且非空")
    true_negative = false_positive = false_negative = true_positive = 0
    for expected, observed in zip(actual, predicted):
        if expected:
            if observed:
                true_positive += 1
            else:
                false_negative += 1
        elif observed:
            false_positive += 1
        else:
            true_negative += 1
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    specificity = true_negative / max(true_negative + false_positive, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    total = len(actual)
    return {
        "confusion_matrix": [
            [true_negative, false_positive],
            [false_negative, true_positive],
        ],
        "matrix_axes": {
            "rows_actual": ["normal", "fall"],
            "columns_predicted": ["normal", "fall"],
        },
        "tn": true_negative,
        "fp": false_positive,
        "fn": false_negative,
        "tp": true_positive,
        "accuracy": round((true_positive + true_negative) / total, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "specificity": round(specificity, 6),
        "f1": round(f1, 6),
        "support": total,
    }


def evaluate_external_dataset(
    data_root: Path,
    model_path: Path,
    *,
    threshold: float = 0.5,
    backend_factory: Callable[[Path], Any] = OpenCvOnnxReviewBackend,
) -> dict[str, Any]:
    data_root = data_root.resolve()
    model_path = model_path.resolve()
    metadata_path = data_root / "metadata" / "ground_truth.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"找不到视频级标签：{metadata_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"找不到 ONNX 模型：{model_path}")

    labels = load_video_labels(metadata_path)
    dataset_hash, hashed_file_count = dataset_content_sha256(data_root, metadata_path)
    backend = backend_factory(model_path)
    backend.warmup(224, 10)
    features = SkeletonFeatures()
    actual: list[bool] = []
    threshold_predictions: list[bool] = []
    argmax_predictions: list[bool] = []
    video_records: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    started = time.perf_counter()

    for label in labels:
        video_id = label["vid_id"]
        frame_paths = sorted((data_root / "frames" / video_id).glob("*.jpg"))
        if len(frame_paths) != label["n_frames"]:
            raise ValueError(
                f"{video_id} 声明 {label['n_frames']} 帧，实际找到 {len(frame_paths)} 帧"
            )
        probabilities: list[list[float]] = []
        for frame_path in frame_paths:
            frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if frame is None:
                raise RuntimeError(f"OpenCV 无法解码：{frame_path}")
            inference_started = time.perf_counter()
            output = np.asarray(backend.infer(frame, features), dtype=np.float64)
            latencies_ms.append((time.perf_counter() - inference_started) * 1000.0)
            probabilities.append(output.tolist())
        aggregate = aggregate_video_predictions(probabilities, threshold)
        expected = bool(label["has_fall"])
        actual.append(expected)
        threshold_predictions.append(bool(aggregate["threshold_prediction"]))
        argmax_predictions.append(bool(aggregate["argmax_any"]))
        video_records.append(
            {
                "vid_id": video_id,
                "env": label["env"],
                "actual_has_fall": expected,
                "max_falling_probability": round(
                    float(aggregate["max_falling_probability"]), 6
                ),
                "threshold_prediction": bool(aggregate["threshold_prediction"]),
                "argmax_any_prediction": bool(aggregate["argmax_any"]),
            }
        )

    return {
        "schema_version": "phasefall-external-binary-accuracy-v1",
        "evidence_scope": "Le2i 三帧摘要的外部视频级 falling-vs-rest 压力测试",
        "frame_accuracy": {
            "reported": False,
            "reason": (
                "ground_truth.json 只有视频级 has_fall，没有逐帧标签或时间戳；"
                "因此不将三帧直接当作 fall 帧计算 frame accuracy。"
            ),
        },
        "dataset": {
            "root": portable_path(data_root),
            "metadata": portable_path(metadata_path),
            "metadata_sha256": sha256_file(metadata_path),
            "content_sha256": dataset_hash,
            "hashed_file_count": hashed_file_count,
            "videos": len(labels),
            "frames": sum(item["n_frames"] for item in labels),
            "positive_videos": sum(bool(item["has_fall"]) for item in labels),
            "negative_videos": sum(not bool(item["has_fall"]) for item in labels),
        },
        "model": {
            "path": portable_path(model_path),
            "size_bytes": model_path.stat().st_size,
            "sha256": sha256_file(model_path),
            "classes": list(REVIEW_CLASSES),
        },
        "rules": {
            "max_probability_threshold": {
                "threshold": threshold,
                "definition": (
                    "video_score=max(三帧 p(falling))；"
                    "video_score >= threshold 时判为 fall。"
                ),
                "metrics": binary_confusion_metrics(actual, threshold_predictions),
            },
            "argmax_any": {
                "definition": (
                    "任一帧的五分类 argmax 为 falling 时，视频判为 fall。"
                ),
                "metrics": binary_confusion_metrics(actual, argmax_predictions),
            },
        },
        "runtime": {
            "backend": "OpenCV DNN CPU",
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "mean_inference_ms": round(float(np.mean(latencies_ms)), 6),
            "p95_inference_ms": round(
                float(np.percentile(np.asarray(latencies_ms), 95)), 6
            ),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        },
        "videos": video_records,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="复测外部真实数据的视频级跌倒二分类")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = evaluate_external_dataset(
        args.data_root,
        args.model,
        threshold=args.threshold,
    )
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    threshold_metrics = report["rules"]["max_probability_threshold"]["metrics"]
    argmax_metrics = report["rules"]["argmax_any"]["metrics"]
    print(
        "外部视频级压力测试完成："
        f"videos={report['dataset']['videos']}，"
        f"threshold_f1={threshold_metrics['f1']:.4f}，"
        f"argmax_f1={argmax_metrics['f1']:.4f}"
    )
    print(f"报告：{output_path}")


if __name__ == "__main__":
    main()
