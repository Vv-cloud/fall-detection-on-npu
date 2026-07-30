from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

from fall_detection_mvp import preprocess_review_roi, review_inference_views
from training.train_classifier import CLASS_NAMES, confusion_metrics


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metrics_from_logits(logits: np.ndarray, labels: np.ndarray) -> dict[str, object]:
    predictions = np.argmax(logits, axis=1)
    confusion = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    np.add.at(confusion, (labels, predictions), 1)
    return confusion_metrics(confusion)


def calibration_score(metrics: dict[str, object]) -> float:
    classes = metrics["classes"]
    assert isinstance(classes, list)
    recalls = [float(item["recall"]) for item in classes]
    falling = next(item for item in classes if item["class"] == "falling")
    return (
        float(metrics["macro_f1"])
        + 0.25 * float(metrics["accuracy"])
        + 0.20 * float(falling["recall"])
        + 0.10 * float(falling["f1"])
        + 0.15 * min(recalls)
    )


def optimize_bias(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    max_abs_bias: float,
    steps: Sequence[float],
) -> tuple[np.ndarray, dict[str, object], float]:
    bias = np.zeros(logits.shape[1], dtype=np.float32)
    metrics = metrics_from_logits(logits, labels)
    best_score = calibration_score(metrics)
    for step in steps:
        improved = True
        while improved:
            improved = False
            for class_index in range(logits.shape[1]):
                values = np.arange(
                    -max_abs_bias,
                    max_abs_bias + float(step) * 0.5,
                    float(step),
                )
                for value in values:
                    candidate = bias.copy()
                    candidate[class_index] = float(value)
                    candidate -= candidate.mean()
                    if float(np.max(np.abs(candidate))) > max_abs_bias + 1e-7:
                        continue
                    candidate_metrics = metrics_from_logits(logits + candidate, labels)
                    candidate_score = calibration_score(candidate_metrics)
                    candidate_norm = float(np.linalg.norm(candidate))
                    current_norm = float(np.linalg.norm(bias))
                    if candidate_score > best_score + 1e-9 or (
                        abs(candidate_score - best_score) <= 1e-9
                        and candidate_norm < current_norm - 1e-9
                    ):
                        bias = candidate
                        metrics = candidate_metrics
                        best_score = candidate_score
                        improved = True
    return bias, metrics, best_score


def collect_logits(
    model_path: Path,
    data_root: Path,
    rows: list[dict[str, str]],
    inference_profile: str,
) -> tuple[np.ndarray, np.ndarray]:
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_meta = session.get_inputs()[0]
    input_name = input_meta.name
    input_size = int(input_meta.shape[-1])
    views = review_inference_views(inference_profile)
    logits = []
    labels = []
    for row in rows:
        image_path = data_root / "frames" / row["image"]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"OpenCV cannot decode validation image: {image_path}")
        outputs = [
            np.asarray(
                session.run(
                    None,
                    {input_name: preprocess_review_roi(image, input_size, view)},
                )[0],
                dtype=np.float32,
            ).reshape(-1)
            for view in views
        ]
        logits.append(np.mean(outputs, axis=0, dtype=np.float32))
        labels.append(int(row["class_index"]))
    return np.stack(logits), np.asarray(labels, dtype=np.int64)


def patch_classifier_bias(
    source_model: Path,
    output_model: Path,
    bias_delta: np.ndarray,
) -> str:
    model = onnx.load(source_model)
    candidates = [
        initializer
        for initializer in model.graph.initializer
        if initializer.name.endswith("classifier.3.bias")
    ]
    if len(candidates) > 1:
        raise ValueError(
            "Expected one final classifier bias initializer, "
            f"found {[item.name for item in candidates]}"
        )
    if candidates:
        initializer = candidates[0]
        original = numpy_helper.to_array(initializer).astype(np.float32)
        if original.shape != bias_delta.shape:
            raise ValueError(
                f"Final bias shape {original.shape} does not match delta {bias_delta.shape}"
            )
        replacement = numpy_helper.from_array(
            original + bias_delta.astype(np.float32), initializer.name
        )
        initializer.CopyFrom(replacement)
        patched_name = initializer.name
    else:
        if len(model.graph.output) != 1:
            raise ValueError(
                "Output-bias fallback requires exactly one model output, "
                f"found {[item.name for item in model.graph.output]}"
            )
        output = model.graph.output[0]
        output_shape = output.type.tensor_type.shape.dim
        output_width = output_shape[-1].dim_value if output_shape else 0
        if output_width and output_width != bias_delta.shape[0]:
            raise ValueError(
                f"Model output width {output_width} does not match delta {bias_delta.shape}"
            )
        output_name = output.name
        producers = [
            node
            for node in model.graph.node
            if output_name in node.output
        ]
        if len(producers) != 1:
            raise ValueError(
                f"Expected one producer for model output {output_name!r}, "
                f"found {len(producers)}"
            )
        used_names = {
            name
            for node in model.graph.node
            for name in (*node.input, *node.output)
        } | {item.name for item in model.graph.initializer}
        base_internal_name = f"{output_name}_before_validation_bias"
        internal_name = base_internal_name
        suffix = 1
        while internal_name in used_names:
            internal_name = f"{base_internal_name}_{suffix}"
            suffix += 1
        base_bias_name = "fallguard.validation_logit_bias"
        bias_name = base_bias_name
        suffix = 1
        while bias_name in used_names:
            bias_name = f"{base_bias_name}_{suffix}"
            suffix += 1
        for index, name in enumerate(producers[0].output):
            if name == output_name:
                producers[0].output[index] = internal_name
        model.graph.initializer.append(
            numpy_helper.from_array(bias_delta.astype(np.float32), bias_name)
        )
        model.graph.node.append(
            helper.make_node(
                "Add",
                inputs=[internal_name, bias_name],
                outputs=[output_name],
                name="FallGuardValidationLogitBias",
            )
        )
        patched_name = bias_name
    metadata = model.metadata_props.add()
    metadata.key = "fallguard.validation_logit_bias"
    metadata.value = json.dumps([round(float(value), 6) for value in bias_delta])
    output_model.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, output_model)
    onnx.checker.check_model(onnx.load(output_model))
    return patched_name


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Calibrate and fuse classifier logit bias using validation data only"
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--inference-profile",
        choices=("single", "edge-dual-view", "edge-multiview"),
        required=True,
    )
    parser.add_argument("--max-abs-bias", type=float, default=0.75)
    parser.add_argument("--steps", type=float, nargs="+", default=(0.2, 0.1, 0.05, 0.025))
    parser.add_argument("--output-model", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    model_path = args.model.resolve()
    data_root = args.data_root.resolve()
    manifest_path = args.manifest.resolve()
    if args.max_abs_bias <= 0.0:
        raise ValueError("max-abs-bias must be positive")
    if not args.steps or any(step <= 0.0 for step in args.steps):
        raise ValueError("steps must contain positive values")
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    non_validation = [row["image"] for row in rows if not row["image"].startswith("val/")]
    if non_validation:
        raise ValueError(
            "Bias calibration accepts validation rows only; "
            f"first invalid image: {non_validation[0]}"
        )

    logits, labels = collect_logits(
        model_path, data_root, rows, args.inference_profile
    )
    before = metrics_from_logits(logits, labels)
    bias, after, score = optimize_bias(
        logits,
        labels,
        max_abs_bias=args.max_abs_bias,
        steps=args.steps,
    )
    output_model = args.output_model.resolve()
    initializer_name = patch_classifier_bias(model_path, output_model, bias)
    report: dict[str, Any] = {
        "schema_version": "fallguard-validation-bias-calibration-v1",
        "selection_split": "validation",
        "inference_profile": args.inference_profile,
        "sample_count": len(rows),
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "source_model": {
            "path": str(model_path),
            "sha256": sha256_file(model_path),
        },
        "output_model": {
            "path": str(output_model),
            "sha256": sha256_file(output_model),
        },
        "initializer": initializer_name,
        "bias_delta": [round(float(value), 6) for value in bias],
        "max_abs_bias": args.max_abs_bias,
        "search_steps": list(args.steps),
        "objective": {
            "formula": "macro_f1 + 0.25*accuracy + 0.20*falling_recall + 0.10*falling_f1 + 0.15*minimum_class_recall",
            "score": round(score, 6),
        },
        "before": before,
        "after": after,
    }
    report_path = args.report.resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
