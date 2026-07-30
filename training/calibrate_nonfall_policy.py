from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from fall_detection_mvp import REVIEW_CLASSES, nonfall_rejection_prediction
from training.calibrate_logit_bias import collect_logits, sha256_file
from training.train_classifier import confusion_metrics


FALLING_INDEX = len(REVIEW_CLASSES) - 1


def probabilities_from_logits(logits: np.ndarray) -> np.ndarray:
    if logits.ndim != 2 or logits.shape[1] != len(REVIEW_CLASSES):
        raise ValueError("logits must have shape [samples, 5]")
    shifted = logits.astype(np.float64) - np.max(logits, axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return (exponentials / exponentials.sum(axis=1, keepdims=True)).astype(
        np.float32
    )


def metrics_from_predictions(
    predictions: np.ndarray,
    labels: np.ndarray,
) -> dict[str, object]:
    confusion = np.zeros((len(REVIEW_CLASSES), len(REVIEW_CLASSES)), dtype=np.int64)
    np.add.at(confusion, (labels, predictions), 1)
    return confusion_metrics(confusion)


def policy_predictions(
    probabilities: np.ndarray,
    threshold: float,
) -> np.ndarray:
    return np.asarray(
        [
            nonfall_rejection_prediction(row, threshold)
            for row in probabilities
        ],
        dtype=np.int64,
    )


def falling_metrics(metrics: dict[str, object]) -> dict[str, object]:
    classes = metrics.get("classes")
    if not isinstance(classes, list):
        raise ValueError("metrics classes must be a list")
    for row in classes:
        if isinstance(row, dict) and row.get("class") == "falling":
            return row
    raise ValueError("metrics are missing falling")


def select_nonfall_threshold(
    probabilities: np.ndarray,
    labels: np.ndarray,
    minimum_falling_recall: float,
) -> tuple[float, dict[str, object]]:
    if not 0.0 < minimum_falling_recall <= 1.0:
        raise ValueError("minimum_falling_recall must be in (0, 1]")
    if probabilities.shape != (labels.size, len(REVIEW_CLASSES)):
        raise ValueError("probability and label shapes do not match")
    nonfall_probabilities = probabilities[:, :-1].sum(axis=1, dtype=np.float64)
    thresholds = np.unique(
        np.concatenate(
            (
                np.asarray((np.nextafter(0.0, 1.0),), dtype=np.float64),
                np.nextafter(nonfall_probabilities, np.inf),
                np.asarray((np.nextafter(1.0, 0.0),), dtype=np.float64),
            )
        )
    )
    best: tuple[tuple[float, float, float, float], float, dict[str, object]] | None = None
    for threshold in thresholds:
        if not 0.0 < threshold < 1.0:
            continue
        metrics = metrics_from_predictions(
            policy_predictions(probabilities, float(threshold)),
            labels,
        )
        recall = float(falling_metrics(metrics)["recall"])
        if recall + 1e-12 < minimum_falling_recall:
            continue
        rank = (
            float(metrics["accuracy"]),
            float(metrics["macro_f1"]),
            float(falling_metrics(metrics)["f1"]),
            -float(threshold),
        )
        if best is None or rank > best[0]:
            best = (rank, float(threshold), metrics)
    if best is None:
        raise RuntimeError("No threshold satisfies the falling-recall target")
    return best[1], best[2]


def portable_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(resolved)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Select a conservative non-fall rejection threshold on validation data"
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--inference-profile",
        choices=("single", "edge-dual-view", "edge-multiview"),
        required=True,
    )
    parser.add_argument("--minimum-falling-recall", type=float, default=0.90)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    model_path = args.model.resolve()
    data_root = args.data_root.resolve()
    manifest_path = args.manifest.resolve()
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    invalid = [row.get("image", "") for row in rows if not row.get("image", "").startswith("val/")]
    if invalid:
        raise ValueError(
            "Non-fall policy selection accepts validation rows only; "
            f"first invalid image: {invalid[0]}"
        )
    logits, labels = collect_logits(
        model_path,
        data_root,
        rows,
        args.inference_profile,
    )
    probabilities = probabilities_from_logits(logits)
    raw_predictions = np.argmax(probabilities, axis=1)
    before = metrics_from_predictions(raw_predictions, labels)
    threshold, after = select_nonfall_threshold(
        probabilities,
        labels,
        args.minimum_falling_recall,
    )
    before_falling = falling_metrics(before)
    after_falling = falling_metrics(after)
    report: dict[str, Any] = {
        "schema_version": "fallguard-nonfall-rejection-policy-v1",
        "selection_split": "validation",
        "inference_profile": args.inference_profile,
        "sample_count": len(rows),
        "manifest": portable_path(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "source_model": {
            "path": portable_path(model_path),
            "sha256": sha256_file(model_path),
            "size_bytes": model_path.stat().st_size,
        },
        "policy": "predict the best non-fall class only when aggregate P(non-fall) meets the threshold; otherwise predict falling",
        "minimum_validation_falling_recall": args.minimum_falling_recall,
        "nonfall_threshold": threshold,
        "before": before,
        "after": after,
        "validation_falling_false_negatives": {
            "before": int(before_falling["support"]) - int(
                round(float(before_falling["recall"]) * int(before_falling["support"]))
            ),
            "after": int(after_falling["support"]) - int(
                round(float(after_falling["recall"]) * int(after_falling["support"]))
            ),
        },
    }
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
