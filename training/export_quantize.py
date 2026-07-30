from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image
from torchvision import transforms

from training.train_classifier import (
    CLASS_NAMES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_model,
)
from training.classifier_model import (
    checkpoint_backbone,
    checkpoint_edge_fusion,
    checkpoint_uses_edge_prior,
    checkpoint_uses_targeted_auxiliary,
    describe_model,
)


def eval_transform(image_size: int):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def load_manifest(root: Path, split: str) -> List[Dict[str, str]]:
    with (root / f"{split}_manifest.csv").open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def stratified_rows(rows: List[Dict[str, str]], limit: int) -> List[Dict[str, str]]:
    grouped: Dict[int, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["class_index"])].append(row)
    selected = []
    offsets = {class_index: 0 for class_index in grouped}
    while len(selected) < limit:
        added = False
        for class_index in range(len(CLASS_NAMES)):
            candidates = grouped.get(class_index, [])
            offset = offsets.get(class_index, 0)
            if offset < len(candidates):
                selected.append(candidates[offset])
                offsets[class_index] = offset + 1
                added = True
                if len(selected) == limit:
                    break
        if not added:
            break
    return selected


def load_tensor(root: Path, row: Dict[str, str], transform) -> np.ndarray:
    with Image.open(root / "frames" / row["image"]) as image:
        tensor = transform(image.convert("RGB")).unsqueeze(0)
    return tensor.numpy().astype(np.float32)


class ManifestCalibrationReader(CalibrationDataReader):
    def __init__(
        self,
        root: Path,
        rows: List[Dict[str, str]],
        input_name: str,
        image_size: int,
    ) -> None:
        self.root = root
        self.rows = rows
        self.input_name = input_name
        self.transform = eval_transform(image_size)
        self.iterator: Iterable[Dict[str, np.ndarray]] | None = None

    def get_next(self):
        if self.iterator is None:
            self.iterator = iter(
                {self.input_name: load_tensor(self.root, row, self.transform)}
                for row in self.rows
            )
        return next(self.iterator, None)

    def rewind(self):
        self.iterator = None


def evaluate_model(
    model_path: Path,
    data_root: Path,
    rows: List[Dict[str, str]],
    image_size: int,
) -> Dict[str, float]:
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    transform = eval_transform(image_size)
    correct = 0
    latencies = []
    for row in rows:
        tensor = load_tensor(data_root, row, transform)
        started = time.perf_counter()
        logits = session.run(None, {input_name: tensor})[0]
        latencies.append((time.perf_counter() - started) * 1000.0)
        correct += int(int(np.argmax(logits, axis=1)[0]) == int(row["class_index"]))
    return {
        "accuracy": round(correct / max(len(rows), 1), 5),
        "latency_mean_ms": round(float(np.mean(latencies)), 3),
        "latency_p95_ms": round(float(np.percentile(latencies, 95)), 3),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export and INT8-quantize FallGuard model")
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("models/fall_mobilenetv3_small/best.pt")
    )
    parser.add_argument("--data", type=Path, default=Path("data/omnifall"))
    parser.add_argument("--output", type=Path, default=Path("models/fall_mobilenetv3_small"))
    parser.add_argument("--calibration-samples", type=int, default=320)
    parser.add_argument("--evaluation-samples", type=int, default=400)
    parser.add_argument("--max-accuracy-drop", type=float, default=0.03)
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Export and validate FP32 ONNX without reading calibration or test data",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    checkpoint_path = args.checkpoint.resolve()
    data_root = args.data.resolve()
    output_root = args.output.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    image_size = int(checkpoint.get("image_size", 224))
    model = build_model(
        len(CLASS_NAMES),
        pretrained=False,
        edge_prior=checkpoint_uses_edge_prior(checkpoint),
        edge_fusion=checkpoint_edge_fusion(checkpoint),
        backbone_name=checkpoint_backbone(checkpoint),
        targeted_auxiliary_head=checkpoint_uses_targeted_auxiliary(checkpoint),
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    fp32_path = output_root / "fall_classifier_fp32.onnx"
    dummy = torch.zeros(1, 3, image_size, image_size)
    torch.onnx.export(
        model,
        dummy,
        fp32_path,
        input_names=["images"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(fp32_path))

    if args.export_only:
        report = {
            "classes": CLASS_NAMES,
            "model_config": describe_model(model),
            "input_shape": [1, 3, image_size, image_size],
            "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
            "export_only": True,
            "fp32": {
                "path": str(fp32_path),
                "size_mb": round(fp32_path.stat().st_size / 1024**2, 3),
                "onnx_checker_passed": True,
            },
        }
        (output_root / "export_only_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    preprocessed_path = output_root / "fall_classifier_fp32_preprocessed.onnx"
    quant_pre_process(fp32_path, preprocessed_path)
    onnx.checker.check_model(onnx.load(preprocessed_path))

    calibration_rows = stratified_rows(
        load_manifest(data_root, "val"), args.calibration_samples
    )
    calibration_session = ort.InferenceSession(
        str(preprocessed_path), providers=["CPUExecutionProvider"]
    )
    input_name = calibration_session.get_inputs()[0].name
    int8_path = output_root / "fall_classifier_int8.onnx"
    quantize_static(
        model_input=str(preprocessed_path),
        model_output=str(int8_path),
        calibration_data_reader=ManifestCalibrationReader(
            data_root, calibration_rows, input_name, image_size
        ),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=CalibrationMethod.MinMax,
        extra_options={"ActivationSymmetric": True, "WeightSymmetric": True},
    )
    onnx.checker.check_model(onnx.load(int8_path))

    test_rows = load_manifest(data_root, "test")[: args.evaluation_samples]
    report = {
        "classes": CLASS_NAMES,
        "model_config": describe_model(model),
        "input_shape": [1, 3, image_size, image_size],
        "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
        "fp32": {
            "path": str(fp32_path),
            "size_mb": round(fp32_path.stat().st_size / 1024**2, 3),
            **evaluate_model(fp32_path, data_root, test_rows, image_size),
        },
        "int8": {
            "path": str(int8_path),
            "size_mb": round(int8_path.stat().st_size / 1024**2, 3),
            **evaluate_model(int8_path, data_root, test_rows, image_size),
        },
    }
    report["accuracy_drop"] = round(
        float(report["fp32"]["accuracy"]) - float(report["int8"]["accuracy"]), 5
    )
    accepted = float(report["accuracy_drop"]) <= args.max_accuracy_drop
    report["int8"]["accepted"] = accepted
    report["int8"]["max_accuracy_drop"] = args.max_accuracy_drop
    if not accepted:
        rejected_path = output_root / "fall_classifier_int8_rejected.onnx"
        if rejected_path.exists():
            rejected_path.unlink()
        int8_path.replace(rejected_path)
        report["int8"]["path"] = str(rejected_path)
        report["deployment_model"] = str(fp32_path)
        report["deployment_precision"] = "FP32 input / automatic BF16 on Ryzen AI NPU"
    else:
        report["deployment_model"] = str(int8_path)
        report["deployment_precision"] = "INT8"
    (output_root / "export_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
