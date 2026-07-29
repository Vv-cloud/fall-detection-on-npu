from __future__ import annotations

import copy
import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto, helper

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.npu_acceptance import audit_evidence, main
from evaluation.classifier_accuracy import (
    confusion_metrics,
    verify_preparation_report,
)
from evaluation.event_metrics import EvaluationConfig, evaluate_dataset
from training.image_artifacts import write_jpeg_verified
from training.omnifall_archive import (
    OFFICIAL_METADATA_REVISION,
    OFFICIAL_METADATA_SHA256,
)
from training.prepare_roi_dataset import (
    ROI_PREPARATION_REPORT_NAME,
    convert_dataset,
)


TEST_ARCHIVE_BYTES = b"fallguard-test-archive"
TEST_ARCHIVE_SHA256 = hashlib.sha256(TEST_ARCHIVE_BYTES).hexdigest()
TEST_METADATA_BYTES = {
    path: f"fallguard-test-metadata:{path}\n".encode("utf-8")
    for path in OFFICIAL_METADATA_SHA256
}
TEST_METADATA_SHA256 = {
    path: hashlib.sha256(payload).hexdigest()
    for path, payload in TEST_METADATA_BYTES.items()
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: dict) -> str:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return _sha256(path)


def _write_minimal_onnx(path: Path) -> None:
    """生成包含一个真实参数的最小合法 ONNX，供参数量交叉核对使用。"""

    weight = helper.make_tensor("weight", TensorProto.FLOAT, [1], [1.0])
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1])
    graph = helper.make_graph(
        [helper.make_node("Identity", ["weight"], ["output"])],
        "npu-acceptance-fixture",
        [],
        [output],
        [weight],
    )
    model = helper.make_model(
        graph,
        producer_name="fallguard-tests",
        opset_imports=[helper.make_opsetid("", 13)],
    )
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def _class_coverage(counts: tuple[int, int, int, int, int]) -> dict:
    return {
        name: {
            "available_segments": count,
            "selected_segments": count,
            "written_samples": count,
            "unique_videos": count,
            "target_max": 160,
            "coverage_status": "PASS",
            "low_support_expected_available": None,
        }
        for name, count in zip(
            ("standing", "bending", "sitting", "lying", "falling"),
            counts,
        )
    }


def _classifier_report(
    model_sha256: str,
    manifest_path: Path,
    preparation_path: Path,
) -> dict:
    matrix = [
        [160, 0, 0, 0, 0],
        [0, 160, 0, 0, 0],
        [0, 0, 160, 0, 0],
        [0, 0, 0, 160, 0],
        [0, 0, 0, 0, 160],
    ]
    coverage = _class_coverage((160, 160, 160, 160, 160))
    preparation_payload = json.loads(
        preparation_path.read_text(encoding="utf-8")
    )
    return {
        "schema_version": "fallguard-classifier-accuracy-v1",
        "dataset_kind": "full-frame",
        "model": {
            "sha256": model_sha256,
            "classes": ["standing", "bending", "sitting", "lying", "falling"],
        },
        "dataset": {
            "root": ".",
            "manifest": manifest_path.name,
            "manifest_sha256": _sha256(manifest_path),
            "manifest_samples": 800,
            "evaluated_samples": 800,
            "limited": False,
            "image_hashes_verified": 800,
            "all_evaluated_image_hashes_verified": True,
        },
        "dataset_preparation": {
            "path": preparation_path.name,
            "sha256": _sha256(preparation_path),
            "schema_version": "phasefall-omnifall-preparation-v1",
            "split": "test",
            "manifest_verified": True,
            "coverage_verified": True,
            "formal_eligible": True,
            "class_coverage": coverage,
            "low_support_exceptions": {},
            "archive": preparation_payload["dataset"]["archive"],
            "metadata": preparation_payload["dataset"]["metadata"],
        },
        "metrics": confusion_metrics(np.asarray(matrix, dtype=np.int64)),
    }


def _refresh_classifier_metrics(classifier: dict) -> None:
    matrix = classifier["metrics"]["confusion_matrix"]
    classifier["metrics"] = confusion_metrics(
        np.asarray(matrix, dtype=np.int64)
    )


def _write_classifier_inputs(
    manifest_path: Path,
    preparation_path: Path,
    counts: tuple[int, int, int, int, int],
    *,
    coverage: dict | None = None,
    low_support_exceptions: dict | None = None,
) -> None:
    rows = ["image,image_sha256,class_index\n"]
    frames_root = manifest_path.parent / "frames"
    for class_index, count in enumerate(counts):
        for sample in range(count):
            image = f"test/{class_index}-{sample}.jpg.bin"
            image_path = frames_root / image
            image_path.parent.mkdir(parents=True, exist_ok=True)
            payload = f"fake-jpeg:{image}\n".encode("utf-8")
            if not image_path.is_file():
                image_path.write_bytes(payload)
            rows.append(
                f"{image},{hashlib.sha256(payload).hexdigest()},"
                f"{class_index}\n"
            )
    manifest_path.write_text("".join(rows), encoding="utf-8")
    coverage = coverage or _class_coverage(counts)
    total = sum(counts)
    archive_path = preparation_path.parent / "dataset_archive.tar"
    if not archive_path.is_file():
        archive_path.write_bytes(TEST_ARCHIVE_BYTES)
    for relative_path, payload in TEST_METADATA_BYTES.items():
        metadata_path = preparation_path.parent / relative_path
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        if not metadata_path.is_file():
            metadata_path.write_bytes(payload)
    path_set_hash = "e" * 64
    _write_json(
        preparation_path,
        {
            "schema_version": "phasefall-omnifall-preparation-v1",
            "dataset": {
                "formal_eligible": True,
                "revision": OFFICIAL_METADATA_REVISION,
                "archive": {
                    "path": archive_path.name,
                    "size_bytes": archive_path.stat().st_size,
                    "sha256": _sha256(archive_path),
                    "video_count": 12_000,
                    "official_size_verified": True,
                    "official_sha256_verified": True,
                    "formal_eligible": True,
                    "metadata_coverage": {
                        "complete": True,
                        "expected_video_count": 12_000,
                        "matched_video_count": 12_000,
                        "path_set_sha256_match": True,
                        "expected_video_paths_sha256": path_set_hash,
                        "archive_video_paths_sha256": path_set_hash,
                    },
                    "metadata_contract": {
                        "verified": True,
                        "total_video_count": 12_000,
                        "split_video_counts": {
                            "train": 9_600,
                            "val": 1_200,
                            "test": 1_200,
                        },
                    },
                },
                "metadata": [
                    {
                        "path": path,
                        "sha256": digest,
                        "expected_sha256": digest,
                        "official_sha256_verified": True,
                    }
                    for path, digest in TEST_METADATA_SHA256.items()
                ],
            },
            "configuration": {
                "low_support_exceptions": low_support_exceptions or {}
            },
            "splits": {
                "test": {
                    "manifest": manifest_path.name,
                    "manifest_sha256": _sha256(manifest_path),
                    "selected_segments": total,
                    "written_samples": total,
                    "failures": 0,
                    "class_coverage": coverage,
                }
            },
        },
    )


def _sync_classifier_inputs(
    paths: dict[str, Path],
    classifier: dict,
    counts: tuple[int, int, int, int, int],
) -> None:
    preparation = classifier["dataset_preparation"]
    _write_classifier_inputs(
        paths["classifier_manifest"],
        paths["classifier_preparation"],
        counts,
        coverage=preparation["class_coverage"],
        low_support_exceptions=preparation.get("low_support_exceptions", {}),
    )
    classifier["dataset"]["manifest_sha256"] = _sha256(
        paths["classifier_manifest"]
    )
    classifier["dataset"]["image_hashes_verified"] = sum(counts)
    classifier["dataset"]["all_evaluated_image_hashes_verified"] = True
    preparation["sha256"] = _sha256(paths["classifier_preparation"])


def _event_section(
    events: int,
    negative_duration_s: float,
    negative_videos: int,
) -> dict:
    matches = [
        {
            "ground_truth_event_id": f"gt-{index}",
            "prediction_event_id": f"pred-{index}",
            "delay_s": 0.5,
        }
        for index in range(events)
    ]
    return {
        "counts": {
            "tp": events,
            "fp": 0,
            "fn": 0,
            "ground_truth_events": events,
            "predicted_events": events,
            "negative_videos": negative_videos,
            "false_alarms_on_negative_videos": 0,
        },
        "metrics": {
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
            "false_alarms_per_hour": 0.0,
            "ttd_median_s": 0.5,
            "ttd_p95_s": 0.5,
            "total_duration_s": negative_duration_s + events * 10.0,
            "negative_duration_s": negative_duration_s,
        },
        "matches": matches,
        "unmatched_predictions": [],
        "unmatched_ground_truth": [],
    }


def _event_report(
    model_path: Path,
    manifest_path: Path,
    ground_truth_path: Path,
    predictions_path: Path,
) -> dict:
    model_sha256 = _sha256(model_path)
    manifest_sha256 = _sha256(manifest_path)
    ground_truth = json.loads(ground_truth_path.read_text(encoding="utf-8"))
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    return evaluate_dataset(
        ground_truth,
        predictions,
        EvaluationConfig(),
        evidence={
            "ground_truth": {
                "path": ground_truth_path.name,
                "sha256": _sha256(ground_truth_path),
                "schema_version": "fallguard-events-v1",
            },
            "predictions": {
                "path": predictions_path.name,
                "sha256": _sha256(predictions_path),
                "schema_version": "fallguard-predictions-v1",
                "failures_count": 0,
            },
            "input_manifest": {
                "path": manifest_path.name,
                "sha256": manifest_sha256,
            },
            "model": {
                "path": model_path.name,
                "sha256": model_sha256,
            },
        },
    )


def _complete_evidence(root: Path) -> tuple[dict, dict[str, Path]]:
    source_model = root / "source.onnx"
    deployed_model = root / "deployed.bin"
    operator_report = root / "operators.json"
    profiler_log = root / "profiler.log"
    _write_minimal_onnx(source_model)
    deployed_model.write_bytes(b"deployed-model")
    source_hash = _sha256(source_model)
    _write_json(
        operator_report,
        {
            "schema_version": "fallguard-npu-operator-allocation-v1",
            "model_sha256": source_hash,
            "device_name": "test-board",
            "chip": "test-npu",
            "runtime_kind": "onnxruntime",
            "runtime_backend": "CANNExecutionProvider",
            "npu_operator_count": 42,
            "cpu_fallback_operator_count": 0,
        },
    )
    _write_json(
        profiler_log,
        {
            "schema_version": "fallguard-npu-profiler-v1",
            "model_sha256": source_hash,
            "device_name": "test-board",
            "chip": "test-npu",
            "runtime_kind": "onnxruntime",
            "runtime_backend": "CANNExecutionProvider",
            "input_resolution": "1920x1080",
            "warmup_runs": 20,
            "measured_runs": 200,
            "end_to_end_p95_ms": 100.0,
            "npu_peak_storage_bytes": 20_000_000,
        },
    )

    event_manifest = root / "event_manifest.json"
    ground_truth = root / "ground_truth.json"
    predictions = root / "predictions.json"
    ground_truth_videos: list[dict] = []
    prediction_videos: list[dict] = []
    for domain, event_count in (("rgb", 30), ("ir", 20)):
        for index in range(event_count):
            video_id = f"{domain}-positive-{index}"
            event_id = f"{video_id}-fall"
            ground_truth_videos.append(
                {
                    "video_id": video_id,
                    "domain": domain,
                    "duration_s": 10.0,
                    "events": [
                        {
                            "event_id": event_id,
                            "start_s": 1.0,
                            "end_s": 2.0,
                        }
                    ],
                }
            )
            prediction_videos.append(
                {
                    "video_id": video_id,
                    "events": [
                        {
                            "event_id": f"{event_id}-prediction",
                            "alarm_s": 1.5,
                            "final_state": "CONFIRMED",
                        }
                    ],
                }
            )
        ground_truth_videos.extend(
            {
                "video_id": f"{domain}-negative-{index}",
                "domain": domain,
                "duration_s": 3600.0,
                "events": [],
            }
            for index in range(5)
        )
        prediction_videos.extend(
            {
                "video_id": f"{domain}-negative-{index}",
                "events": [],
            }
            for index in range(5)
        )
    _write_json(
        event_manifest,
        {
            "schema_version": "fallguard-input-manifest-v1",
            "videos": [
                {"video_id": video["video_id"]} for video in ground_truth_videos
            ],
        },
    )
    _write_json(
        ground_truth,
        {
            "schema_version": "fallguard-events-v1",
            "videos": ground_truth_videos,
        },
    )
    ir_source_report = root / "ir_source.json"
    _write_json(
        ir_source_report,
        {
            "schema_version": "fallguard-ir-source-v1",
            "domain": "ir",
            "capture_type": "real",
            "sensor_model": "test-ir-camera",
            "source_videos": 25,
            "ground_truth_sha256": _sha256(ground_truth),
            "input_manifest_sha256": _sha256(event_manifest),
        },
    )
    _write_json(
        predictions,
        {
            "schema_version": "fallguard-predictions-v1",
            "input_manifest": {
                "path": event_manifest.name,
                "sha256": _sha256(event_manifest),
                "videos": len(ground_truth_videos),
            },
            "model": {
                "path": source_model.name,
                "sha256": source_hash,
            },
            "failures": [],
            "videos": prediction_videos,
        },
    )
    classifier_path = root / "classifier.json"
    classifier_manifest = root / "classifier_test_manifest.csv"
    classifier_preparation = root / "classifier_preparation.json"
    _write_classifier_inputs(
        classifier_manifest,
        classifier_preparation,
        (160, 160, 160, 160, 160),
    )
    event_path = root / "event.json"
    classifier_hash = _write_json(
        classifier_path,
        _classifier_report(
            source_hash,
            classifier_manifest,
            classifier_preparation,
        ),
    )
    event_hash = _write_json(
        event_path,
        _event_report(source_model, event_manifest, ground_truth, predictions),
    )
    engineering_report = root / "engineering.json"
    _write_json(
        engineering_report,
        {
            "schema_version": "fallguard-engineering-evidence-v1",
            "tests": {"total": 60, "failed": 0, "errors": 0},
            "checks": {
                "self_test": True,
                "smoke_test": True,
                "onnx_integration": True,
                "submission_manifest": True,
                "consistency_audit": True,
            },
            "commit_sha": "f" * 40,
        },
    )
    evidence = {
        "target": {
            "device_name": "test-board",
            "chip": "test-npu",
            "sdk_version": "1.0",
        },
        "execution": {
            "runtime_kind": "onnxruntime",
            "selected_provider": "CANNExecutionProvider",
            "cpu_fallback_allowed": False,
            "session_providers": ["CANNExecutionProvider"],
            "operator_allocation_report": operator_report.name,
            "operator_allocation_report_sha256": _sha256(operator_report),
        },
        "model": {
            "parameters": 1,
            "fp32_size_bytes": source_model.stat().st_size,
            "source_model_path": source_model.name,
            "source_model_sha256": source_hash,
            "deployed_artifact_path": deployed_model.name,
            "deployed_artifact_size_bytes": deployed_model.stat().st_size,
            "deployed_artifact_sha256": _sha256(deployed_model),
        },
        "performance": {
            "input_resolution": "1920x1080",
            "warmup_runs": 20,
            "measured_runs": 200,
            "end_to_end_p95_ms": 100.0,
            "npu_peak_storage_bytes": 20_000_000,
            "vendor_profiler_log": profiler_log.name,
            "vendor_profiler_log_sha256": _sha256(profiler_log),
        },
        "accuracy": {
            "classifier_report": classifier_path.name,
            "classifier_report_sha256": classifier_hash,
            "event_report": event_path.name,
            "event_report_sha256": event_hash,
            "domain_evidence": {
                "rgb": {"capture_type": "real"},
                "ir": {
                    "capture_type": "real",
                    "metadata_report": ir_source_report.name,
                    "metadata_report_sha256": _sha256(ir_source_report),
                },
            },
        },
        "quantization": {"applied": False},
        "engineering": {
            "report": engineering_report.name,
            "report_sha256": _sha256(engineering_report),
        },
    }
    return evidence, {
        "classifier": classifier_path,
        "classifier_manifest": classifier_manifest,
        "classifier_preparation": classifier_preparation,
        "classifier_archive": classifier_preparation.parent / "dataset_archive.tar",
        "event": event_path,
        "operator": operator_report,
        "profiler": profiler_log,
        "source": source_model,
        "deployed": deployed_model,
        "manifest": event_manifest,
        "ground_truth": ground_truth,
        "ir_source": ir_source_report,
        "predictions": predictions,
        "engineering": engineering_report,
    }


def _replace_classifier_with_formal_roi(
    root: Path,
    evidence: dict,
    paths: dict[str, Path],
) -> dict[str, Path]:
    """用五个低支持样本构造可逐图重放的正式 ROI 验收证据。"""

    source_root = root / "roi_source"
    output_root = root / "roi_output"
    source_manifest = source_root / "test_manifest.csv"
    source_preparation = source_root / "preparation_report.json"
    bbox_manifest = root / "roi_boxes.csv"
    bbox_report = root / "roi_boxes.report.json"
    detector_report = root / "person_detections.report.json"
    bbox_model_sha256 = "a" * 64
    source_root.mkdir(parents=True, exist_ok=True)
    class_names = ("standing", "bending", "sitting", "lying", "falling")
    manifest_rows: list[dict[str, object]] = []
    bbox_rows: list[dict[str, object]] = []
    for class_index, class_name in enumerate(class_names):
        image = f"test/{class_name}/sample.jpg.bin"
        image_path = source_root / "frames" / image
        image_path.parent.mkdir(parents=True, exist_ok=True)
        frame = np.full(
            (24, 32, 3),
            30 + class_index * 20,
            dtype=np.uint8,
        )
        write_jpeg_verified(image_path, frame, 90)
        manifest_rows.append(
            {
                "image": image,
                "image_sha256": _sha256(image_path),
                "class_index": class_index,
                "class_name": class_name,
            }
        )
        bbox_rows.append(
            {
                "image": image,
                "x": 0.1,
                "y": 0.1,
                "w": 0.8,
                "h": 0.8,
                "confidence": 0.9,
                "track_id": str(class_index),
                "bbox_source": "fixture-person-detector",
                "bbox_source_version": "1.0",
                "bbox_model_sha256": bbox_model_sha256,
            }
        )
    with source_manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "image",
                "image_sha256",
                "class_index",
                "class_name",
            ),
        )
        writer.writeheader()
        writer.writerows(manifest_rows)
    with bbox_manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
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
            ),
        )
        writer.writeheader()
        writer.writerows(bbox_rows)
    _write_json(
        detector_report,
        {
            "schema_version": "phasefall-person-detection-v1",
            "formal_eligible": True,
            "model": {"sha256": bbox_model_sha256},
        },
    )
    _write_json(
        bbox_report,
        {
            "schema_version": "omnifall-detector-bbox-v1",
            "formal_eligible": True,
            "detector": "fixture-person-detector",
            "detector_version": "1.0",
            "model_sha256": bbox_model_sha256,
            "output_manifest": bbox_manifest.name,
            "output_manifest_sha256": _sha256(bbox_manifest),
            "box_count": len(bbox_rows),
            "expected_image_count": len(manifest_rows),
            "covered_image_count": len(manifest_rows),
            "missing_image_count": 0,
            "missing_rate": 0.0,
            "coverage": {
                "expected_images": len(manifest_rows),
                "covered_images": len(manifest_rows),
                "missing_images": 0,
                "missing_rate": 0.0,
            },
            "detector_report": {
                "path": detector_report.name,
                "sha256": _sha256(detector_report),
                "schema_version": "phasefall-person-detection-v1",
            },
        },
    )

    archive_path = source_root / "dataset_archive.tar"
    archive_path.write_bytes(TEST_ARCHIVE_BYTES)
    for relative_path, payload in TEST_METADATA_BYTES.items():
        metadata_path = source_root / relative_path
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_bytes(payload)
    exceptions = {
        class_name: {"test": 1}
        for class_name in class_names
    }
    coverage = {
        class_name: {
            "available_segments": 1,
            "selected_segments": 1,
            "written_samples": 1,
            "unique_videos": 1,
            "target_max": 160,
            "coverage_status": "LOW_SUPPORT",
            "low_support_expected_available": 1,
        }
        for class_name in class_names
    }
    path_set_hash = "e" * 64
    _write_json(
        source_preparation,
        {
            "schema_version": "phasefall-omnifall-preparation-v1",
            "dataset": {
                "formal_eligible": True,
                "revision": OFFICIAL_METADATA_REVISION,
                "archive": {
                    "path": archive_path.name,
                    "size_bytes": archive_path.stat().st_size,
                    "sha256": _sha256(archive_path),
                    "video_count": 12_000,
                    "official_size_verified": True,
                    "official_sha256_verified": True,
                    "formal_eligible": True,
                    "metadata_coverage": {
                        "complete": True,
                        "expected_video_count": 12_000,
                        "matched_video_count": 12_000,
                        "path_set_sha256_match": True,
                        "expected_video_paths_sha256": path_set_hash,
                        "archive_video_paths_sha256": path_set_hash,
                    },
                    "metadata_contract": {
                        "verified": True,
                        "total_video_count": 12_000,
                        "split_video_counts": {
                            "train": 9_600,
                            "val": 1_200,
                            "test": 1_200,
                        },
                    },
                },
                "metadata": [
                    {
                        "path": path,
                        "sha256": digest,
                        "expected_sha256": digest,
                        "official_sha256_verified": True,
                    }
                    for path, digest in TEST_METADATA_SHA256.items()
                ],
            },
            "configuration": {
                "low_support_exceptions": exceptions,
            },
            "splits": {
                "test": {
                    "manifest": source_manifest.name,
                    "manifest_sha256": _sha256(source_manifest),
                    "selected_segments": 5,
                    "written_samples": 5,
                    "failures": 0,
                    "class_coverage": coverage,
                }
            },
        },
    )
    convert_dataset(
        data_root=source_root,
        bbox_manifest=bbox_manifest,
        output_root=output_root,
        source_preparation_report=source_preparation,
        bbox_report=bbox_report,
        splits=("test",),
        roi_size=16,
    )
    derived_preparation = output_root / ROI_PREPARATION_REPORT_NAME
    derived_manifest = output_root / "test_manifest.csv"
    preparation_evidence = verify_preparation_report(
        derived_preparation,
        derived_manifest,
        _sha256(derived_manifest),
        5,
        {class_name: 1 for class_name in class_names},
    )

    classifier = json.loads(paths["classifier"].read_text(encoding="utf-8"))
    classifier["dataset_kind"] = "roi"
    classifier["dataset"].update(
        {
            "root": str(output_root.relative_to(root)),
            "manifest": str(derived_manifest.relative_to(root)),
            "manifest_sha256": _sha256(derived_manifest),
            "manifest_samples": 5,
            "evaluated_samples": 5,
            "limited": False,
            "image_hashes_verified": 5,
            "all_evaluated_image_hashes_verified": True,
        }
    )
    preparation_evidence["path"] = str(
        derived_preparation.relative_to(root)
    )
    preparation_evidence["sha256"] = _sha256(derived_preparation)
    classifier["dataset_preparation"] = preparation_evidence
    classifier["metrics"] = confusion_metrics(
        np.eye(5, dtype=np.int64)
    )
    _write_json(paths["classifier"], classifier)
    evidence["accuracy"]["classifier_report_sha256"] = _sha256(
        paths["classifier"]
    )
    return {
        "source_preparation": source_preparation,
        "source_manifest": source_manifest,
        "derived_preparation": derived_preparation,
        "derived_manifest": derived_manifest,
        "bbox_manifest": bbox_manifest,
        "bbox_report": bbox_report,
        "detector_report": detector_report,
        "output_root": output_root,
    }


def _named_check(report: dict, name: str) -> dict:
    return next(item for item in report["checks"] if item["name"] == name)


@patch(
    "evaluation.npu_acceptance.OFFICIAL_ARCHIVE_SIZE_BYTES",
    len(TEST_ARCHIVE_BYTES),
)
@patch(
    "evaluation.npu_acceptance.OFFICIAL_ARCHIVE_SHA256",
    TEST_ARCHIVE_SHA256,
)
@patch(
    "evaluation.npu_acceptance.OFFICIAL_METADATA_SHA256",
    TEST_METADATA_SHA256,
)
@patch(
    "evaluation.classifier_accuracy.OFFICIAL_ARCHIVE_SIZE_BYTES",
    len(TEST_ARCHIVE_BYTES),
)
@patch(
    "evaluation.classifier_accuracy.OFFICIAL_ARCHIVE_SHA256",
    TEST_ARCHIVE_SHA256,
)
@patch(
    "evaluation.classifier_accuracy.OFFICIAL_METADATA_SHA256",
    TEST_METADATA_SHA256,
)
class NpuAcceptanceTests(unittest.TestCase):
    def test_完整边界证据通过且部署产物大小独立于官方存储门槛(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, _ = _complete_evidence(root)

            report = audit_evidence(evidence, base_dir=root)

            self.assertEqual(report["status"], "PASS")
            self.assertEqual(report["schema_version"], "fallguard-release-acceptance-v2")
            self.assertEqual(report["summary"]["blocked"], 0)
            self.assertEqual(_named_check(report, "部署产物大小一致性")["status"], "PASS")
            self.assertEqual(
                _named_check(report, "NPU profiler 峰值存储")["status"],
                "PASS",
            )

    def test_roi派生准备报告可通过双schema门禁(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, paths = _complete_evidence(root)
            _replace_classifier_with_formal_roi(
                root,
                evidence,
                paths,
            )

            report = audit_evidence(evidence, base_dir=root)

            self.assertEqual(report["status"], "PASS")
            self.assertEqual(
                _named_check(report, "ROI 源 preparation report")[
                    "status"
                ],
                "PASS",
            )

    def test_超大ROI扩边值只会产生FAIL而不会令审计崩溃(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, paths = _complete_evidence(root)
            roi_paths = _replace_classifier_with_formal_roi(
                root,
                evidence,
                paths,
            )
            derived_path = roi_paths["derived_preparation"]
            derived = json.loads(derived_path.read_text(encoding="utf-8"))
            derived["roi"]["margin"] = 10**400
            _write_json(derived_path, derived)
            classifier = json.loads(
                paths["classifier"].read_text(encoding="utf-8")
            )
            classifier["dataset_preparation"]["sha256"] = _sha256(
                derived_path
            )
            _write_json(paths["classifier"], classifier)
            evidence["accuracy"]["classifier_report_sha256"] = _sha256(
                paths["classifier"]
            )

            report = audit_evidence(evidence, base_dir=root)

            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(
                _named_check(report, "分类 preparation 独立复核")["status"],
                "FAIL",
            )
            json.dumps(report, allow_nan=False)

    def test_伪造正式布尔值不能绕过官方归档常量(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, paths = _complete_evidence(root)
            paths["classifier_archive"].write_bytes(
                b"non-official-test-archive"
            )
            preparation = json.loads(
                paths["classifier_preparation"].read_text(encoding="utf-8")
            )
            archive = preparation["dataset"]["archive"]
            archive["size_bytes"] = paths["classifier_archive"].stat().st_size
            archive["sha256"] = _sha256(paths["classifier_archive"])
            archive["formal_eligible"] = True
            archive["official_size_verified"] = True
            archive["official_sha256_verified"] = True
            _write_json(paths["classifier_preparation"], preparation)
            classifier = json.loads(
                paths["classifier"].read_text(encoding="utf-8")
            )
            classifier["dataset_preparation"]["sha256"] = _sha256(
                paths["classifier_preparation"]
            )
            classifier["dataset_preparation"]["archive"] = archive
            _write_json(paths["classifier"], classifier)
            evidence["accuracy"]["classifier_report_sha256"] = _sha256(
                paths["classifier"]
            )

            report = audit_evidence(evidence, base_dir=root)

            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(
                _named_check(report, "分类官方数据身份")["status"],
                "FAIL",
            )

    def test_metadata实文件哈希不一致时拒绝验收(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, _ = _complete_evidence(root)
            metadata_path = root / next(iter(TEST_METADATA_BYTES))
            metadata_path.write_bytes(b"tampered-metadata")

            report = audit_evidence(evidence, base_dir=root)

            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(
                _named_check(report, "分类 metadata 实文件")["status"],
                "FAIL",
            )

    def test_旧分类报告缺少逐图哈希统计时不能通过(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, paths = _complete_evidence(root)
            classifier = json.loads(
                paths["classifier"].read_text(encoding="utf-8")
            )
            classifier["dataset"].pop("image_hashes_verified")
            classifier["dataset"].pop(
                "all_evaluated_image_hashes_verified"
            )
            _write_json(paths["classifier"], classifier)
            evidence["accuracy"]["classifier_report_sha256"] = _sha256(
                paths["classifier"]
            )

            report = audit_evidence(evidence, base_dir=root)

            self.assertNotEqual(report["status"], "PASS")
            self.assertEqual(
                _named_check(report, "分类图片哈希复算证据")["status"],
                "BLOCKED",
            )

    def test_分类图片内容与manifest哈希不一致时拒绝验收(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, _ = _complete_evidence(root)
            (root / "frames/test/0-0.jpg.bin").write_bytes(b"tampered-image")

            report = audit_evidence(evidence, base_dir=root)

            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(
                _named_check(report, "分类 manifest 内容")["status"],
                "FAIL",
            )

    def test_分类manifest图片路径别名在计数前被拒绝(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, paths = _complete_evidence(root)
            content = paths["classifier_manifest"].read_text(encoding="utf-8")
            paths["classifier_manifest"].write_text(
                content.replace("test/0-1.jpg.bin", "test/./0-0.jpg.bin", 1),
                encoding="utf-8",
            )

            report = audit_evidence(evidence, base_dir=root)

            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(
                _named_check(report, "分类 manifest 内容")["status"],
                "FAIL",
            )

    def test_缺少证据为blocked而不是误报pass(self) -> None:
        report = audit_evidence(
            {
                "execution": {"cpu_fallback_allowed": False},
                "model": {
                    "parameters": 1_522_981,
                    "fp32_size_bytes": 6_101_539,
                },
            }
        )
        self.assertEqual(report["status"], "BLOCKED")
        self.assertGreater(report["summary"]["blocked"], 0)
        self.assertEqual(report["summary"]["fail"], 0)

    def test_官方十进制边界和1080p边界越界为fail(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, _ = _complete_evidence(root)
            evidence["model"]["fp32_size_bytes"] = 80_000_001
            evidence["performance"]["input_resolution"] = "1919x1080"
            evidence["performance"]["end_to_end_p95_ms"] = 100.000001
            evidence["performance"]["npu_peak_storage_bytes"] = 20_000_001

            report = audit_evidence(evidence, base_dir=root)

            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(_named_check(report, "FP32 总参数体积")["status"], "FAIL")
            self.assertEqual(_named_check(report, "1080P 输入分辨率")["status"], "FAIL")
            self.assertEqual(_named_check(report, "1080P 端到端 p95")["status"], "FAIL")
            self.assertEqual(_named_check(report, "NPU profiler 峰值存储")["status"], "FAIL")

    def test_cpu回退和缺少npu算子证据不能通过(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, _ = _complete_evidence(root)
            evidence["execution"]["cpu_fallback_allowed"] = True
            evidence["execution"]["session_providers"].append("CPUExecutionProvider")
            evidence["execution"]["operator_allocation_report"] = None
            evidence["execution"]["operator_allocation_report_sha256"] = None

            report = audit_evidence(evidence, base_dir=root)

            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(_named_check(report, "禁止 CPU 回退")["status"], "FAIL")
            self.assertEqual(_named_check(report, "实际会话 Provider")["status"], "FAIL")
            self.assertEqual(_named_check(report, "NPU 算子分配报告文件")["status"], "BLOCKED")

    def test_厂商原生runtime证据可替代onnx_provider(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, paths = _complete_evidence(root)
            evidence["execution"].pop("selected_provider")
            evidence["execution"].pop("session_providers")
            evidence["execution"]["runtime_kind"] = "native"
            evidence["execution"]["native_runtime"] = {
                "name": "AscendCL",
                "version": "1.0",
                "device": "0",
                "execution_trace": paths["profiler"].name,
                "execution_trace_sha256": _sha256(paths["profiler"]),
            }
            operator_report = json.loads(
                paths["operator"].read_text(encoding="utf-8")
            )
            operator_report["runtime_kind"] = "native"
            operator_report["runtime_backend"] = "AscendCL"
            _write_json(paths["operator"], operator_report)
            evidence["execution"]["operator_allocation_report_sha256"] = _sha256(
                paths["operator"]
            )
            profiler_report = json.loads(
                paths["profiler"].read_text(encoding="utf-8")
            )
            profiler_report["runtime_kind"] = "native"
            profiler_report["runtime_backend"] = "AscendCL"
            _write_json(paths["profiler"], profiler_report)
            profiler_hash = _sha256(paths["profiler"])
            evidence["performance"]["vendor_profiler_log_sha256"] = profiler_hash
            evidence["execution"]["native_runtime"][
                "execution_trace_sha256"
            ] = profiler_hash

            report = audit_evidence(evidence, base_dir=root)

            self.assertEqual(report["status"], "PASS")
            self.assertEqual(_named_check(report, "厂商原生 Runtime")["status"], "PASS")
            self.assertEqual(
                _named_check(report, "原生 Runtime 执行 trace")["status"],
                "PASS",
            )

    def test_报告必须是可追溯的真实json(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, paths = _complete_evidence(root)
            paths["classifier"].write_text("{bad json", encoding="utf-8")
            evidence["accuracy"]["classifier_report_sha256"] = _sha256(paths["classifier"])

            report = audit_evidence(evidence, base_dir=root)

            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(
                _named_check(report, "分类准确率报告 JSON")["status"],
                "FAIL",
            )

    def test_旧空报告与旧事件报告只能blocked(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, paths = _complete_evidence(root)
            _write_json(paths["classifier"], {})
            evidence["accuracy"]["classifier_report_sha256"] = _sha256(paths["classifier"])
            event = json.loads(paths["event"].read_text(encoding="utf-8"))
            event.pop("schema_version")
            _write_json(paths["event"], event)
            evidence["accuracy"]["event_report_sha256"] = _sha256(paths["event"])

            report = audit_evidence(evidence, base_dir=root)

            self.assertEqual(report["status"], "BLOCKED")
            self.assertEqual(_named_check(report, "分类报告 schema")["status"], "BLOCKED")
            self.assertEqual(_named_check(report, "事件报告 schema")["status"], "BLOCKED")

    def test_分类指标内容不一致和低于门槛为fail(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, paths = _complete_evidence(root)
            classifier = json.loads(paths["classifier"].read_text(encoding="utf-8"))
            classifier["metrics"]["confusion_matrix"][4] = [40, 0, 0, 40, 80]
            _refresh_classifier_metrics(classifier)
            _write_json(paths["classifier"], classifier)
            evidence["accuracy"]["classifier_report_sha256"] = _sha256(paths["classifier"])

            report = audit_evidence(evidence, base_dir=root)

            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(_named_check(report, "falling Recall")["status"], "FAIL")
            self.assertEqual(_named_check(report, "五分类 Accuracy")["status"], "PASS")

    def test_分类样本与PASS覆盖声明矛盾时失败(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, paths = _complete_evidence(root)
            classifier = json.loads(paths["classifier"].read_text(encoding="utf-8"))
            classifier["metrics"]["confusion_matrix"][1][1] = 159
            _refresh_classifier_metrics(classifier)
            classifier["dataset"]["manifest_samples"] = 799
            classifier["dataset"]["evaluated_samples"] = 799
            classifier["dataset_preparation"]["class_coverage"]["bending"].update(
                {
                    "available_segments": 159,
                    "selected_segments": 159,
                    "written_samples": 159,
                    "unique_videos": 159,
                }
            )
            _sync_classifier_inputs(
                paths,
                classifier,
                (160, 159, 160, 160, 160),
            )
            _write_json(paths["classifier"], classifier)
            evidence["accuracy"]["classifier_report_sha256"] = _sha256(paths["classifier"])

            report = audit_evidence(evidence, base_dir=root)

            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(
                _named_check(report, "分类 preparation 独立复核")["status"],
                "FAIL",
            )
            self.assertEqual(_named_check(report, "bending 样本规模")["status"], "BLOCKED")

    def test_事件规模分域和负样本时长不足会阻断或失败(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, paths = _complete_evidence(root)
            ground_truth = json.loads(
                paths["ground_truth"].read_text(encoding="utf-8")
            )
            ground_truth["videos"] = [
                video
                for video in ground_truth["videos"]
                if video.get("domain") == "rgb"
            ]
            _write_json(paths["ground_truth"], ground_truth)
            predictions = json.loads(
                paths["predictions"].read_text(encoding="utf-8")
            )
            allowed_ids = {video["video_id"] for video in ground_truth["videos"]}
            predictions["videos"] = [
                video
                for video in predictions["videos"]
                if video.get("video_id") in allowed_ids
            ]
            _write_json(
                paths["manifest"],
                {
                    "schema_version": "fallguard-input-manifest-v1",
                    "videos": [
                        {"video_id": video_id}
                        for video_id in sorted(allowed_ids)
                    ],
                },
            )
            predictions["input_manifest"].update(
                {
                    "sha256": _sha256(paths["manifest"]),
                    "videos": len(allowed_ids),
                }
            )
            _write_json(paths["predictions"], predictions)
            event = _event_report(
                paths["source"],
                paths["manifest"],
                paths["ground_truth"],
                paths["predictions"],
            )
            evidence["accuracy"]["domain_evidence"]["ir"] = {}
            _write_json(paths["event"], event)
            evidence["accuracy"]["event_report_sha256"] = _sha256(paths["event"])

            report = audit_evidence(evidence, base_dir=root)

            self.assertEqual(report["status"], "BLOCKED")
            self.assertEqual(_named_check(report, "正式负样本时长规模")["status"], "BLOCKED")
            self.assertEqual(_named_check(report, "IR 分域报告")["status"], "BLOCKED")
            self.assertEqual(_named_check(report, "真实红外来源")["status"], "BLOCKED")

    def test_哈希不匹配与量化损失超限为fail(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, paths = _complete_evidence(root)
            baseline_classifier = root / "baseline_classifier.json"
            baseline_event = root / "baseline_event.json"
            baseline_classifier_payload = json.loads(paths["classifier"].read_text(encoding="utf-8"))
            _write_json(baseline_classifier, baseline_classifier_payload)
            baseline_predictions = root / "baseline_predictions.json"
            baseline_predictions.write_text(
                paths["predictions"].read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            _write_json(
                baseline_event,
                _event_report(
                    paths["source"],
                    paths["manifest"],
                    paths["ground_truth"],
                    baseline_predictions,
                ),
            )
            deployed_hash = evidence["model"]["deployed_artifact_sha256"]
            classifier = json.loads(paths["classifier"].read_text(encoding="utf-8"))
            classifier["model"]["sha256"] = deployed_hash
            classifier["metrics"]["confusion_matrix"] = [
                [152, 8, 0, 0, 0],
                [0, 152, 8, 0, 0],
                [0, 0, 152, 8, 0],
                [0, 0, 0, 152, 8],
                [8, 0, 0, 0, 152],
            ]
            _refresh_classifier_metrics(classifier)
            _write_json(paths["classifier"], classifier)
            deployed_predictions = json.loads(
                paths["predictions"].read_text(encoding="utf-8")
            )
            deployed_predictions["model"] = {
                "path": paths["deployed"].name,
                "sha256": deployed_hash,
            }
            _write_json(paths["predictions"], deployed_predictions)
            event = _event_report(
                paths["deployed"],
                paths["manifest"],
                paths["ground_truth"],
                paths["predictions"],
            )
            _write_json(paths["event"], event)
            evidence["accuracy"]["classifier_report_sha256"] = _sha256(paths["classifier"])
            evidence["accuracy"]["event_report_sha256"] = _sha256(paths["event"])
            evidence["quantization"] = {
                "applied": True,
                "baseline_classifier_report": baseline_classifier.name,
                "baseline_classifier_report_sha256": _sha256(baseline_classifier),
                "baseline_event_report": baseline_event.name,
                "baseline_event_report_sha256": "0" * 64,
            }

            report = audit_evidence(evidence, base_dir=root)

            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(
                _named_check(report, "FP32 事件基线报告文件 SHA-256")["status"],
                "FAIL",
            )
            self.assertEqual(_named_check(report, "量化 Accuracy 损失")["status"], "FAIL")

    def test_离散字段拒绝浮点布尔且fp32必须匹配源文件(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, _ = _complete_evidence(root)
            evidence["model"]["parameters"] = 20_000_000.0
            evidence["model"]["fp32_size_bytes"] += 1
            evidence["performance"]["warmup_runs"] = 20.0
            evidence["performance"]["measured_runs"] = True
            evidence["performance"]["npu_peak_storage_bytes"] = 20_000_000.0

            report = audit_evidence(evidence, base_dir=root)

            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(_named_check(report, "总模型参数")["status"], "FAIL")
            self.assertEqual(_named_check(report, "FP32 文件大小一致性")["status"], "FAIL")
            self.assertEqual(_named_check(report, "性能预热次数")["status"], "FAIL")
            self.assertEqual(_named_check(report, "性能正式采样次数")["status"], "FAIL")
            self.assertEqual(_named_check(report, "NPU profiler 峰值存储")["status"], "FAIL")

    def test_operator和profiler必须是结构化json并交叉核对(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, paths = _complete_evidence(root)
            _write_json(paths["operator"], {"arbitrary": "text"})
            evidence["execution"]["operator_allocation_report_sha256"] = _sha256(
                paths["operator"]
            )
            profiler = json.loads(paths["profiler"].read_text(encoding="utf-8"))
            profiler["npu_peak_storage_bytes"] = 19_999_999
            _write_json(paths["profiler"], profiler)
            evidence["performance"]["vendor_profiler_log_sha256"] = _sha256(
                paths["profiler"]
            )

            report = audit_evidence(evidence, base_dir=root)

            self.assertNotEqual(report["status"], "PASS")
            self.assertEqual(
                _named_check(report, "NPU 算子分配报告 schema")["status"],
                "BLOCKED",
            )
            self.assertEqual(
                _named_check(report, "profiler 峰值存储交叉核对")["status"],
                "FAIL",
            )

    def test_事件nested字段优先且冲突和布尔失败数为fail(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, paths = _complete_evidence(root)
            event = json.loads(paths["event"].read_text(encoding="utf-8"))
            event["inputs"]["predictions"]["model_sha256"] = "0" * 64
            event["inputs"]["predictions"]["manifest_sha256"] = "1" * 64
            event["inputs"]["predictions"]["failures_count"] = False
            _write_json(paths["event"], event)
            evidence["accuracy"]["event_report_sha256"] = _sha256(paths["event"])

            report = audit_evidence(evidence, base_dir=root)

            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(
                _named_check(report, "事件模型哈希新旧字段一致")["status"],
                "FAIL",
            )
            self.assertEqual(
                _named_check(report, "事件 manifest 哈希新旧字段一致")["status"],
                "FAIL",
            )
            self.assertEqual(_named_check(report, "事件预测失败数")["status"], "FAIL")

    def test_缺工程证据不能产生release_pass(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, _ = _complete_evidence(root)
            evidence.pop("engineering")

            report = audit_evidence(evidence, base_dir=root)

            self.assertEqual(report["status"], "BLOCKED")
            self.assertEqual(report["gates"]["ENGINEERING"]["status"], "BLOCKED")

    def test_部署产物字段完全缺省仍可由真实profiler验收(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, _ = _complete_evidence(root)
            for key in (
                "deployed_artifact_path",
                "deployed_artifact_sha256",
                "deployed_artifact_size_bytes",
            ):
                evidence["model"].pop(key)

            report = audit_evidence(evidence, base_dir=root)

            self.assertEqual(report["status"], "PASS")
            self.assertFalse(
                any(item["name"].startswith("部署产物") for item in report["checks"])
            )

    def test_rgb_ir与overall聚合不一致为fail(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, paths = _complete_evidence(root)
            event = json.loads(paths["event"].read_text(encoding="utf-8"))
            event["overall"]["counts"]["negative_videos"] = 9
            _write_json(paths["event"], event)
            evidence["accuracy"]["event_report_sha256"] = _sha256(paths["event"])

            report = audit_evidence(evidence, base_dir=root)

            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(
                _named_check(report, "分域与总体聚合一致性")["status"],
                "FAIL",
            )

    def test_任意根类型和nan不会导致审计器崩溃或输出非法json(self) -> None:
        root_report = audit_evidence([])  # type: ignore[arg-type]
        self.assertEqual(root_report["status"], "FAIL")
        json.dumps(root_report, allow_nan=False)

        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, _ = _complete_evidence(root)
            evidence["performance"]["end_to_end_p95_ms"] = float("nan")
            report = audit_evidence(evidence, base_dir=root)
            self.assertEqual(report["status"], "FAIL")
            json.dumps(report, allow_nan=False)
            evidence["performance"]["end_to_end_p95_ms"] = 10**400
            evidence["accuracy"]["classifier_report_sha256"] = []
            report = audit_evidence(evidence, base_dir=root)
            self.assertEqual(report["status"], "FAIL")
            json.dumps(report, allow_nan=False)

            evidence, _ = _complete_evidence(root)
            evidence["performance"]["input_resolution"] = f"{'9' * 5000}x1080"
            report = audit_evidence(evidence, base_dir=root)
            self.assertEqual(report["status"], "FAIL")
            json.dumps(report, allow_nan=False)

            evidence, paths = _complete_evidence(root)
            event_report = json.loads(
                paths["event"].read_text(encoding="utf-8")
            )
            event_report["overall"]["metrics"]["negative_duration_s"] = 5e-324
            _write_json(paths["event"], event_report)
            evidence["accuracy"]["event_report_sha256"] = _sha256(paths["event"])
            report = audit_evidence(evidence, base_dir=root)
            self.assertEqual(report["status"], "FAIL")
            json.dumps(report, allow_nan=False)

        malformed_types = audit_evidence(
            {
                "target": {"device_name": [], "chip": {}, "sdk_version": []},
                "execution": {
                    "runtime_kind": {},
                    "operator_allocation_report": [],
                    "operator_allocation_report_sha256": {},
                },
                "model": {
                    "source_model_path": [],
                    "source_model_sha256": {},
                },
            }
        )
        self.assertNotEqual(malformed_types["status"], "PASS")
        json.dumps(malformed_types, allow_nan=False)

    def test_分类置信区间和归档实文件不可缺失或篡改(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, paths = _complete_evidence(root)
            classifier = json.loads(
                paths["classifier"].read_text(encoding="utf-8")
            )
            classifier["metrics"]["classes"][1].pop("recall_ci95")
            _write_json(paths["classifier"], classifier)
            evidence["accuracy"]["classifier_report_sha256"] = _sha256(
                paths["classifier"]
            )

            missing_ci = audit_evidence(evidence, base_dir=root)

            self.assertEqual(missing_ci["status"], "BLOCKED")
            self.assertEqual(
                _named_check(
                    missing_ci,
                    "bending Recall 95% CI",
                )["status"],
                "BLOCKED",
            )

            paths["classifier_archive"].write_bytes(b"tampered-archive")
            tampered_archive = audit_evidence(evidence, base_dir=root)
            self.assertEqual(tampered_archive["status"], "FAIL")
            self.assertEqual(
                _named_check(
                    tampered_archive,
                    "分类数据归档实文件",
                )["status"],
                "FAIL",
            )

    def test_operator与profiler必须绑定本次模型和测量口径(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, paths = _complete_evidence(root)
            operator = json.loads(paths["operator"].read_text(encoding="utf-8"))
            operator["model_sha256"] = "0" * 64
            _write_json(paths["operator"], operator)
            evidence["execution"]["operator_allocation_report_sha256"] = _sha256(
                paths["operator"]
            )
            profiler = json.loads(paths["profiler"].read_text(encoding="utf-8"))
            profiler["end_to_end_p95_ms"] = 99.0
            profiler["runtime_backend"] = "伪造的 Runtime"
            _write_json(paths["profiler"], profiler)
            evidence["performance"]["vendor_profiler_log_sha256"] = _sha256(
                paths["profiler"]
            )

            report = audit_evidence(evidence, base_dir=root)

            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(
                _named_check(report, "算子报告身份绑定")["status"],
                "FAIL",
            )
            self.assertEqual(
                _named_check(report, "profiler 测量口径交叉核对")["status"],
                "FAIL",
            )
            self.assertEqual(
                _named_check(report, "profiler 身份绑定")["status"],
                "FAIL",
            )

    def test_事件manifest视频集合必须与源数据一致(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, paths = _complete_evidence(root)
            manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
            manifest["videos"].pop()
            _write_json(paths["manifest"], manifest)
            predictions = json.loads(
                paths["predictions"].read_text(encoding="utf-8")
            )
            predictions["input_manifest"].update(
                {
                    "sha256": _sha256(paths["manifest"]),
                    "videos": len(manifest["videos"]),
                }
            )
            _write_json(paths["predictions"], predictions)
            event = json.loads(paths["event"].read_text(encoding="utf-8"))
            event["inputs"]["input_manifest"]["sha256"] = _sha256(
                paths["manifest"]
            )
            event["inputs"]["predictions"]["sha256"] = _sha256(
                paths["predictions"]
            )
            _write_json(paths["event"], event)
            evidence["accuracy"]["event_report_sha256"] = _sha256(paths["event"])

            report = audit_evidence(evidence, base_dir=root)

            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(
                _named_check(
                    report,
                    "事件 manifest 视频集合一致性",
                )["status"],
                "FAIL",
            )

    def test_真实红外来源必须由哈希元数据绑定(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, paths = _complete_evidence(root)
            ir_source = json.loads(
                paths["ir_source"].read_text(encoding="utf-8")
            )
            ir_source["capture_type"] = "synthetic"
            _write_json(paths["ir_source"], ir_source)
            evidence["accuracy"]["domain_evidence"]["ir"][
                "metadata_report_sha256"
            ] = _sha256(paths["ir_source"])

            report = audit_evidence(evidence, base_dir=root)

            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(
                _named_check(report, "真实红外来源")["status"],
                "FAIL",
            )

    def test_严格核验的low_support稀缺例外可继续评估(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, paths = _complete_evidence(root)
            classifier = json.loads(paths["classifier"].read_text(encoding="utf-8"))
            classifier["metrics"]["confusion_matrix"][1][1] = 27
            _refresh_classifier_metrics(classifier)
            classifier["dataset"]["manifest_samples"] = 667
            classifier["dataset"]["evaluated_samples"] = 667
            coverage = classifier["dataset_preparation"]["class_coverage"]["bending"]
            coverage.update(
                {
                    "available_segments": 27,
                    "selected_segments": 27,
                    "written_samples": 27,
                    "unique_videos": 5,
                    "target_max": 160,
                    "coverage_status": "LOW_SUPPORT",
                    "low_support_expected_available": 27,
                }
            )
            classifier["dataset_preparation"]["low_support_exceptions"] = {
                "bending": {"test": 27}
            }
            _sync_classifier_inputs(
                paths,
                classifier,
                (160, 27, 160, 160, 160),
            )
            _write_json(paths["classifier"], classifier)
            evidence["accuracy"]["classifier_report_sha256"] = _sha256(paths["classifier"])

            report = audit_evidence(evidence, base_dir=root)

            self.assertEqual(report["status"], "PASS")
            self.assertEqual(_named_check(report, "bending 样本规模")["status"], "PASS")

    def test_伪造量化基线指标被复算拒绝(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, paths = _complete_evidence(root)
            baseline_classifier = root / "forged_classifier.json"
            forged = json.loads(paths["classifier"].read_text(encoding="utf-8"))
            forged["metrics"]["accuracy"] = 1.04
            _write_json(baseline_classifier, forged)
            evidence["model"]["deployed_artifact_path"] = paths["source"].name
            evidence["model"]["deployed_artifact_sha256"] = _sha256(paths["source"])
            evidence["model"]["deployed_artifact_size_bytes"] = paths["source"].stat().st_size
            evidence["quantization"] = {
                "applied": True,
                "baseline_classifier_report": baseline_classifier.name,
                "baseline_classifier_report_sha256": _sha256(baseline_classifier),
                "baseline_event_report": paths["event"].name,
                "baseline_event_report_sha256": _sha256(paths["event"]),
            }

            report = audit_evidence(evidence, base_dir=root)

            self.assertEqual(report["status"], "FAIL")
            quant_accuracy = [
                item
                for item in report["checks"]
                if item["category"] == "QUANTIZATION"
                and item["name"] == "分类 Accuracy 一致性"
            ]
            self.assertEqual(quant_accuracy[0]["status"], "FAIL")
            self.assertFalse(
                any(
                    item["name"] == "量化 Accuracy 损失"
                    for item in report["checks"]
                )
            )

    def test_非法路径字符不会导致审计器崩溃(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, _ = _complete_evidence(root)
            evidence["model"]["source_model_path"] = "\0"

            top_level = audit_evidence(evidence, base_dir=root)

            self.assertEqual(top_level["status"], "FAIL")
            json.dumps(top_level, allow_nan=False)

            evidence, paths = _complete_evidence(root)
            classifier = json.loads(
                paths["classifier"].read_text(encoding="utf-8")
            )
            classifier["dataset"]["manifest"] = "\0"
            _write_json(paths["classifier"], classifier)
            evidence["accuracy"]["classifier_report_sha256"] = _sha256(
                paths["classifier"]
            )

            nested = audit_evidence(evidence, base_dir=root)

            self.assertEqual(nested["status"], "FAIL")
            json.dumps(nested, allow_nan=False)

    def test_量化声明必须对应不同于源模型的部署产物(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence, paths = _complete_evidence(root)
            evidence["model"]["deployed_artifact_path"] = paths["source"].name
            evidence["model"]["deployed_artifact_sha256"] = _sha256(paths["source"])
            evidence["model"]["deployed_artifact_size_bytes"] = (
                paths["source"].stat().st_size
            )
            evidence["quantization"] = {
                "applied": True,
                "baseline_classifier_report": paths["classifier"].name,
                "baseline_classifier_report_sha256": _sha256(paths["classifier"]),
                "baseline_event_report": paths["event"].name,
                "baseline_event_report_sha256": _sha256(paths["event"]),
            }

            report = audit_evidence(evidence, base_dir=root)

            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(
                _named_check(report, "量化产物身份")["status"],
                "FAIL",
            )

    def test_cli可安全输出未配对unicode代理字符(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            root = Path(temporary)
            evidence_path = root / "evidence.json"
            output_path = root / "audit.json"
            evidence_path.write_text(
                json.dumps(
                    {"target": {"device_name": "\ud800"}},
                    ensure_ascii=True,
                ),
                encoding="utf-8",
            )

            with patch.object(
                sys,
                "argv",
                [
                    "npu_acceptance",
                    "--evidence",
                    str(evidence_path),
                    "--output",
                    str(output_path),
                ],
            ):
                with self.assertRaises(SystemExit) as exit_context:
                    main()

            self.assertEqual(exit_context.exception.code, 2)
            rendered = output_path.read_text(encoding="utf-8")
            rendered.encode("utf-8")
            json.loads(rendered)


if __name__ == "__main__":
    unittest.main()
