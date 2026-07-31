from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from evaluation.event_metrics import EvaluationConfig, evaluate_dataset
from evaluation.run_dataset import run_dataset


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _at_least(value: Any, minimum: float) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) >= minimum
    )


def _at_most(value: Any, maximum: float) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) <= maximum
    )


def _portable(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(resolved)


def _video_performance(predictions: dict[str, Any]) -> dict[str, Any]:
    samples: list[float] = []
    eligible_videos = 0
    providers: set[str] = set()
    for video in predictions.get("videos", []):
        source = video.get("source", {})
        if int(source.get("width", 0)) < 1920 or int(source.get("height", 0)) < 1080:
            continue
        eligible_videos += 1
        runtime = video.get("runtime", {})
        provider = runtime.get("execution_provider")
        if provider:
            providers.add(str(provider))
        latency = runtime.get("end_to_end_latency", {})
        raw_samples = latency.get("samples_ms", [])
        if isinstance(raw_samples, list):
            samples.extend(
                float(value)
                for value in raw_samples
                if isinstance(value, (int, float)) and math.isfinite(float(value))
            )
    return {
        "scope": (
            "real 1080P-or-higher video decode + modality mapping + detector/ROI + "
            "review submission/result drain + event state machine; annotation encode excluded"
        ),
        "input_resolution_requirement": ">=1920x1080",
        "eligible_videos": eligible_videos,
        "warmup_frames_per_video": 20,
        "measured_frames": len(samples),
        "mean_ms": round(float(np.mean(samples)), 3) if samples else None,
        "p50_ms": round(float(np.percentile(samples, 50)), 3) if samples else None,
        "p95_ms": round(float(np.percentile(samples, 95)), 3) if samples else None,
        "p99_ms": round(float(np.percentile(samples, 99)), 3) if samples else None,
        "session_execution_providers": sorted(providers),
        "formal_npu_claim": False,
        "note": (
            "This wall-clock diagnostic is claimable as target NPU evidence only after "
            "the strict operator report and vendor profiler pass without CPU fallback."
        ),
    }


def _classifier_evidence(
    model_sha256: str,
    report_path: Path | None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "status": "BLOCKED",
        "report": None,
        "metrics": None,
        "reasons": [],
    }
    if report_path is None:
        result["reasons"].append("formal classifier report was not supplied")
        return result
    report = _load_json(report_path)
    metrics = report.get("metrics") if isinstance(report.get("metrics"), dict) else {}
    classes = metrics.get("classes") if isinstance(metrics.get("classes"), list) else []
    by_class = {
        str(item.get("class")): item for item in classes if isinstance(item, dict)
    }
    falling = by_class.get("falling", {})
    checks = {
        "formal_schema": report.get("schema_version") == "fallguard-classifier-accuracy-v1",
        "model_sha256": (report.get("model") or {}).get("sha256") == model_sha256,
        "full_dataset": (
            (report.get("dataset") or {}).get("limited") is False
            and (report.get("dataset") or {}).get("all_evaluated_image_hashes_verified") is True
        ),
        "accuracy": _at_least(metrics.get("accuracy"), 0.75),
        "macro_f1": _at_least(metrics.get("macro_f1"), 0.70),
        "falling_recall": _at_least(falling.get("recall"), 0.80),
        "falling_f1": _at_least(falling.get("f1"), 0.75),
        "all_class_recall": len(classes) == 5
        and all(_at_least(item.get("recall"), 0.60) for item in classes),
        "all_class_f1": len(classes) == 5
        and all(_at_least(item.get("f1"), 0.50) for item in classes),
    }
    result.update(
        {
            "report": {
                "path": _portable(report_path),
                "sha256": _sha256(report_path),
                "schema_version": report.get("schema_version"),
            },
            "metrics": metrics,
            "checks": checks,
        }
    )
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        result["reasons"].append(f"classifier gates not passed: {failed}")
    else:
        result["status"] = "PASS"
    return result


def _npu_evidence(
    model_sha256: str,
    npu_report_path: Path | None,
    profiler_path: Path | None,
    video_performance: dict[str, Any],
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "status": "BLOCKED",
        "strict_report": None,
        "vendor_profiler": None,
        "reasons": [],
    }
    strict = _load_json(npu_report_path) if npu_report_path else None
    if strict is None:
        result["reasons"].append("strict NPU report was not supplied")
    else:
        result["strict_report"] = {
            "path": _portable(npu_report_path),
            "sha256": _sha256(npu_report_path),
            "status": strict.get("status"),
        }
        assignment = strict.get("operator_assignment") or {}
        strict_model = strict.get("model") or {}
        strict_ok = (
            str(strict.get("status", "")).lower() == "completed"
            and strict_model.get("sha256") == model_sha256
            and strict.get("cpu_fallback_allowed") is False
            and int(assignment.get("cpu_node_events", 0)) == 0
            and int(assignment.get("npu_node_events", 0)) > 0
        )
        if not strict_ok:
            result["reasons"].append(
                "strict NPU execution is absent, model-mismatched, or contains CPU nodes"
            )

    profiler = _load_json(profiler_path) if profiler_path else None
    profiler_ok = False
    if profiler is None:
        result["reasons"].append("vendor NPU profiler report was not supplied")
    else:
        result["vendor_profiler"] = {
            "path": _portable(profiler_path),
            "sha256": _sha256(profiler_path),
            "schema_version": profiler.get("schema_version"),
            "npu_peak_storage_bytes": profiler.get("npu_peak_storage_bytes"),
            "end_to_end_p95_ms": profiler.get("end_to_end_p95_ms"),
        }
        profiler_ok = (
            profiler.get("schema_version") == "fallguard-npu-profiler-v1"
            and profiler.get("model_sha256") == model_sha256
            and profiler.get("input_resolution") == "1920x1080"
            and isinstance(profiler.get("warmup_runs"), int)
            and profiler["warmup_runs"] >= 20
            and isinstance(profiler.get("measured_runs"), int)
            and profiler["measured_runs"] >= 200
            and isinstance(profiler.get("end_to_end_p95_ms"), (int, float))
            and float(profiler["end_to_end_p95_ms"]) <= 100.0
            and isinstance(profiler.get("npu_peak_storage_bytes"), int)
            and profiler["npu_peak_storage_bytes"] <= 20_000_000
        )
        if not profiler_ok:
            result["reasons"].append(
                "vendor profiler is missing identity/run fields or exceeds 100ms/20MB"
            )

    video_ok = (
        video_performance["eligible_videos"] > 0
        and video_performance["measured_frames"] >= 200
        and video_performance["p95_ms"] is not None
        and video_performance["p95_ms"] <= 100.0
    )
    if not video_ok:
        result["reasons"].append(
            "fewer than 200 measured frames from real 1080P-or-higher videos, or p95 exceeds 100ms"
        )
    video_providers = video_performance.get("session_execution_providers", [])
    video_provider_ok = (
        isinstance(video_providers, list)
        and bool(video_providers)
        and all(
            provider not in {"CPUExecutionProvider", "OpenCV", "OpenCvOnnxReviewBackend"}
            for provider in video_providers
        )
    )
    if not video_provider_ok:
        result["reasons"].append(
            "1080P video run did not record a non-CPU execution provider"
        )

    strict_ok = strict is not None and not any(
        "strict NPU" in reason for reason in result["reasons"]
    )
    if strict_ok and profiler_ok and video_ok and video_provider_ok:
        result["status"] = "PASS"
        result["reasons"] = []
        video_performance["formal_npu_claim"] = True
    return result


def evaluate_candidate(args: argparse.Namespace) -> dict[str, Any]:
    manifest_path = args.manifest.resolve()
    ground_truth_path = args.ground_truth.resolve()
    model_path = args.model.resolve()
    output_dir = args.output_dir.resolve()
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    predictions = run_dataset(
        manifest_path,
        output_dir / "videos",
        pose_backend=args.pose_backend,
        model_path=model_path,
        continue_on_error=args.continue_on_error,
        latency_warmup_frames=20,
        record_latency_samples=True,
    )
    ground_truth = _load_json(ground_truth_path)
    input_manifest = _load_json(manifest_path)
    predictions_path = output_dir / "videos" / "predictions.json"
    event_report = evaluate_dataset(
        ground_truth,
        predictions,
        EvaluationConfig(
            cooldown_s=args.cooldown_s,
            tolerance_before_s=args.tolerance_before_s,
            tolerance_after_s=args.tolerance_after_s,
        ),
        evidence={
            "ground_truth": {
                "path": _portable(ground_truth_path),
                "sha256": _sha256(ground_truth_path),
                "schema_version": ground_truth.get("schema_version"),
            },
            "input_manifest": {
                "path": _portable(manifest_path),
                "sha256": _sha256(manifest_path),
                "schema_version": input_manifest.get("schema_version"),
            },
            "predictions": {
                "path": _portable(predictions_path),
                "sha256": _sha256(predictions_path),
                "schema_version": predictions.get("schema_version"),
                "failures_count": len(predictions.get("failures", [])),
                "model_sha256": _sha256(model_path),
                "manifest_sha256": _sha256(manifest_path),
            },
        },
    )
    event_path = output_dir / "event_metrics.json"
    _write_json(event_path, event_report)

    performance = _video_performance(predictions)
    classifier = _classifier_evidence(
        _sha256(model_path),
        args.classifier_report.resolve() if args.classifier_report else None,
    )
    npu = _npu_evidence(
        _sha256(model_path),
        args.npu_report.resolve() if args.npu_report else None,
        args.vendor_profiler.resolve() if args.vendor_profiler else None,
        performance,
    )
    domains = event_report.get("by_domain", {})
    ir_source = predictions.get("domain_evidence", {}).get("ir")
    overall = event_report["overall"]
    overall_metrics = overall["metrics"]
    rgb_metrics = (domains.get("rgb") or {}).get("metrics", {})
    ir_metrics = (domains.get("ir") or {}).get("metrics", {})
    false_alarms_per_hour = overall_metrics.get("false_alarms_per_hour")
    ttd_p95_s = overall_metrics.get("ttd_p95_s")
    event_ready = (
        not predictions.get("failures")
        and overall["counts"]["ground_truth_events"] >= 50
        and _at_least(overall_metrics.get("negative_duration_s"), 36_000.0)
        and _at_least(overall_metrics.get("precision"), 0.80)
        and _at_least(overall_metrics.get("recall"), 0.85)
        and _at_least(overall_metrics.get("f1"), 0.82)
        and _at_most(false_alarms_per_hour, 0.20)
        and _at_most(ttd_p95_s, 2.0)
        and all(
            domain in domains
            and domains[domain]["counts"]["ground_truth_events"] >= 20
            for domain in ("rgb", "ir")
        )
        and _at_least(ir_metrics.get("recall"), 0.80)
        and _at_least(ir_metrics.get("f1"), 0.75)
        and _at_least(rgb_metrics.get("f1"), 0.0)
        and float(rgb_metrics["f1"]) - float(ir_metrics["f1"]) <= 0.10
    )
    ir_ready = (
        ir_source is not None
        and "ir" in domains
        and ir_source.get("ground_truth_sha256") == _sha256(ground_truth_path)
        and ir_source.get("input_manifest_sha256") == _sha256(manifest_path)
    )
    status = (
        "PASS"
        if classifier["status"] == "PASS"
        and event_ready
        and ir_ready
        and npu["status"] == "PASS"
        else "BLOCKED"
    )
    report = {
        "schema_version": "fallguard-candidate-evaluation-v1",
        "status": status,
        "model": {
            "path": _portable(model_path),
            "sha256": _sha256(model_path),
            "size_bytes": model_path.stat().st_size,
            "classifier_acceptance": classifier,
        },
        "infrared": {
            "status": "PASS" if ir_ready else "BLOCKED",
            "source_evidence": ir_source,
            "metrics": domains.get("ir"),
        },
        "events": {
            "status": "PASS" if event_ready else "BLOCKED",
            "report": _portable(event_path),
            "report_sha256": _sha256(event_path),
            "overall": event_report["overall"],
            "by_domain": domains,
        },
        "performance": performance,
        "npu": npu,
        "limitations": [
            "IR PASS requires real sensor provenance; grayscale RGB is rejected as evidence.",
            "NPU peak storage is accepted only from a model-bound vendor profiler report.",
            "Asynchronous review execution means frame wall-clock diagnostics must be paired with strict provider traces.",
        ],
    }
    _write_json(output_dir / "candidate_report.json", report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the auditable RGB/IR release-candidate evaluation")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--classifier-report", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pose-backend", default="auto", choices=("auto", "motion", "mediapipe"))
    parser.add_argument("--npu-report", type=Path)
    parser.add_argument("--vendor-profiler", type=Path)
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--cooldown-s", type=float, default=5.0)
    parser.add_argument("--tolerance-before-s", type=float, default=0.0)
    parser.add_argument("--tolerance-after-s", type=float, default=2.0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = evaluate_candidate(args)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
