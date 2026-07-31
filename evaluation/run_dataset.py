from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fallguard.processor import VideoProcessor


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _portable_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(resolved)


def _load_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"找不到视频清单：{path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload.get("videos"), list) or not payload["videos"]:
        raise ValueError("视频清单必须包含非空 videos 数组")
    seen_ids: set[str] = set()
    for index, item in enumerate(payload["videos"], start=1):
        if not isinstance(item, dict):
            raise ValueError(f"第 {index} 个视频条目不是 JSON 对象")
        video_id = str(item.get("video_id", "")).strip()
        if not video_id:
            raise ValueError(f"第 {index} 个视频条目缺少 video_id")
        if video_id in seen_ids:
            raise ValueError(f"视频清单存在重复 video_id：{video_id}")
        seen_ids.add(video_id)
    return payload


def _safe_job_name(video_id: str) -> str:
    readable = re.sub(r"[^0-9A-Za-z._-]+", "-", video_id).strip(".-")
    digest = hashlib.sha256(video_id.encode("utf-8")).hexdigest()[:8]
    return f"{readable[:48] or 'video'}-{digest}"


def _resolve_video_path(manifest_path: Path, raw_path: object) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("视频条目缺少 path")
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = manifest_path.parent / candidate
    candidate = candidate.resolve()
    if not candidate.is_file():
        raise FileNotFoundError(f"找不到视频文件：{candidate}")
    return candidate


def _resolve_manifest_file(manifest_path: Path, raw_path: object, label: str) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError(f"{label} must be a non-empty path")
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = manifest_path.parent / candidate
    candidate = candidate.resolve()
    if not candidate.is_file():
        raise FileNotFoundError(f"Cannot find {label}: {candidate}")
    return candidate


def _validate_ir_source_report(
    manifest_path: Path,
    manifest: dict[str, Any],
) -> dict[str, Any] | None:
    ir_videos = [
        item
        for item in manifest["videos"]
        if str(item.get("domain", "rgb")).strip().lower() == "ir"
    ]
    if not ir_videos:
        return None
    report_path = _resolve_manifest_file(
        manifest_path,
        manifest.get("ir_source_report"),
        "real IR source report",
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    expected = {
        "schema_version": "fallguard-ir-source-v1",
        "domain": "ir",
        "capture_type": "real",
    }
    for key, value in expected.items():
        if report.get(key) != value:
            raise ValueError(f"IR source report {key} must be {value!r}")
    sensor_model = report.get("sensor_model")
    if not isinstance(sensor_model, str) or not sensor_model.strip():
        raise ValueError("IR source report must name the real sensor model")
    if report.get("source_videos") != len(ir_videos):
        raise ValueError("IR source report source_videos does not match the manifest")
    manifest_sha256 = _sha256_file(manifest_path)
    if report.get("input_manifest_sha256") != manifest_sha256:
        raise ValueError("IR source report is not bound to this input manifest SHA-256")
    ground_truth_sha256 = report.get("ground_truth_sha256")
    if not isinstance(ground_truth_sha256, str) or not re.fullmatch(
        r"[0-9a-f]{64}", ground_truth_sha256
    ):
        raise ValueError("IR source report must include a ground-truth SHA-256")
    return {
        "capture_type": "real",
        "metadata_report": _portable_path(report_path),
        "metadata_report_sha256": _sha256_file(report_path),
        "sensor_model": sensor_model.strip(),
        "source_videos": len(ir_videos),
        "ground_truth_sha256": ground_truth_sha256,
        "input_manifest_sha256": manifest_sha256,
    }


def run_dataset(
    manifest_path: Path,
    output_dir: Path,
    *,
    pose_backend: str = "auto",
    model_path: Path | None = None,
    continue_on_error: bool = False,
    latency_warmup_frames: int = 20,
    record_latency_samples: bool = False,
) -> dict[str, Any]:
    manifest_path = manifest_path.resolve()
    output_dir = output_dir.resolve()
    manifest = _load_manifest(manifest_path)
    ir_source_evidence = _validate_ir_source_report(manifest_path, manifest)
    output_dir.mkdir(parents=True, exist_ok=True)

    prediction_videos: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    started = time.perf_counter()

    for index, item in enumerate(manifest["videos"], start=1):
        video_id = str(item["video_id"]).strip()
        domain = str(item.get("domain", "rgb")).strip().lower()
        if domain not in {"rgb", "ir"}:
            raise ValueError(f"Video {video_id} domain must be 'rgb' or 'ir'")
        try:
            input_path = _resolve_video_path(manifest_path, item.get("path"))
            job_dir = output_dir / _safe_job_name(video_id)
            job_dir.mkdir(parents=True, exist_ok=True)
            processor = VideoProcessor(
                pose_backend=pose_backend,
                model_path=str(model_path.resolve()) if model_path else None,
                modality=domain,
                infrared_options=(
                    item.get("infrared_preprocessing") if domain == "ir" else None
                ),
                latency_warmup_frames=latency_warmup_frames,
                record_latency_samples=record_latency_samples,
            )

            def progress(
                percent: float,
                stage: str,
                message: str,
                state: str,
            ) -> bool:
                if percent in {3.0, 98.0}:
                    print(
                        f"[{index}/{len(manifest['videos'])}] "
                        f"{video_id}: {stage} ({state})"
                    )
                return True

            result = processor.analyze(input_path, job_dir, progress)
            payload = asdict(result)
            payload.update(
                {
                    "video_id": video_id,
                    "domain": domain,
                    "input_path": str(input_path),
                    "artifact_dir": job_dir.relative_to(output_dir).as_posix(),
                }
            )
            prediction_videos.append(payload)
        except Exception as exc:
            failure = {
                "video_id": video_id,
                "error_type": type(exc).__name__,
                "message": str(exc),
            }
            failures.append(failure)
            if not continue_on_error:
                raise RuntimeError(
                    f"视频 {video_id} 分析失败；使用 --continue-on-error 可记录后继续"
                ) from exc

    report = {
        "schema_version": "fallguard-predictions-v1",
        "manifest": _portable_path(manifest_path),
        "input_manifest": {
            "path": _portable_path(manifest_path),
            "sha256": _sha256_file(manifest_path),
            "videos": len(manifest["videos"]),
        },
        "pose_backend": pose_backend,
        "model_path": _portable_path(model_path) if model_path else None,
        "model": (
            {
                "path": _portable_path(model_path),
                "size_bytes": model_path.stat().st_size,
                "sha256": _sha256_file(model_path),
            }
            if model_path
            else None
        ),
        "domain_evidence": {
            "rgb": {"capture_type": "real"},
            "ir": ir_source_evidence,
        },
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "videos": prediction_videos,
        "failures": failures,
    }
    output_path = output_dir / "predictions.json"
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="批量运行视频并生成事件级预测清单")
    parser.add_argument("--manifest", type=Path, required=True, help="视频清单 JSON")
    parser.add_argument("--output-dir", type=Path, required=True, help="结果目录")
    parser.add_argument(
        "--pose-backend",
        default="auto",
        choices=("auto", "motion", "mediapipe", "hybrid"),
        help="人体姿态前端",
    )
    parser.add_argument("--latency-warmup-frames", type=int, default=20)
    parser.add_argument(
        "--record-latency-samples",
        action="store_true",
        help="Record auditable per-frame end-to-end latency samples",
    )
    parser.add_argument("--model", type=Path, help="复核分类器 ONNX；不填则使用启发式复核")
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="单个视频失败后继续，并在 predictions.json 中记录失败",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = run_dataset(
        args.manifest,
        args.output_dir,
        pose_backend=args.pose_backend,
        model_path=args.model,
        continue_on_error=args.continue_on_error,
        latency_warmup_frames=args.latency_warmup_frames,
        record_latency_samples=args.record_latency_samples,
    )
    print(
        f"批量预测完成：成功 {len(report['videos'])} 个，"
        f"失败 {len(report['failures'])} 个；"
        f"结果位于 {args.output_dir.resolve() / 'predictions.json'}"
    )


if __name__ == "__main__":
    main()
