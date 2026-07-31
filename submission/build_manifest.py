"""生成或校验初赛提交包文件清单。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "submission" / "manifest.json"
OFFICIAL_RETEST_EVIDENCE = Path("evidence/accuracy/ofsyn_full_frame_fp32.json")
EXPECTED_MODEL_SHA256 = (
    "73ad72b48d73a464c0edd97cab45dc4a1ddda4a2fb735d7a49cc179a98eb5f8a"
)
EXPECTED_OFFICIAL_RETEST_METRICS = {
    "accuracy": 0.662669,
    "macro_f1": 0.590577,
    "falling_f1": 0.600760,
}
EXPECTED_OFFICIAL_RETEST_SAMPLES = 667
REQUIRED_FILES = (
    "README.md",
    "PROJECT_GOAL.md",
    "app.py",
    "requirements.txt",
    "requirements-training.txt",
    "requirements-docs.txt",
    "docs/README.md",
    "docs/文件结构.md",
    "docs/原始材料/README.md",
    "docs/原始材料/02_校企协同数字技术大赛方案_华为专项赛道.docx",
    "docs/evaluation/事件级评测规范.md",
    "docs/evaluation/ROI数据对齐规范.md",
    "docs/evaluation/分类准确率复测规范.md",
    "docs/evaluation/NPU严格验收规范.md",
    "docs/evaluation/红外与候选全链路评测.md",
    "docs/guides/NPU多平台测试.md",
    "docs/guides/使用手册.md",
    "docs/guides/项目构建.md",
    "docs/delivery/初赛解题文档.md",
    "docs/delivery/初赛PPT内容.md",
    "docs/evaluation/外部真实数据压力测试.md",
    "docs/evaluation/边缘先验消融实验.md",
    "docs/evaluation/bending时序扩充实验.md",
    "docs/evaluation/ROI级联与门禁实验_20260730.md",
    "docs/architecture/短时序特征契约.md",
    "docs/architecture/边缘先验分类器.md",
    "docs/evaluation/OF-Syn可复现准备规范.md",
    "docs/evaluation/OmniFall人体框标注缺口与格式契约.md",
    "docs/architecture/真实人体前端稳定契约.md",
    "docs/delivery/文档与代码双线交付目标.md",
    "docs/delivery/代码验收指标与发布门禁.md",
    "docs/delivery/人体检测与ROI阶段记录.md",
    "evaluation/bbox_accuracy.py",
    "evaluation/binary_fall_accuracy.py",
    "evaluation/classifier_accuracy.py",
    "evaluation/event_metrics.py",
    "evaluation/evaluate_candidate.py",
    "evaluation/engineering_evidence_template.json",
    "evaluation/ir_source_report_template.json",
    "evaluation/npu_acceptance.py",
    "evaluation/npu_evidence_template.json",
    "evaluation/npu_operator_report_template.json",
    "evaluation/npu_profiler_report_template.json",
    "evaluation/run_dataset.py",
    "evidence/accuracy/le2i_video_level.json",
    "evidence/accuracy/ofsyn_full_frame_fp32.json",
    "evidence/accuracy/sobel_edge_prior_ablation.json",
    "evidence/accuracy/multiscale_edge_prior_exploratory.json",
    "evidence/accuracy/formal_edge_prior_candidate_20260730.json",
    "evidence/accuracy/nonfall_rejection_policy_20260730.json",
    "evidence/accuracy/nonfall_rejection_formal_test_20260730.json",
    "evidence/accuracy/bending_temporal_training_20260730.json",
    "evidence/accuracy/roi_v2_gate_experiment_20260730.json",
    "evidence/accuracy/infrared_candidate_implementation_20260731.json",
    "evidence/npu/amd_vitisai_local_attempt_20260729.json",
    "evidence/npu/amd_vitisai_baseline_strict_20260730.json",
    "evidence/npu/amd_vitisai_operator_assignment_20260730.json",
    "evidence/npu/amd_vitisai_ir_candidate_strict_20260730.json",
    "evidence/bbox/omnifall_bbox_readiness.json",
    "evidence/bbox/yolov8n_pose_review_test_uniform_240/bbox_accuracy_pending.json",
    "evidence/bbox/yolov8n_pose_review_test_uniform_240/blinded_annotation_manifest.csv",
    "evidence/bbox/yolov8n_pose_review_test_uniform_240/ground_truth_template.csv",
    "evidence/bbox/yolov8n_pose_review_test_uniform_240/review_manifest.csv",
    "evidence/bbox/yolov8n_pose_review_test_uniform_240/review_report.json",
    "evidence/bbox/yolov8n_pose_smoke_025/person_detections.csv",
    "evidence/bbox/yolov8n_pose_smoke_025/person_detections.progress.jsonl",
    "evidence/bbox/yolov8n_pose_smoke_025/person_detections.report.json",
    "evidence/bbox/yolov8n_pose_threshold_audit.json",
    "evidence/bbox/yolov8n_pose_zero_detection_visual_review.json",
    "evidence/bbox/yolov8n_pose_resampling_audit.json",
    "fall_detection_mvp.py",
    "fallguard/roi.py",
    "fallguard/infrared.py",
    "fallguard/processor.py",
    "fallguard/person_frontend.py",
    "fallguard/temporal.py",
    "fallguard/temporal_adapter.py",
    "submission/PhaseFall_初赛解题文档.docx",
    "submission/PhaseFall_初赛答辩.pptx",
    "submission/README.md",
    "submission/build_docx.py",
    "submission/build_pptx.mjs",
    "submission/check_consistency.py",
    "tests/test_binary_fall_accuracy.py",
    "tests/test_bbox_accuracy.py",
    "tests/test_build_bbox_review_set.py",
    "tests/test_classifier_accuracy.py",
    "tests/test_classifier_model.py",
    "tests/test_calibrate_logit_bias.py",
    "tests/test_roi.py",
    "tests/test_nonfall_policy.py",
    "tests/test_review_configuration.py",
    "tests/test_benchmark_npu.py",
    "tests/test_event_metrics.py",
    "tests/test_evaluate_candidate.py",
    "tests/test_infrared.py",
    "tests/test_image_artifacts.py",
    "tests/test_generate_person_detections.py",
    "tests/test_audit_person_detection_resampling.py",
    "tests/test_audit_person_detection_thresholds.py",
    "tests/test_zero_detection_visual_review_evidence.py",
    "tests/test_npu_acceptance.py",
    "tests/test_omnifall_bbox_manifest.py",
    "tests/test_person_frontend.py",
    "tests/test_prepare_omnifall.py",
    "tests/test_prepare_roi_dataset.py",
    "tests/test_resume_omnifall.py",
    "tests/test_run_dataset.py",
    "tests/test_submission_consistency.py",
    "tests/test_temporal.py",
    "tests/test_temporal_integration.py",
    "tests/test_yolov8_pose_onnx.py",
    "training/README.md",
    "training/classifier_model.py",
    "training/calibrate_logit_bias.py",
    "training/calibrate_nonfall_policy.py",
    "training/benchmark_npu.py",
    "training/export_quantize.py",
    "training/expand_bending_training.py",
    "training/audit_person_detection_resampling.py",
    "training/audit_person_detection_thresholds.py",
    "training/build_bbox_review_set.py",
    "training/image_artifacts.py",
    "training/generate_person_detections.py",
    "training/omnifall_archive.py",
    "training/omnifall_bbox_manifest.py",
    "training/prepare_omnifall.py",
    "training/prepare_roi_dataset.py",
    "training/resume_omnifall.py",
    "training/train_classifier.py",
    "training/yolov8_pose_onnx.py",
    "models/person_yolov8n_pose_v8.4.102/README.md",
    "models/fall_mobilenetv3_small_v1/fall_classifier_fp32.onnx",
    "models/fall_mobilenetv3_small_v1/test_report.json",
    "models/fall_mobilenetv3_small_v1/export_report.json",
)


def _metric_matches(value: Any, expected: float) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and abs(float(value) - expected) <= 0.0000005
    )


def official_dataset_retest_verified(evidence_path: Path) -> bool:
    """仅在正式复测证据通过固定口径时返回真，避免手工误标证据范围。"""

    if not evidence_path.is_file():
        return False
    try:
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    if not isinstance(evidence, dict):
        return False

    model = evidence.get("model")
    dataset = evidence.get("dataset")
    metrics = evidence.get("metrics")
    preparation = evidence.get("dataset_preparation")
    if not all(
        isinstance(section, dict)
        for section in (model, dataset, metrics, preparation)
    ):
        return False

    class_rows = metrics.get("classes")
    if not isinstance(class_rows, list):
        return False
    falling_rows = [
        row
        for row in class_rows
        if isinstance(row, dict) and row.get("class") == "falling"
    ]
    if len(falling_rows) != 1:
        return False

    return (
        evidence.get("schema_version") == "fallguard-classifier-accuracy-v1"
        and evidence.get("dataset_kind") == "full-frame"
        and model.get("sha256") == EXPECTED_MODEL_SHA256
        and dataset.get("manifest_samples") == EXPECTED_OFFICIAL_RETEST_SAMPLES
        and dataset.get("evaluated_samples") == EXPECTED_OFFICIAL_RETEST_SAMPLES
        and dataset.get("limited") is False
        and dataset.get("image_hashes_verified")
        == EXPECTED_OFFICIAL_RETEST_SAMPLES
        and dataset.get("all_evaluated_image_hashes_verified") is True
        and preparation.get("formal_eligible") is True
        and _metric_matches(
            metrics.get("accuracy"),
            EXPECTED_OFFICIAL_RETEST_METRICS["accuracy"],
        )
        and _metric_matches(
            metrics.get("macro_f1"),
            EXPECTED_OFFICIAL_RETEST_METRICS["macro_f1"],
        )
        and _metric_matches(
            falling_rows[0].get("f1"),
            EXPECTED_OFFICIAL_RETEST_METRICS["falling_f1"],
        )
    )


def sha256_file(path: Path) -> str:
    """流式计算文件 SHA-256，避免一次性加载模型。"""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest() -> dict[str, Any]:
    """收集提交包中的关键文件及历史指标口径。"""
    files: list[dict[str, Any]] = []
    missing: list[str] = []
    for relative_path in REQUIRED_FILES:
        path = PROJECT_ROOT / relative_path
        if not path.is_file():
            missing.append(relative_path)
            continue
        files.append(
            {
                "path": relative_path.replace("\\", "/"),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    if missing:
        raise FileNotFoundError(f"提交包缺少必需文件：{', '.join(missing)}")

    return {
        "schema_version": 1,
        "project": "PhaseFall",
        "competition": "校企协同数字技术大赛·华为专项赛道",
        "evidence_scope": {
            "historical_classifier_report": True,
            "official_dataset_retest": official_dataset_retest_verified(
                PROJECT_ROOT / OFFICIAL_RETEST_EVIDENCE
            ),
            "external_real_video_stress_test": True,
            "real_ir_report": False,
            "target_npu_report": False,
            "npu_status": "BLOCKED",
        },
        "historical_baseline": {
            "accuracy": 0.66117,
            "macro_f1": 0.57901,
            "falling_f1": 0.64085,
            "generic_int8_accuracy_drop": 0.3775,
        },
        "files": files,
    }


def write_manifest(output_path: Path) -> None:
    """写入规范化 JSON 清单。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(build_manifest(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"已生成提交包清单：{output_path}")


def check_manifest(output_path: Path) -> None:
    """比较当前文件与已保存清单，任一差异均视为失败。"""
    if not output_path.is_file():
        raise FileNotFoundError(f"提交包清单不存在：{output_path}")
    expected = json.loads(output_path.read_text(encoding="utf-8"))
    current = build_manifest()
    if expected != current:
        expected_by_path = {item["path"]: item for item in expected.get("files", [])}
        current_by_path = {item["path"]: item for item in current["files"]}
        changed = sorted(
            path
            for path in set(expected_by_path) | set(current_by_path)
            if expected_by_path.get(path) != current_by_path.get(path)
        )
        details = "、".join(changed) if changed else "指标或证据范围"
        raise RuntimeError(f"提交包清单已过期，差异项：{details}")
    print(f"提交包清单校验通过：{output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成或校验 PhaseFall 初赛提交包清单")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="清单输出路径，默认 submission/manifest.json",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="只校验现有清单，不改写文件",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = args.output.resolve()
    if args.check:
        check_manifest(output_path)
    else:
        write_manifest(output_path)


if __name__ == "__main__":
    main()
