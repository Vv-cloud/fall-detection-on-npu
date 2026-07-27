"""生成或校验初赛提交包文件清单。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "submission" / "manifest.json"
REQUIRED_FILES = (
    "README.md",
    "docs/09_事件级评测规范.md",
    "docs/12_分类准确率复测规范.md",
    "docs/13_NPU严格验收规范.md",
    "docs/14_初赛解题文档.md",
    "docs/15_初赛PPT内容.md",
    "docs/16_外部真实数据压力测试.md",
    "docs/17_短时序特征契约.md",
    "docs/18_OF-Syn可复现准备规范.md",
    "docs/19_OmniFall人体框标注缺口与格式契约.md",
    "docs/20_真实人体前端稳定契约.md",
    "docs/21_文档与代码双线交付目标.md",
    "docs/22_代码验收指标与发布门禁.md",
    "evaluation/binary_fall_accuracy.py",
    "evaluation/classifier_accuracy.py",
    "evaluation/event_metrics.py",
    "evaluation/engineering_evidence_template.json",
    "evaluation/ir_source_report_template.json",
    "evaluation/npu_acceptance.py",
    "evaluation/npu_evidence_template.json",
    "evaluation/npu_operator_report_template.json",
    "evaluation/npu_profiler_report_template.json",
    "evaluation/run_dataset.py",
    "evidence/accuracy/le2i_video_level.json",
    "evidence/bbox/omnifall_bbox_readiness.json",
    "fall_detection_mvp.py",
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
    "tests/test_classifier_accuracy.py",
    "tests/test_event_metrics.py",
    "tests/test_npu_acceptance.py",
    "tests/test_omnifall_bbox_manifest.py",
    "tests/test_person_frontend.py",
    "tests/test_prepare_omnifall.py",
    "tests/test_resume_omnifall.py",
    "tests/test_run_dataset.py",
    "tests/test_submission_consistency.py",
    "tests/test_temporal.py",
    "tests/test_temporal_integration.py",
    "training/omnifall_bbox_manifest.py",
    "training/prepare_omnifall.py",
    "training/resume_omnifall.py",
    "models/fall_mobilenetv3_small_v1/fall_classifier_fp32.onnx",
    "models/fall_mobilenetv3_small_v1/test_report.json",
    "models/fall_mobilenetv3_small_v1/export_report.json",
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
            "official_dataset_retest": False,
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
