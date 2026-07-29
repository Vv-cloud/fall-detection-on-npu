from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "fall_mobilenetv3_small_v1"
DEFAULT_OUTPUT = PROJECT_ROOT / "docs" / "evaluation" / "基线指标摘要.md"


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"找不到报告文件：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percent(value: float) -> str:
    return f"{value * 100:.2f}%"


def build_markdown(model_dir: Path) -> str:
    model_dir = model_dir.resolve()
    test_report = load_json(model_dir / "test_report.json")
    export_report = load_json(model_dir / "export_report.json")
    model_path = model_dir / "fall_classifier_fp32.onnx"
    if not model_path.is_file():
        raise FileNotFoundError(f"找不到 FP32 ONNX 模型：{model_path}")

    test_metrics = test_report["test"]
    class_metrics = {
        item["class"]: item
        for item in test_metrics["classes"]
    }
    falling = class_metrics["falling"]
    support = sum(int(item["support"]) for item in test_metrics["classes"])
    fp32_export = export_report["fp32"]
    int8_export = export_report["int8"]
    model_size_mib = model_path.stat().st_size / (1024 * 1024)
    accuracy_difference = abs(
        float(test_metrics["accuracy"]) - float(fp32_export["accuracy"])
    )

    lines = [
        "# FallGuard 单帧分类基线摘要",
        "",
        "> 本文由 `python -m training.report_baseline` 根据模型文件和 JSON 报告自动生成。"
        "这些结果用于说明当前工程基线，不代表最终视频事件级效果或 NPU 板端性能。",
        "",
        "## 1. 模型与输入输出",
        "",
        "| 项目 | 结果 |",
        "|---|---|",
        f"| 模型 | MobileNetV3-Small 五分类基线 |",
        f"| 参数量 | {int(test_report['parameters']):,} |",
        f"| FP32 ONNX 字节数 | {model_path.stat().st_size:,} B |",
        f"| FP32 ONNX 大小 | {model_size_mib:.4f} MiB |",
        f"| SHA256 | `{sha256_file(model_path)}` |",
        f"| 输入形状 | `{' × '.join(str(value) for value in export_report['input_shape'])}` |",
        f"| 输出类别 | `{', '.join(export_report['classes'])}` |",
        "",
        "## 2. 测试报告指标",
        "",
        f"测试样本总数：{support}。",
        "",
        "| 指标 | 结果 |",
        "|---|---:|",
        f"| Accuracy | {percent(float(test_metrics['accuracy']))} |",
        f"| Macro F1 | {float(test_metrics['macro_f1']):.4f} |",
        f"| `falling` Precision | {percent(float(falling['precision']))} |",
        f"| `falling` Recall | {percent(float(falling['recall']))} |",
        f"| `falling` F1 | {float(falling['f1']):.4f} |",
        f"| `falling` Support | {int(falling['support'])} |",
        "",
        "以上结果来自 `test_report.json`，评测对象是单帧五分类模型。",
        "",
        "## 3. 导出与量化报告",
        "",
        "| 模型 | Accuracy | 文件大小 | CPU 参考 mean | CPU 参考 p95 | 结论 |",
        "|---|---:|---:|---:|---:|---|",
        (
            f"| FP32 ONNX | {percent(float(fp32_export['accuracy']))} | "
            f"{float(fp32_export['size_mb']):.3f} MB | "
            f"{float(fp32_export['latency_mean_ms']):.3f} ms | "
            f"{float(fp32_export['latency_p95_ms']):.3f} ms | 保留为部署源模型 |"
        ),
        (
            f"| 通用 INT8 ONNX | {percent(float(int8_export['accuracy']))} | "
            f"{float(int8_export['size_mb']):.3f} MB | "
            f"{float(int8_export['latency_mean_ms']):.3f} ms | "
            f"{float(int8_export['latency_p95_ms']):.3f} ms | 已拒绝 |"
        ),
        "",
        f"通用 INT8 准确率下降 {percent(float(export_report['accuracy_drop']))}，"
        "超过预设 3% 门槛，不能用于正式部署。后续量化必须使用目标 NPU 厂商工具和真实人体 ROI 校准集。",
        "",
        "## 4. 报告一致性检查",
        "",
        f"`test_report.json` 与 `export_report.json` 的 FP32 Accuracy 相差 "
        f"{accuracy_difference * 100:.2f} 个百分点。现有报告没有统一记录两次评测的样本范围，"
        "因此竞赛文档应分别引用并注明来源，不能将两者当作同一实验结果。",
        "",
        "## 5. 可以引用与不可引用的结论",
        "",
        "可以引用：",
        "",
        "- 当前部署源模型参数量和文件大小满足赛题 20M/80MB 的模型约束；",
        "- FP32 ONNX 已完成导出，并能由 OpenCV DNN 参与候选窗口复核；",
        "- 通用 INT8 量化已因明显精度损失被拒绝。",
        "",
        "不可引用为已完成结果：",
        "",
        "- 视频事件级 Precision、Recall、F1、FA/h 和报警延迟；",
        "- 真实红外、遮挡、低照和多人场景效果；",
        "- NPU 峰值存储、板端端到端时延和功耗；",
        "- 最终 PhaseFall 时序方案相对单帧基线的提升。",
        "",
        "## 6. 数据来源",
        "",
        "- `models/fall_mobilenetv3_small_v1/test_report.json`",
        "- `models/fall_mobilenetv3_small_v1/export_report.json`",
        "- `models/fall_mobilenetv3_small_v1/fall_classifier_fp32.onnx`",
        "",
    ]
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成单帧分类基线摘要")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--check",
        action="store_true",
        help="检查已有摘要是否与当前模型和报告一致",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    content = build_markdown(args.model_dir)
    output_path = args.output.resolve()
    if args.check:
        if not output_path.is_file():
            raise FileNotFoundError(f"找不到待检查摘要：{output_path}")
        existing = output_path.read_text(encoding="utf-8")
        if existing != content:
            raise RuntimeError(
                "基线摘要已过期，请运行 python -m training.report_baseline 重新生成"
            )
        print(f"基线摘要检查通过：{output_path}")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    print(f"已生成基线摘要：{output_path}")


if __name__ == "__main__":
    main()
