from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


NPU_PROVIDERS = {
    "VitisAIExecutionProvider",
    "OpenVINOExecutionProvider",
    "CANNExecutionProvider",
    "QNNExecutionProvider",
}


def _check(
    checks: list[dict[str, Any]],
    name: str,
    value: Any,
    *,
    available: bool,
    passed: bool = False,
    detail: str,
) -> None:
    checks.append(
        {
            "name": name,
            "status": "PASS" if available and passed else ("FAIL" if available else "BLOCKED"),
            "value": value,
            "detail": detail,
        }
    )


def audit_evidence(evidence: dict[str, Any]) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    target = evidence.get("target", {})
    execution = evidence.get("execution", {})
    model = evidence.get("model", {})
    performance = evidence.get("performance", {})
    accuracy = evidence.get("accuracy", {})

    for key, label in (
        ("device_name", "目标设备名称"),
        ("chip", "目标 NPU 芯片"),
        ("sdk_version", "SDK 版本"),
    ):
        value = target.get(key)
        _check(
            checks,
            label,
            value,
            available=value not in {None, ""},
            passed=bool(value),
            detail="必须由实际板卡环境记录",
        )

    provider = execution.get("selected_provider")
    _check(
        checks,
        "NPU Provider",
        provider,
        available=provider not in {None, ""},
        passed=provider in NPU_PROVIDERS,
        detail="必须是受支持的 NPU Execution Provider",
    )
    fallback = execution.get("cpu_fallback_allowed")
    _check(
        checks,
        "禁止 CPU 回退",
        fallback,
        available=isinstance(fallback, bool),
        passed=fallback is False,
        detail="正式验收必须为 false",
    )
    session_providers = execution.get("session_providers")
    _check(
        checks,
        "实际会话 Provider",
        session_providers,
        available=isinstance(session_providers, list) and bool(session_providers),
        passed=(
            isinstance(session_providers, list)
            and session_providers[0] == provider
            and "CPUExecutionProvider" not in session_providers
        ),
        detail="首选 Provider 必须是目标 NPU，且列表不得包含 CPU",
    )

    hard_limits = (
        ("parameters", 20_000_000, "参数量不超过 20M"),
        ("fp32_size_bytes", 80 * 1024 * 1024, "FP32 模型不超过 80 MiB"),
        (
            "deployed_artifact_size_bytes",
            20 * 1024 * 1024,
            "NPU 部署产物不超过 20 MiB",
        ),
    )
    for key, limit, detail in hard_limits:
        value = model.get(key)
        _check(
            checks,
            detail,
            value,
            available=isinstance(value, (int, float)),
            passed=isinstance(value, (int, float)) and value <= limit,
            detail=f"上限：{limit}",
        )

    end_to_end_p95 = performance.get("end_to_end_p95_ms")
    _check(
        checks,
        "端到端 p95 时延",
        end_to_end_p95,
        available=isinstance(end_to_end_p95, (int, float)),
        passed=isinstance(end_to_end_p95, (int, float)) and end_to_end_p95 <= 100.0,
        detail="必须来自至少 1080P 视频全链路实测，上限 100 ms",
    )
    peak_memory = performance.get("npu_peak_memory_mb")
    _check(
        checks,
        "NPU 峰值内存",
        peak_memory,
        available=isinstance(peak_memory, (int, float)),
        passed=isinstance(peak_memory, (int, float)) and peak_memory <= 20.0,
        detail="必须来自厂商 profiler，上限 20 MB",
    )

    classifier_report = accuracy.get("classifier_report")
    event_report = accuracy.get("event_report")
    for value, name in (
        (classifier_report, "分类准确率报告"),
        (event_report, "视频事件级报告"),
    ):
        path = Path(value).resolve() if isinstance(value, str) and value else None
        _check(
            checks,
            name,
            str(path) if path else value,
            available=path is not None,
            passed=path is not None and path.is_file(),
            detail="必须提供可读取的真实数据复测报告",
        )

    statuses = [check["status"] for check in checks]
    status = "FAIL" if "FAIL" in statuses else ("BLOCKED" if "BLOCKED" in statuses else "PASS")
    return {
        "schema_version": "fallguard-npu-acceptance-v1",
        "status": status,
        "summary": {
            "pass": statuses.count("PASS"),
            "fail": statuses.count("FAIL"),
            "blocked": statuses.count("BLOCKED"),
        },
        "checks": checks,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="审计赛题 NPU 硬指标与准确率证据")
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    evidence_path = args.evidence.resolve()
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    report = audit_evidence(evidence)
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["summary"], ensure_ascii=False))
    if report["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
