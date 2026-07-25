from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.npu_acceptance import audit_evidence


def _complete_evidence(report_path: Path) -> dict:
    return {
        "target": {
            "device_name": "test-board",
            "chip": "test-npu",
            "sdk_version": "1.0",
        },
        "execution": {
            "selected_provider": "CANNExecutionProvider",
            "cpu_fallback_allowed": False,
            "session_providers": ["CANNExecutionProvider"],
        },
        "model": {
            "parameters": 1_522_981,
            "fp32_size_bytes": 6_101_539,
            "deployed_artifact_size_bytes": 7_000_000,
        },
        "performance": {
            "end_to_end_p95_ms": 80.0,
            "npu_peak_memory_mb": 15.0,
        },
        "accuracy": {
            "classifier_report": str(report_path),
            "event_report": str(report_path),
        },
    }


class NpuAcceptanceTests(unittest.TestCase):
    def test_完整合规证据通过(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            report_path = Path(temporary) / "report.json"
            report_path.write_text("{}", encoding="utf-8")
            report = audit_evidence(_complete_evidence(report_path))
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(report["summary"]["blocked"], 0)

    def test_cpu回退与超限指标失败(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fallguard-npu-") as temporary:
            report_path = Path(temporary) / "report.json"
            report_path.write_text("{}", encoding="utf-8")
            evidence = _complete_evidence(report_path)
            evidence["execution"]["cpu_fallback_allowed"] = True
            evidence["execution"]["session_providers"].append("CPUExecutionProvider")
            evidence["performance"]["end_to_end_p95_ms"] = 101.0
            report = audit_evidence(evidence)
            self.assertEqual(report["status"], "FAIL")
            self.assertGreaterEqual(report["summary"]["fail"], 3)

    def test_缺失板卡证据保持阻塞(self) -> None:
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


if __name__ == "__main__":
    unittest.main()
