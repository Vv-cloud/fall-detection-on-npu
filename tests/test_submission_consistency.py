from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from submission.build_manifest import official_dataset_retest_verified
from submission.check_consistency import audit_submission


GOOD_SOURCE = """# PhaseFall

| OF-Syn 正式复测 Accuracy | 66.2669% |
| OF-Syn 正式复测 Macro F1 | 59.0577% |
| OF-Syn 正式复测 `falling` F1 | 60.0760% |

| 历史测试 Accuracy | 66.12% |
| Macro F1 | 57.90% |
| `falling` F1 | 64.09% |

通用 INT8 实验导致准确率下降 37.75 个百分点，已经拒绝。
当前 NPU 状态为 `BLOCKED`，必须等待真实板卡证据。
"""

CHART_XML = """<?xml version="1.0" encoding="utf-8"?>
<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart">
  <c:chart><c:plotArea><c:barChart><c:ser>
    <c:tx><c:v>F1</c:v></c:tx>
    <c:cat><c:strLit>
      <c:pt idx="0"><c:v>standing</c:v></c:pt>
      <c:pt idx="1"><c:v>bending</c:v></c:pt>
      <c:pt idx="2"><c:v>sitting</c:v></c:pt>
      <c:pt idx="3"><c:v>lying</c:v></c:pt>
      <c:pt idx="4"><c:v>falling</c:v></c:pt>
    </c:strLit></c:cat>
    <c:val><c:numLit>
      <c:pt idx="0"><c:v>0.71429</c:v></c:pt>
      <c:pt idx="1"><c:v>0.17857</c:v></c:pt>
      <c:pt idx="2"><c:v>0.62207</c:v></c:pt>
      <c:pt idx="3"><c:v>0.73927</c:v></c:pt>
      <c:pt idx="4"><c:v>0.64085</c:v></c:pt>
    </c:numLit></c:val>
  </c:ser></c:barChart></c:plotArea></c:chart>
</c:chartSpace>
"""


def _official_retest_evidence() -> dict:
    return {
        "schema_version": "fallguard-classifier-accuracy-v1",
        "dataset_kind": "full-frame",
        "model": {
            "sha256": (
                "73ad72b48d73a464c0edd97cab45dc4a1ddda4a2fb735d7a49cc179a98eb5f8a"
            ),
        },
        "dataset": {
            "manifest_samples": 667,
            "evaluated_samples": 667,
            "limited": False,
            "image_hashes_verified": 667,
            "all_evaluated_image_hashes_verified": True,
        },
        "metrics": {
            "accuracy": 0.662669,
            "macro_f1": 0.590577,
            "classes": [
                {
                    "class": "falling",
                    "f1": 0.600760,
                }
            ],
        },
        "dataset_preparation": {
            "formal_eligible": True,
        },
    }


def _write_ooxml(
    path: Path,
    member: str,
    text: str,
    *,
    extra_members: dict[str, str] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<root xmlns:a="urn:test"><a:t>'
        + text
        + "</a:t></root>"
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(member, xml)
        for name, content in (extra_members or {}).items():
            archive.writestr(name, content)


def _create_complete_submission(root: Path) -> None:
    (root / "docs/delivery").mkdir(parents=True)
    (root / "README.md").write_text(GOOD_SOURCE, encoding="utf-8")
    (root / "docs/delivery/初赛解题文档.md").write_text(
        GOOD_SOURCE.replace("66.12%", "0.66117")
        .replace("57.90%", "0.57901")
        .replace("64.09%", "0.64085"),
        encoding="utf-8",
    )
    (root / "docs/delivery/初赛PPT内容.md").write_text(
        GOOD_SOURCE,
        encoding="utf-8",
    )

    _write_ooxml(
        root / "submission/PhaseFall_初赛解题文档.docx",
        "word/document.xml",
        "PhaseFall 初赛解题文档；当前 NPU 状态为 BLOCKED。",
    )
    _write_ooxml(
        root / "submission/PhaseFall_初赛答辩.pptx",
        "ppt/slides/slide1.xml",
        "PhaseFall 初赛答辩；当前 NPU 状态为 BLOCKED。",
        extra_members={
            "ppt/slides/charts/chart1.xml": CHART_XML,
            "ppt/notesSlides/notesSlide1.xml": (
                '<?xml version="1.0" encoding="UTF-8"?>'
                "<root><text>[Sources] test_report.json [/Sources]</text></root>"
            ),
        },
    )

    evidence = {
        "frame_accuracy": {"reported": False},
        "dataset": {"videos": 130, "frames": 390},
        "model": {
            "sha256": (
                "73ad72b48d73a464c0edd97cab45dc4a1ddda4a2fb735d7a49cc179a98eb5f8a"
            )
        },
        "rules": {
            "max_probability_threshold": {
                "metrics": {
                    "accuracy": 0.630769,
                    "recall": 0.595960,
                    "f1": 0.710843,
                }
            },
            "argmax_any": {
                "metrics": {
                    "accuracy": 0.684615,
                    "recall": 0.666667,
                    "f1": 0.763006,
                }
            },
        },
    }
    evidence_path = root / "evidence/accuracy/le2i_video_level.json"
    evidence_path.parent.mkdir(parents=True)
    evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
    official_retest_path = (
        root / "evidence/accuracy/ofsyn_full_frame_fp32.json"
    )
    official_retest_path.write_text(
        json.dumps(_official_retest_evidence()),
        encoding="utf-8",
    )

    source_model = (
        PROJECT_ROOT
        / "models/fall_mobilenetv3_small_v1/fall_classifier_fp32.onnx"
    )
    target_model = (
        root / "models/fall_mobilenetv3_small_v1/fall_classifier_fp32.onnx"
    )
    target_model.parent.mkdir(parents=True)
    shutil.copy2(source_model, target_model)


class SubmissionConsistencyTests(unittest.TestCase):
    def test_完整且一致的提交通过(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phasefall-submission-") as temporary:
            root = Path(temporary)
            _create_complete_submission(root)

            report = audit_submission(root)

            self.assertEqual(report["status"], "PASS")
            self.assertEqual(report["summary"]["fail"], 0)
            self.assertTrue(
                official_dataset_retest_verified(
                    root / "evidence/accuracy/ofsyn_full_frame_fp32.json"
                )
            )

    def test_指标占位符模型和NPU状态被篡改时失败(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phasefall-submission-") as temporary:
            root = Path(temporary)
            _create_complete_submission(root)
            (root / "docs/delivery/初赛PPT内容.md").write_text(
                GOOD_SOURCE.replace("66.12%", "88.88%")
                + "\n[待填写]\n当前 NPU 状态为 PASS。\n",
                encoding="utf-8",
            )
            model = (
                root
                / "models/fall_mobilenetv3_small_v1/fall_classifier_fp32.onnx"
            )
            with model.open("ab") as target:
                target.write(b"tampered")

            report = audit_submission(root)

            self.assertEqual(report["status"], "FAIL")
            failed_names = {
                check["name"]
                for check in report["checks"]
                if check["status"] == "FAIL"
            }
            self.assertIn(
                "docs/delivery/初赛PPT内容.md：Accuracy",
                failed_names,
            )
            self.assertIn(
                "无占位符：docs/delivery/初赛PPT内容.md",
                failed_names,
            )
            self.assertIn(
                "NPU 状态真实：docs/delivery/初赛PPT内容.md",
                failed_names,
            )
            self.assertIn("FP32 ONNX SHA-256", failed_names)

    def test_PPT逐类F1图表被篡改时失败(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phasefall-submission-") as temporary:
            root = Path(temporary)
            _create_complete_submission(root)
            _write_ooxml(
                root / "submission/PhaseFall_初赛答辩.pptx",
                "ppt/slides/slide1.xml",
                "PhaseFall 初赛答辩；当前 NPU 状态为 BLOCKED。",
                extra_members={
                    "ppt/slides/charts/chart1.xml": CHART_XML.replace(
                        "0.71429",
                        "0.764",
                    ),
                    "ppt/notesSlides/notesSlide1.xml": (
                        '<?xml version="1.0" encoding="UTF-8"?>'
                        "<root><text>[Sources] test_report.json [/Sources]</text></root>"
                    ),
                },
            )

            report = audit_submission(root)

            self.assertEqual(report["status"], "FAIL")
            failed_names = {
                check["name"]
                for check in report["checks"]
                if check["status"] == "FAIL"
            }
            self.assertIn("PPT 逐类 F1 图表口径", failed_names)

    def test_OF_Syn正式复测证据缺失时失败(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phasefall-submission-") as temporary:
            root = Path(temporary)
            _create_complete_submission(root)
            evidence_path = (
                root / "evidence/accuracy/ofsyn_full_frame_fp32.json"
            )
            evidence_path.unlink()

            report = audit_submission(root)

            self.assertEqual(report["status"], "FAIL")
            failed_names = {
                check["name"]
                for check in report["checks"]
                if check["status"] == "FAIL"
            }
            self.assertIn(
                "OF-Syn 正式复测证据存在："
                "evidence/accuracy/ofsyn_full_frame_fp32.json",
                failed_names,
            )
            self.assertFalse(official_dataset_retest_verified(evidence_path))

    def test_OF_Syn正式复测关键门禁被篡改时失败(self) -> None:
        with tempfile.TemporaryDirectory(prefix="phasefall-submission-") as temporary:
            root = Path(temporary)
            _create_complete_submission(root)
            evidence_path = (
                root / "evidence/accuracy/ofsyn_full_frame_fp32.json"
            )
            evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
            evidence["model"]["sha256"] = "0" * 64
            evidence["dataset"].update(
                {
                    "manifest_samples": 666,
                    "evaluated_samples": 666,
                    "limited": True,
                    "image_hashes_verified": 666,
                    "all_evaluated_image_hashes_verified": False,
                }
            )
            evidence["dataset_preparation"]["formal_eligible"] = False
            evidence["metrics"]["accuracy"] = 0.9
            evidence["metrics"]["macro_f1"] = 0.8
            evidence["metrics"]["classes"][0]["f1"] = 0.7
            evidence_path.write_text(
                json.dumps(evidence),
                encoding="utf-8",
            )

            report = audit_submission(root)

            self.assertEqual(report["status"], "FAIL")
            failed_names = {
                check["name"]
                for check in report["checks"]
                if check["status"] == "FAIL"
            }
            self.assertTrue(
                {
                    "OF-Syn 正式复测模型 SHA-256",
                    "OF-Syn 正式复测样本边界",
                    "OF-Syn 正式复测图片哈希",
                    "OF-Syn 正式数据准备门禁",
                    "OF-Syn 正式复测指标口径",
                }.issubset(failed_names)
            )
            self.assertFalse(official_dataset_retest_verified(evidence_path))


if __name__ == "__main__":
    unittest.main()
