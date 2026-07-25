from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Any
from xml.etree import ElementTree


EXPECTED_MODEL_SHA256 = (
    "73ad72b48d73a464c0edd97cab45dc4a1ddda4a2fb735d7a49cc179a98eb5f8a"
)

SOURCE_FILES = (
    Path("README.md"),
    Path("docs/14_初赛解题文档.md"),
    Path("docs/15_初赛PPT内容.md"),
)

FINAL_ARTIFACTS = (
    Path("submission/PhaseFall_初赛解题文档.docx"),
    Path("submission/PhaseFall_初赛答辩.pptx"),
)

EXTERNAL_EVIDENCE = Path("evidence/accuracy/le2i_video_level.json")

MODEL_PATH = Path(
    "models/fall_mobilenetv3_small_v1/fall_classifier_fp32.onnx"
)

EXPECTED_CLASS_F1 = {
    "standing": 0.71429,
    "bending": 0.17857,
    "sitting": 0.62207,
    "lying": 0.73927,
    "falling": 0.64085,
}

EXPECTED_EXTERNAL_METRICS = {
    "max_probability_threshold": {
        "accuracy": 0.630769,
        "recall": 0.595960,
        "f1": 0.710843,
    },
    "argmax_any": {
        "accuracy": 0.684615,
        "recall": 0.666667,
        "f1": 0.763006,
    },
}

METRIC_SPECS = {
    "Accuracy": {"expected": 0.6612, "tolerance": 0.00005},
    "Macro F1": {"expected": 0.5790, "tolerance": 0.00005},
    "falling F1": {"expected": 0.6409, "tolerance": 0.00005},
    "INT8 准确率变化": {"expected": -37.75, "tolerance": 0.005},
}

PLACEHOLDERS = ("[待填写]", "[待测]")


def _add_check(
    checks: list[dict[str, Any]],
    name: str,
    passed: bool,
    *,
    value: Any,
    detail: str,
) -> None:
    checks.append(
        {
            "name": name,
            "status": "PASS" if passed else "FAIL",
            "value": value,
            "detail": detail,
        }
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_number(raw: str, *, percent: bool) -> float:
    value = float(raw.replace(",", ""))
    return value / 100.0 if percent else value


def _find_metric(text: str, metric: str) -> float | None:
    """从 Markdown 行中提取历史基线，并统一成可比较的数值口径。"""
    lines = text.splitlines()

    if metric == "INT8 准确率变化":
        for line in lines:
            if "INT8" not in line.upper():
                continue
            after = re.search(
                r"(?:下降|降低|drop(?:ped)?)\D{0,20}([+-]?\d+(?:\.\d+)?)"
                r"\s*(?:个)?(?:百分点|pp)?",
                line,
                flags=re.IGNORECASE,
            )
            before = re.search(
                r"([+-]?\d+(?:\.\d+)?)\s*(?:个)?(?:百分点|pp)"
                r".{0,30}(?:下降|降低|drop(?:ped)?)",
                line,
                flags=re.IGNORECASE,
            )
            match = after or before
            if match:
                return -abs(float(match.group(1)))
        return None

    if metric == "Accuracy":
        candidates = [
            line
            for line in lines
            if re.search(r"\bAccuracy\b", line, flags=re.IGNORECASE)
            and "INT8" not in line.upper()
            and "export_report" not in line
            and not re.search(r"\bFP32\s+Accuracy\b", line, flags=re.IGNORECASE)
        ]
        label = r"(?:历史测试\s*)?(?:测试\s*)?Accuracy"
    elif metric == "Macro F1":
        candidates = [
            line
            for line in lines
            if re.search(r"Macro\s+F1", line, flags=re.IGNORECASE)
        ]
        label = r"Macro\s+F1"
    else:
        candidates = [
            line
            for line in lines
            if "falling" in line.lower()
            and re.search(r"\bF1\b", line, flags=re.IGNORECASE)
        ]
        label = r"`?falling`?\s+F1"

    for line in candidates:
        match = re.search(
            rf"{label}\D{{0,20}}([0-9]+(?:\.[0-9]+)?)\s*(%)?",
            line,
            flags=re.IGNORECASE,
        )
        if match:
            return _parse_number(match.group(1), percent=bool(match.group(2)))
    return None


def _read_ooxml_text(path: Path) -> str:
    """读取 DOCX/PPTX 中的 XML 文本，供占位符和状态声明审计。"""
    pieces: list[str] = []
    with zipfile.ZipFile(path) as archive:
        for member in archive.namelist():
            if not member.lower().endswith(".xml"):
                continue
            data = archive.read(member)
            try:
                root = ElementTree.fromstring(data)
            except ElementTree.ParseError:
                pieces.append(data.decode("utf-8", errors="ignore"))
                continue
            pieces.extend(part for part in root.itertext() if part)
    return "\n".join(pieces)


def _read_material(path: Path) -> str:
    if path.suffix.lower() in {".docx", ".pptx"}:
        return _read_ooxml_text(path)
    return path.read_text(encoding="utf-8")


def _ppt_chart_series(path: Path, series_name: str) -> dict[str, float] | None:
    """从 PPTX 图表 XML 中读取指定序列，避免图表数字游离于文本审计。"""
    namespace = {"c": "http://schemas.openxmlformats.org/drawingml/2006/chart"}
    with zipfile.ZipFile(path) as archive:
        for member in archive.namelist():
            if "/charts/" not in member or not member.lower().endswith(".xml"):
                continue
            root = ElementTree.fromstring(archive.read(member))
            for series in root.findall(".//c:ser", namespace):
                title = series.find("./c:tx/c:v", namespace)
                if title is None or title.text != series_name:
                    continue
                categories = {
                    int(point.attrib["idx"]): point.find("c:v", namespace).text
                    for point in series.findall(".//c:cat//c:pt", namespace)
                }
                values = {
                    int(point.attrib["idx"]): float(point.find("c:v", namespace).text)
                    for point in series.findall(".//c:val//c:pt", namespace)
                }
                if set(categories) != set(values):
                    raise ValueError(f"PPT 图表 {series_name} 类别与数值索引不一致")
                return {categories[index]: values[index] for index in sorted(categories)}
    return None


def _ppt_source_notes(path: Path) -> tuple[int, int]:
    """统计 PPT 页数与含 [Sources] 的演讲者备注页数。"""
    slide_pattern = re.compile(r"^ppt/slides/slide\d+\.xml$", re.IGNORECASE)
    note_pattern = re.compile(r"^ppt/notesSlides/notesSlide\d+\.xml$", re.IGNORECASE)
    with zipfile.ZipFile(path) as archive:
        slide_count = sum(bool(slide_pattern.match(name)) for name in archive.namelist())
        source_notes = 0
        for member in archive.namelist():
            if not note_pattern.match(member):
                continue
            text = "\n".join(ElementTree.fromstring(archive.read(member)).itertext())
            source_notes += "[Sources]" in text
    return slide_count, source_notes


def _has_false_npu_pass(text: str) -> bool:
    """仅拦截把当前 NPU 状态写成 PASS 的明确声明，避免误伤自检 PASS。"""
    patterns = (
        r"(?:当前|本机|现阶段)[^\n。；]{0,50}\bNPU\b"
        r"[^\n。；]{0,50}\bPASS\b",
        r"\bNPU\b[^\n。；]{0,30}(?:状态|验收结论|当前结论)"
        r"\s*(?:为|是|[:：=])?\s*`?PASS`?",
    )
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


def audit_submission(project_root: Path) -> dict[str, Any]:
    root = project_root.resolve()
    checks: list[dict[str, Any]] = []
    source_texts: dict[Path, str] = {}
    extracted_metrics: dict[str, dict[str, float | None]] = {}

    for relative_path in SOURCE_FILES:
        path = root / relative_path
        exists = path.is_file()
        _add_check(
            checks,
            f"源材料存在：{relative_path.as_posix()}",
            exists,
            value=str(path),
            detail="README、解题文档源稿和 PPT 内容源稿必须齐全",
        )
        if exists:
            try:
                source_texts[relative_path] = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as error:
                _add_check(
                    checks,
                    f"源材料可读取：{relative_path.as_posix()}",
                    False,
                    value=type(error).__name__,
                    detail="源材料必须使用 UTF-8 编码且可读取",
                )

    for relative_path, text in source_texts.items():
        values: dict[str, float | None] = {}
        for metric, spec in METRIC_SPECS.items():
            value = _find_metric(text, metric)
            values[metric] = value
            passed = value is not None and abs(value - spec["expected"]) <= spec["tolerance"]
            _add_check(
                checks,
                f"{relative_path.as_posix()}：{metric}",
                passed,
                value=value,
                detail=(
                    f"预期 {spec['expected']}，允许误差 ±{spec['tolerance']}；"
                    "百分数和小数会统一换算"
                ),
            )
        extracted_metrics[relative_path.as_posix()] = values

    all_consistent = len(extracted_metrics) == len(SOURCE_FILES)
    for metric, spec in METRIC_SPECS.items():
        values = [
            metrics.get(metric)
            for metrics in extracted_metrics.values()
            if metrics.get(metric) is not None
        ]
        if len(values) != len(SOURCE_FILES):
            all_consistent = False
            continue
        if max(values) - min(values) > spec["tolerance"] * 2:
            all_consistent = False
    _add_check(
        checks,
        "历史基线口径一致",
        all_consistent,
        value=extracted_metrics,
        detail="三份源材料须一致呈现 66.12%、57.90%、64.09% 和 INT8 -37.75pp",
    )

    for relative_path in FINAL_ARTIFACTS:
        path = root / relative_path
        passed = path.is_file() and path.stat().st_size > 0
        _add_check(
            checks,
            f"最终产物存在：{relative_path.as_posix()}",
            passed,
            value=path.stat().st_size if path.is_file() else None,
            detail="最终 DOCX/PPTX 必须存在且文件非空",
        )

    ppt_path = root / FINAL_ARTIFACTS[1]
    if ppt_path.is_file():
        try:
            chart_values = _ppt_chart_series(ppt_path, "F1")
            chart_passed = chart_values is not None and all(
                abs(chart_values.get(name, -1.0) - expected) <= 0.000005
                for name, expected in EXPECTED_CLASS_F1.items()
            )
            _add_check(
                checks,
                "PPT 逐类 F1 图表口径",
                chart_passed,
                value=chart_values,
                detail=f"预期 {EXPECTED_CLASS_F1}",
            )
            slide_count, source_notes = _ppt_source_notes(ppt_path)
            _add_check(
                checks,
                "PPT 来源备注完整",
                slide_count > 0 and source_notes == slide_count,
                value={"slides": slide_count, "source_notes": source_notes},
                detail="每页演讲者备注都应包含 [Sources] 来源块",
            )
        except (ValueError, ElementTree.ParseError, zipfile.BadZipFile) as error:
            _add_check(
                checks,
                "PPT 图表与来源备注可审计",
                False,
                value=type(error).__name__,
                detail=str(error),
            )

    evidence_path = root / EXTERNAL_EVIDENCE
    evidence_exists = evidence_path.is_file()
    _add_check(
        checks,
        f"外部真实压力测试证据存在：{EXTERNAL_EVIDENCE.as_posix()}",
        evidence_exists,
        value=str(evidence_path),
        detail="Le2i 视频级二分类结果必须保存为结构化证据",
    )
    if evidence_exists:
        try:
            evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
            actual_metrics = {
                rule: {
                    metric: evidence["rules"][rule]["metrics"][metric]
                    for metric in expected
                }
                for rule, expected in EXPECTED_EXTERNAL_METRICS.items()
            }
            metrics_passed = all(
                abs(actual_metrics[rule][metric] - value) <= 0.0000005
                for rule, expected in EXPECTED_EXTERNAL_METRICS.items()
                for metric, value in expected.items()
            )
            evidence_boundary_passed = (
                evidence.get("frame_accuracy", {}).get("reported") is False
                and evidence.get("dataset", {}).get("videos") == 130
                and evidence.get("dataset", {}).get("frames") == 390
                and evidence.get("model", {}).get("sha256") == EXPECTED_MODEL_SHA256
            )
            _add_check(
                checks,
                "外部真实压力测试指标口径",
                metrics_passed,
                value=actual_metrics,
                detail=f"预期 {EXPECTED_EXTERNAL_METRICS}",
            )
            _add_check(
                checks,
                "外部真实压力测试边界",
                evidence_boundary_passed,
                value={
                    "frame_accuracy_reported": evidence.get("frame_accuracy", {}).get("reported"),
                    "videos": evidence.get("dataset", {}).get("videos"),
                    "frames": evidence.get("dataset", {}).get("frames"),
                    "model_sha256": evidence.get("model", {}).get("sha256"),
                },
                detail="不得报告逐帧准确率，样本量与模型哈希必须固定",
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            _add_check(
                checks,
                "外部真实压力测试证据可审计",
                False,
                value=type(error).__name__,
                detail=str(error),
            )

    model_path = root / MODEL_PATH
    actual_hash = _sha256(model_path) if model_path.is_file() else None
    _add_check(
        checks,
        "FP32 ONNX SHA-256",
        actual_hash == EXPECTED_MODEL_SHA256,
        value=actual_hash,
        detail=f"预期 {EXPECTED_MODEL_SHA256}",
    )

    material_paths = [root / path for path in (*SOURCE_FILES, *FINAL_ARTIFACTS)]
    for path in material_paths:
        if not path.is_file():
            continue
        try:
            text = _read_material(path)
        except (OSError, UnicodeError, zipfile.BadZipFile) as error:
            _add_check(
                checks,
                f"最终材料可审计：{path.relative_to(root).as_posix()}",
                False,
                value=type(error).__name__,
                detail="材料必须可读取，DOCX/PPTX 必须是有效 OOXML 压缩包",
            )
            continue

        found_placeholders = [
            placeholder for placeholder in PLACEHOLDERS if placeholder in text
        ]
        _add_check(
            checks,
            f"无占位符：{path.relative_to(root).as_posix()}",
            not found_placeholders,
            value=found_placeholders,
            detail="最终材料不得包含 [待填写] 或 [待测]",
        )
        _add_check(
            checks,
            f"NPU 状态真实：{path.relative_to(root).as_posix()}",
            not _has_false_npu_pass(text),
            value="未发现误标" if not _has_false_npu_pass(text) else "发现当前 NPU PASS 声明",
            detail="当前缺少真实板卡证据，不得把 NPU 状态写成 PASS",
        )

    failed = sum(check["status"] == "FAIL" for check in checks)
    return {
        "schema_version": 1,
        "status": "PASS" if failed == 0 else "FAIL",
        "project_root": str(root),
        "summary": {
            "total": len(checks),
            "pass": len(checks) - failed,
            "fail": failed,
        },
        "checks": checks,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="审计初赛提交材料的一致性和可追溯性")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="NPU_test 项目根目录",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="可选：把 JSON 审计结果写入指定文件",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    report = audit_submission(args.root)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
