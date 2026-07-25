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

MODEL_PATH = Path(
    "models/fall_mobilenetv3_small_v1/fall_classifier_fp32.onnx"
)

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
