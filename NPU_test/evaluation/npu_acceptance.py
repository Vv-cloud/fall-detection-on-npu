from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

from evaluation.classifier_accuracy import (
    normalize_manifest_image_path,
    verify_preparation_report,
)
from evaluation.event_metrics import EvaluationConfig, evaluate_dataset
from training.omnifall_archive import (
    OFFICIAL_ARCHIVE_SHA256,
    OFFICIAL_ARCHIVE_SIZE_BYTES,
    OFFICIAL_METADATA_REVISION,
    OFFICIAL_METADATA_SHA256,
)


NPU_PROVIDERS = {
    "VitisAIExecutionProvider",
    "OpenVINOExecutionProvider",
    "CANNExecutionProvider",
    "QNNExecutionProvider",
}
EXPECTED_CLASSES = ("standing", "bending", "sitting", "lying", "falling")
SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")
COMMIT_PATTERN = re.compile(r"^[0-9a-fA-F]{40}$")
BASE_PREPARATION_SCHEMA = "phasefall-omnifall-preparation-v1"
ROI_PREPARATION_SCHEMA = "phasefall-omnifall-roi-preparation-v1"
FORMAL_PREPARATION_SCHEMAS = {
    BASE_PREPARATION_SCHEMA,
    ROI_PREPARATION_SCHEMA,
}


def _is_number(value: Any, *, minimum: float = 0.0) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        converted = float(value)
    except (OverflowError, TypeError, ValueError):
        return False
    return math.isfinite(converted) and converted >= minimum


def _is_int(value: Any, *, minimum: int = 0) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= minimum
    )


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and SHA256_PATTERN.fullmatch(value) is not None


def _is_present(value: Any) -> bool:
    return value is not None and value != ""


def _official_preparation_identity(dataset: Any) -> bool:
    """直接与冻结常量核对正式数据身份，不信任报告中的布尔声明。"""

    if not isinstance(dataset, dict):
        return False
    archive = (
        dataset.get("archive")
        if isinstance(dataset.get("archive"), dict)
        else {}
    )
    metadata_coverage = (
        archive.get("metadata_coverage")
        if isinstance(archive.get("metadata_coverage"), dict)
        else {}
    )
    metadata_contract = (
        archive.get("metadata_contract")
        if isinstance(archive.get("metadata_contract"), dict)
        else {}
    )
    metadata = dataset.get("metadata")
    if not isinstance(metadata, list) or len(metadata) != len(
        OFFICIAL_METADATA_SHA256
    ):
        return False
    metadata_by_path = {
        item.get("path"): item
        for item in metadata
        if isinstance(item, dict)
        and isinstance(item.get("path"), str)
    }
    metadata_verified = (
        len(metadata_by_path) == len(metadata)
        and set(metadata_by_path) == set(OFFICIAL_METADATA_SHA256)
        and all(
            metadata_by_path[path].get("sha256") == expected_hash
            and metadata_by_path[path].get("expected_sha256")
            == expected_hash
            and metadata_by_path[path].get("official_sha256_verified")
            is True
            for path, expected_hash in OFFICIAL_METADATA_SHA256.items()
        )
    )
    archive_hash = archive.get("sha256")
    return (
        dataset.get("formal_eligible") is True
        and dataset.get("revision") == OFFICIAL_METADATA_REVISION
        and archive.get("formal_eligible") is True
        and archive.get("official_size_verified") is True
        and archive.get("official_sha256_verified") is True
        and archive.get("size_bytes") == OFFICIAL_ARCHIVE_SIZE_BYTES
        and isinstance(archive_hash, str)
        and archive_hash.casefold() == OFFICIAL_ARCHIVE_SHA256
        and archive.get("video_count") == 12_000
        and metadata_coverage.get("complete") is True
        and metadata_coverage.get("expected_video_count") == 12_000
        and metadata_coverage.get("matched_video_count") == 12_000
        and metadata_coverage.get("path_set_sha256_match") is True
        and metadata_contract.get("verified") is True
        and metadata_contract.get("total_video_count") == 12_000
        and metadata_contract.get("split_video_counts")
        == {"train": 9_600, "val": 1_200, "test": 1_200}
        and metadata_verified
    )


def _verify_official_metadata_files(
    preparation_root: Path,
) -> tuple[bool, dict[str, Any]]:
    """从 preparation 所在数据目录读取四个 metadata 并复算冻结哈希。"""

    evidence: dict[str, Any] = {}
    verified = True
    for relative_path, expected_hash in OFFICIAL_METADATA_SHA256.items():
        path = (preparation_root / relative_path).resolve()
        try:
            actual_hash = _sha256_file(path) if path.is_file() else None
        except OSError as exc:
            evidence[relative_path] = {
                "path": str(path),
                "error": f"{type(exc).__name__}: {exc}",
            }
            verified = False
            continue
        matches = actual_hash == expected_hash
        evidence[relative_path] = {
            "path": str(path),
            "sha256": actual_hash,
            "expected_sha256": expected_hash,
            "verified": matches,
        }
        verified = verified and matches
    return verified, evidence


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _onnx_parameter_count(path: Path) -> tuple[int | None, str | None]:
    try:
        import onnx
    except ImportError:
        return None, "当前环境未安装 onnx，无法独立复算参数量"
    try:
        model = onnx.load(str(path), load_external_data=False)
        total = 0
        for initializer in model.graph.initializer:
            count = 1
            for dimension in initializer.dims:
                count *= int(dimension)
            total += count
        return total, None
    except Exception as exc:  # ONNX 解析异常必须转为审计结论，不能崩溃
        return None, f"ONNX 解析失败：{type(exc).__name__}: {exc}"


def _json_safe(value: Any) -> Any:
    """保证审计报告即使面对 NaN 或异常嵌套类型也能输出标准 JSON。"""

    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, str):
        return value.encode("utf-8", errors="backslashreplace").decode("utf-8")
    if isinstance(value, dict):
        return {
            _json_safe(str(key)): _json_safe(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def _check(
    checks: list[dict[str, Any]],
    category: str,
    name: str,
    value: Any,
    *,
    available: bool,
    passed: bool = False,
    detail: str,
) -> None:
    checks.append(
        {
            "category": category,
            "name": name,
            "status": (
                "PASS" if available and passed else ("FAIL" if available else "BLOCKED")
            ),
            "value": _json_safe(value),
            "detail": detail,
        }
    )


def _path(value: Any, base_dir: Path) -> Path | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        candidate = Path(value)
        return (
            candidate if candidate.is_absolute() else base_dir / candidate
        ).resolve()
    except (OSError, ValueError):
        return None


def _check_file(
    checks: list[dict[str, Any]],
    category: str,
    name: str,
    value: Any,
    expected_sha256: Any,
    base_dir: Path,
) -> Path | None:
    path = _path(value, base_dir)
    provided = _is_present(value)
    try:
        exists = path is not None and path.is_file()
    except (OSError, ValueError):
        exists = False
    _check(
        checks,
        category,
        name,
        str(path) if path else value,
        available=provided,
        passed=exists,
        detail="必须提供可读取的真实证据文件",
    )
    if not exists or path is None:
        return None
    try:
        actual_hash = _sha256_file(path)
    except OSError as exc:
        _check(
            checks,
            category,
            f"{name} SHA-256",
            type(exc).__name__,
            available=True,
            passed=False,
            detail=f"证据文件读取失败：{exc}",
        )
        return None
    hash_available = _is_present(expected_sha256)
    _check(
        checks,
        category,
        f"{name} SHA-256",
        expected_sha256,
        available=hash_available,
        passed=_is_sha256(expected_sha256)
        and str(expected_sha256).lower() == actual_hash,
        detail=f"文件实算 SHA-256：{actual_hash}",
    )
    return path


def _check_optional_artifact(
    checks: list[dict[str, Any]],
    model: dict[str, Any],
    base_dir: Path,
) -> None:
    path_value = model.get("deployed_artifact_path")
    hash_value = model.get("deployed_artifact_sha256")
    size_value = model.get("deployed_artifact_size_bytes")
    if not _is_present(path_value) and not _is_present(hash_value) and size_value is None:
        return
    path = _check_file(
        checks,
        "NPU",
        "部署产物",
        path_value,
        hash_value,
        base_dir,
    )
    _check(
        checks,
        "NPU",
        "部署产物大小（信息项）",
        size_value,
        available=size_value is not None,
        passed=_is_int(size_value),
        detail="可选信息项；提供时必须为整数并与文件实际大小一致",
    )
    if path is not None and size_value is not None:
        try:
            actual_size = path.stat().st_size
        except OSError:
            actual_size = None
        _check(
            checks,
            "NPU",
            "部署产物大小一致性",
            size_value,
            available=_is_int(size_value),
            passed=_is_int(size_value)
            and actual_size is not None
            and size_value == actual_size,
            detail=f"文件实际大小：{actual_size} bytes",
        )


def _find_report_input(path_value: Any, roots: list[Path]) -> Path | None:
    if not isinstance(path_value, str) or not path_value.strip():
        return None
    try:
        candidate = Path(path_value)
    except (OSError, ValueError):
        return None
    if candidate.is_absolute():
        try:
            return candidate.resolve() if candidate.is_file() else None
        except (OSError, ValueError):
            return None
    for root in roots:
        try:
            resolved = (root / candidate).resolve()
            if resolved.is_file():
                return resolved
        except (OSError, ValueError):
            continue
    return None


def _find_report_directory(
    path_value: Any,
    roots: list[Path],
) -> Path | None:
    if not isinstance(path_value, str) or not path_value.strip():
        return None
    try:
        candidate = Path(path_value)
    except (OSError, ValueError):
        return None
    candidates = (
        [candidate]
        if candidate.is_absolute()
        else [root / candidate for root in roots]
    )
    for path in candidates:
        try:
            resolved = path.resolve()
            if resolved.is_dir():
                return resolved
        except (OSError, ValueError):
            continue
    return None


def _check_report_input_file(
    checks: list[dict[str, Any]],
    category: str,
    name: str,
    descriptor: Any,
    roots: list[Path],
) -> Path | None:
    if not isinstance(descriptor, dict):
        _check(
            checks,
            category,
            name,
            descriptor,
            available=_is_present(descriptor),
            detail="必须提供 path 与 sha256",
        )
        return None
    path_value = descriptor.get("path")
    expected_hash = descriptor.get("sha256")
    resolved = _find_report_input(path_value, roots)
    _check(
        checks,
        category,
        f"{name}路径",
        path_value,
        available=_is_present(path_value),
        passed=resolved is not None,
        detail="依次按报告目录、证据目录和当前项目目录解析",
    )
    if resolved is None:
        return None
    try:
        actual_hash = _sha256_file(resolved)
    except OSError as exc:
        _check(
            checks,
            category,
            f"{name} SHA-256",
            type(exc).__name__,
            available=True,
            passed=False,
            detail=f"输入文件读取失败：{exc}",
        )
        return None
    _check(
        checks,
        category,
        f"{name} SHA-256",
        expected_hash,
        available=_is_present(expected_hash),
        passed=_is_sha256(expected_hash)
        and str(expected_hash).lower() == actual_hash,
        detail=f"文件实算 SHA-256：{actual_hash}",
    )
    return resolved


def _load_json_report(
    checks: list[dict[str, Any]],
    category: str,
    name: str,
    value: Any,
    expected_sha256: Any,
    base_dir: Path,
) -> dict[str, Any] | None:
    path = _check_file(
        checks, category, f"{name}文件", value, expected_sha256, base_dir
    )
    if path is None:
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        _check(
            checks,
            category,
            f"{name} JSON",
            type(exc).__name__,
            available=True,
            passed=False,
            detail="已提供的报告必须是 UTF-8 JSON",
        )
        return None
    valid = isinstance(payload, dict)
    _check(
        checks,
        category,
        f"{name} JSON",
        type(payload).__name__,
        available=True,
        passed=valid,
        detail="报告根节点必须是 JSON object",
    )
    return payload if valid else None


def _validate_operator_report(
    checks: list[dict[str, Any]],
    execution: dict[str, Any],
    target: dict[str, Any],
    expected_model_sha256: Any,
    base_dir: Path,
) -> None:
    report = _load_json_report(
        checks,
        "NPU",
        "NPU 算子分配报告",
        execution.get("operator_allocation_report"),
        execution.get("operator_allocation_report_sha256"),
        base_dir,
    )
    if report is None:
        return
    schema = report.get("schema_version")
    _check(
        checks,
        "NPU",
        "NPU 算子分配报告 schema",
        schema,
        available=_is_present(schema),
        passed=schema == "fallguard-npu-operator-allocation-v1",
        detail="只接受 fallguard-npu-operator-allocation-v1",
    )
    npu_count = report.get("npu_operator_count")
    cpu_count = report.get("cpu_fallback_operator_count")
    runtime_kind = execution.get("runtime_kind")
    native_runtime = (
        execution.get("native_runtime")
        if isinstance(execution.get("native_runtime"), dict)
        else {}
    )
    runtime_backend = (
        execution.get("selected_provider")
        if runtime_kind == "onnxruntime"
        else native_runtime.get("name")
    )
    identity_valid = (
        _is_sha256(report.get("model_sha256"))
        and _is_sha256(expected_model_sha256)
        and str(report["model_sha256"]).lower()
        == str(expected_model_sha256).lower()
        and report.get("device_name") == target.get("device_name")
        and report.get("chip") == target.get("chip")
        and report.get("runtime_kind") == runtime_kind
        and report.get("runtime_backend") == runtime_backend
    )
    _check(
        checks,
        "NPU",
        "算子报告身份绑定",
        {
            "model_sha256": report.get("model_sha256"),
            "device_name": report.get("device_name"),
            "chip": report.get("chip"),
            "runtime_kind": report.get("runtime_kind"),
            "runtime_backend": report.get("runtime_backend"),
        },
        available=all(
            _is_present(report.get(key))
            for key in (
                "model_sha256",
                "device_name",
                "chip",
                "runtime_kind",
                "runtime_backend",
            )
        ),
        passed=identity_valid,
        detail="算子报告必须绑定本次模型、设备、芯片和实际 Runtime",
    )
    _check(
        checks,
        "NPU",
        "NPU 算子数量",
        npu_count,
        available=npu_count is not None,
        passed=_is_int(npu_count, minimum=1),
        detail="必须至少有一个算子实际分配到 NPU",
    )
    _check(
        checks,
        "NPU",
        "CPU 回退算子数量",
        cpu_count,
        available=cpu_count is not None,
        passed=_is_int(cpu_count) and cpu_count == 0,
        detail="必须为整数 0",
    )


def _validate_profiler_report(
    checks: list[dict[str, Any]],
    performance: dict[str, Any],
    target: dict[str, Any],
    execution: dict[str, Any],
    expected_model_sha256: Any,
    base_dir: Path,
) -> None:
    report = _load_json_report(
        checks,
        "NPU",
        "厂商 profiler 报告",
        performance.get("vendor_profiler_log"),
        performance.get("vendor_profiler_log_sha256"),
        base_dir,
    )
    if report is None:
        return
    schema = report.get("schema_version")
    _check(
        checks,
        "NPU",
        "厂商 profiler schema",
        schema,
        available=_is_present(schema),
        passed=schema == "fallguard-npu-profiler-v1",
        detail="只接受 fallguard-npu-profiler-v1",
    )
    reported_peak = report.get("npu_peak_storage_bytes")
    self_reported_peak = performance.get("npu_peak_storage_bytes")
    runtime_kind = execution.get("runtime_kind")
    native_runtime = (
        execution.get("native_runtime")
        if isinstance(execution.get("native_runtime"), dict)
        else {}
    )
    runtime_backend = (
        execution.get("selected_provider")
        if runtime_kind == "onnxruntime"
        else native_runtime.get("name")
    )
    identity_valid = (
        _is_sha256(report.get("model_sha256"))
        and _is_sha256(expected_model_sha256)
        and str(report["model_sha256"]).lower()
        == str(expected_model_sha256).lower()
        and report.get("device_name") == target.get("device_name")
        and report.get("chip") == target.get("chip")
        and report.get("runtime_kind") == runtime_kind
        and report.get("runtime_backend") == runtime_backend
    )
    _check(
        checks,
        "NPU",
        "profiler 身份绑定",
        {
            "model_sha256": report.get("model_sha256"),
            "device_name": report.get("device_name"),
            "chip": report.get("chip"),
            "runtime_kind": report.get("runtime_kind"),
            "runtime_backend": report.get("runtime_backend"),
        },
        available=all(
            _is_present(report.get(key))
            for key in (
                "model_sha256",
                "device_name",
                "chip",
                "runtime_kind",
                "runtime_backend",
            )
        ),
        passed=identity_valid,
        detail="profiler 必须绑定本次模型、设备、芯片与实际 Runtime",
    )
    _check(
        checks,
        "NPU",
        "profiler 峰值存储字段",
        reported_peak,
        available=reported_peak is not None,
        passed=_is_int(reported_peak),
        detail="profiler JSON 必须记录整数 npu_peak_storage_bytes",
    )
    _check(
        checks,
        "NPU",
        "profiler 峰值存储交叉核对",
        {
            "profiler": reported_peak,
            "evidence": self_reported_peak,
        },
        available=reported_peak is not None and self_reported_peak is not None,
        passed=_is_int(reported_peak)
        and _is_int(self_reported_peak)
        and reported_peak == self_reported_peak,
        detail="profiler 文件值必须与统一证据自报值一致",
    )
    measurement_valid = (
        report.get("input_resolution") == performance.get("input_resolution")
        and _is_int(report.get("warmup_runs"))
        and report.get("warmup_runs") == performance.get("warmup_runs")
        and _is_int(report.get("measured_runs"))
        and report.get("measured_runs") == performance.get("measured_runs")
        and _metric_close(
            report.get("end_to_end_p95_ms"),
            performance.get("end_to_end_p95_ms"),
        )
    )
    _check(
        checks,
        "NPU",
        "profiler 测量口径交叉核对",
        {
            "input_resolution": report.get("input_resolution"),
            "warmup_runs": report.get("warmup_runs"),
            "measured_runs": report.get("measured_runs"),
            "end_to_end_p95_ms": report.get("end_to_end_p95_ms"),
        },
        available=all(
            report.get(key) is not None
            for key in (
                "input_resolution",
                "warmup_runs",
                "measured_runs",
                "end_to_end_p95_ms",
            )
        ),
        passed=measurement_valid,
        detail="分辨率、预热、采样数与端到端 p95 必须与统一证据一致",
    )


def _status(checks: list[dict[str, Any]]) -> str:
    statuses = [item["status"] for item in checks]
    return "FAIL" if "FAIL" in statuses else ("BLOCKED" if "BLOCKED" in statuses else "PASS")


def _metric_close(reported: Any, calculated: Any) -> bool:
    return (
        _is_number(reported)
        and _is_number(calculated)
        and abs(float(reported) - float(calculated)) <= 1e-6
    )


def _wilson_interval(successes: int, trials: int) -> dict[str, float | str] | None:
    if trials <= 0:
        return None
    z = 1.959963984540054
    proportion = successes / trials
    denominator = 1.0 + (z * z / trials)
    center = (proportion + z * z / (2.0 * trials)) / denominator
    radius = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / trials
            + z * z / (4.0 * trials * trials)
        )
        / denominator
    )
    return {
        "method": "Wilson score",
        "confidence_level": 0.95,
        "lower": round(max(0.0, center - radius), 6),
        "upper": round(min(1.0, center + radius), 6),
    }


def _wilson_matches(reported: Any, expected: dict[str, Any] | None) -> bool:
    if expected is None:
        return reported is None
    return (
        isinstance(reported, dict)
        and reported.get("method") == expected["method"]
        and _metric_close(
            reported.get("confidence_level"),
            float(expected["confidence_level"]),
        )
        and _metric_close(reported.get("lower"), float(expected["lower"]))
        and _metric_close(reported.get("upper"), float(expected["upper"]))
    )


def _read_classifier_manifest(
    checks: list[dict[str, Any]],
    path: Path | None,
    data_root: Path | None,
    *,
    category: str,
) -> tuple[dict[str, int], int] | None:
    """读取正式清单，独立复算 support 与每张输入图片的 SHA-256。"""

    if path is None or data_root is None:
        return None
    try:
        frames_root = (data_root / "frames").resolve()
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = set(reader.fieldnames or [])
            if not {"image", "image_sha256", "class_index"} <= fields:
                raise ValueError(
                    "缺少 image、image_sha256 或 class_index 字段"
                )
            counts = {class_name: 0 for class_name in EXPECTED_CLASSES}
            images: set[str] = set()
            image_hash_count = 0
            for line_number, row in enumerate(reader, start=2):
                image = normalize_manifest_image_path(row.get("image"))
                image_key = image.casefold()
                if image_key in images:
                    raise ValueError(
                        f"第 {line_number} 行 image 规范化后重复：{image}"
                    )
                images.add(image_key)
                image_hash = str(row.get("image_sha256", "")).strip()
                if not _is_sha256(image_hash):
                    raise ValueError(
                        f"第 {line_number} 行 image_sha256 无效"
                    )
                relative_image = Path(image)
                image_path = (frames_root / relative_image).resolve()
                if frames_root not in image_path.parents:
                    raise ValueError(
                        f"第 {line_number} 行 image 越出 frames 目录"
                    )
                if not image_path.is_file():
                    raise FileNotFoundError(
                        f"第 {line_number} 行图片不存在：{image_path}"
                    )
                actual_image_hash = _sha256_file(image_path)
                if actual_image_hash != image_hash.casefold():
                    raise ValueError(
                        f"第 {line_number} 行图片 SHA-256 与 manifest 不一致"
                    )
                image_hash_count += 1
                raw_index = row.get("class_index")
                try:
                    class_index = int(str(raw_index))
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"第 {line_number} 行 class_index 不是整数"
                    ) from exc
                if str(class_index) != str(raw_index).strip():
                    raise ValueError(
                        f"第 {line_number} 行 class_index 不是规范整数"
                    )
                if not 0 <= class_index < len(EXPECTED_CLASSES):
                    raise ValueError(
                        f"第 {line_number} 行 class_index 超出五分类范围"
                    )
                counts[EXPECTED_CLASSES[class_index]] += 1
    except (OSError, UnicodeError, csv.Error, ValueError) as exc:
        _check(
            checks,
            category,
            "分类 manifest 内容",
            type(exc).__name__,
            available=True,
            passed=False,
            detail=f"清单必须可解析、路径唯一且类别索引有效：{exc}",
        )
        return None
    _check(
        checks,
        category,
        "分类 manifest 内容",
        {
            "class_counts": counts,
            "image_hashes": image_hash_count,
        },
        available=True,
        passed=bool(images),
        detail="从实际 CSV 统计逐类样本并逐图实算 SHA-256",
    )
    return (counts, image_hash_count) if images else None


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile / 100.0
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _validate_classifier_report(
    checks: list[dict[str, Any]],
    report: dict[str, Any] | None,
    expected_model_sha256: Any,
    *,
    base_dir: Path,
    report_dir: Path,
    category: str = "MODEL",
) -> dict[str, Any] | None:
    if report is None:
        return None

    schema = report.get("schema_version")
    _check(
        checks,
        category,
        "分类报告 schema",
        schema,
        available=_is_present(schema),
        passed=schema == "fallguard-classifier-accuracy-v1",
        detail="正式分类报告只接受 fallguard-classifier-accuracy-v1",
    )
    if schema != "fallguard-classifier-accuracy-v1":
        return None

    model = report.get("model") if isinstance(report.get("model"), dict) else {}
    model_hash = model.get("sha256")
    _check(
        checks,
        category,
        "分类报告模型哈希",
        model_hash,
        available=(
            _is_present(model_hash)
            and _is_present(expected_model_sha256)
        ),
        passed=_is_sha256(model_hash)
        and _is_sha256(expected_model_sha256)
        and model_hash.lower() == str(expected_model_sha256).lower(),
        detail="必须绑定本次验收模型 SHA-256",
    )
    classes = model.get("classes")
    _check(
        checks,
        category,
        "五分类顺序",
        classes,
        available=classes is not None,
        passed=classes == list(EXPECTED_CLASSES),
        detail=f"必须严格等于 {list(EXPECTED_CLASSES)}",
    )

    dataset = report.get("dataset") if isinstance(report.get("dataset"), dict) else {}
    manifest_hash = dataset.get("manifest_sha256")
    _check(
        checks,
        category,
        "分类测试清单哈希",
        manifest_hash,
        available=_is_present(manifest_hash),
        passed=_is_sha256(manifest_hash),
        detail="必须记录正式 test manifest SHA-256",
    )
    roots = [report_dir, base_dir, Path.cwd().resolve()]
    manifest_path = _check_report_input_file(
        checks,
        category,
        "分类 manifest",
        {
            "path": dataset.get("manifest"),
            "sha256": manifest_hash,
        },
        roots,
    )
    dataset_root = _find_report_directory(dataset.get("root"), roots)
    _check(
        checks,
        category,
        "分类数据根目录",
        dataset.get("root"),
        available=_is_present(dataset.get("root")),
        passed=dataset_root is not None,
        detail="必须能从分类报告附近解析 data_root 并读取 frames",
    )
    manifest_audit = _read_classifier_manifest(
        checks,
        manifest_path,
        dataset_root,
        category=category,
    )
    actual_manifest_counts = (
        manifest_audit[0] if manifest_audit is not None else None
    )
    actual_manifest_image_hashes = (
        manifest_audit[1] if manifest_audit is not None else None
    )
    limited = dataset.get("limited")
    _check(
        checks,
        category,
        "分类测试未截断",
        limited,
        available=isinstance(limited, bool),
        passed=limited is False,
        detail="正式测试不得使用 --limit",
    )
    dataset_kind = report.get("dataset_kind")
    _check(
        checks,
        category,
        "分类测试口径",
        dataset_kind,
        available=_is_present(dataset_kind),
        passed=dataset_kind in {"full-frame", "roi"},
        detail="正式门禁只接受 full-frame 或已批准的 roi 口径",
    )

    preparation = (
        report.get("dataset_preparation")
        if isinstance(report.get("dataset_preparation"), dict)
        else {}
    )
    preparation_path = _check_report_input_file(
        checks,
        category,
        "分类 preparation report",
        {
            "path": preparation.get("path"),
            "sha256": preparation.get("sha256"),
        },
        roots,
    )
    preparation_payload: dict[str, Any] | None = None
    if preparation_path is not None:
        try:
            loaded_preparation = json.loads(
                preparation_path.read_text(encoding="utf-8")
            )
            if not isinstance(loaded_preparation, dict):
                raise ValueError("根节点不是 JSON object")
            preparation_payload = loaded_preparation
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            _check(
                checks,
                category,
                "分类 preparation report 内容",
                type(exc).__name__,
                available=True,
                passed=False,
                detail=f"数据准备报告必须是 UTF-8 JSON object：{exc}",
            )
    archive = (
        preparation.get("archive")
        if isinstance(preparation.get("archive"), dict)
        else {}
    )
    class_coverage = (
        preparation.get("class_coverage")
        if isinstance(preparation.get("class_coverage"), dict)
        else {}
    )
    actual_preparation_consistent = False
    archive_file_verified = False
    official_archive_file_verified = False
    actual_official_identity = False
    metadata_files_verified = False
    source_preparation_verified = False
    formal_preparation_reverified = False
    actual_preparation_schema: Any = None
    if preparation_payload is not None and manifest_path is not None:
        try:
            reverification = verify_preparation_report(
                preparation_path,
                manifest_path,
                str(manifest_hash),
                dataset.get("manifest_samples"),
                actual_manifest_counts,
                require_formal=True,
            )
            formal_preparation_reverified = (
                reverification.get("formal_eligible") is True
                and reverification.get("schema_version")
                == preparation_payload.get("schema_version")
            )
            reverification_value: Any = {
                "schema_version": reverification.get("schema_version"),
                "split": reverification.get("split"),
            }
        except (
            OSError,
            OverflowError,
            RuntimeError,
            UnicodeError,
            json.JSONDecodeError,
            TypeError,
            ValueError,
        ) as exc:
            reverification_value = f"{type(exc).__name__}: {exc}"
        _check(
            checks,
            category,
            "分类 preparation 独立复核",
            reverification_value,
            available=True,
            passed=formal_preparation_reverified,
            detail="按 full-frame/ROI schema 重新核对源 manifest、源图和 bbox 派生链",
        )
        actual_preparation_schema = preparation_payload.get(
            "schema_version"
        )
        actual_splits = (
            preparation_payload.get("splits")
            if isinstance(preparation_payload.get("splits"), dict)
            else {}
        )
        matches = [
            (split_name, split_summary)
            for split_name, split_summary in actual_splits.items()
            if isinstance(split_summary, dict)
            and Path(str(split_summary.get("manifest", ""))).name
            == manifest_path.name
        ]
        actual_dataset = (
            preparation_payload.get("dataset")
            if isinstance(preparation_payload.get("dataset"), dict)
            else {}
        )
        actual_archive = (
            actual_dataset.get("archive")
            if isinstance(actual_dataset.get("archive"), dict)
            else {}
        )
        identity_preparation_path = preparation_path
        if actual_preparation_schema == BASE_PREPARATION_SCHEMA:
            source_preparation_verified = True
        elif actual_preparation_schema == ROI_PREPARATION_SCHEMA:
            source_descriptor = (
                preparation_payload.get("source_preparation")
                if isinstance(
                    preparation_payload.get("source_preparation"),
                    dict,
                )
                else {}
            )
            source_preparation_path = _find_report_input(
                source_descriptor.get("path"),
                [
                    preparation_path.parent,
                    report_dir,
                    base_dir,
                    Path.cwd().resolve(),
                ],
            )
            source_payload: dict[str, Any] | None = None
            actual_source_hash: str | None = None
            if source_preparation_path is not None:
                try:
                    actual_source_hash = _sha256_file(
                        source_preparation_path
                    )
                    loaded_source = json.loads(
                        source_preparation_path.read_text(encoding="utf-8")
                    )
                    if isinstance(loaded_source, dict):
                        source_payload = loaded_source
                except (OSError, UnicodeError, json.JSONDecodeError):
                    source_payload = None
            source_preparation_verified = (
                preparation_payload.get("formal_eligible") is True
                and source_preparation_path is not None
                and _is_sha256(source_descriptor.get("sha256"))
                and actual_source_hash
                == str(source_descriptor.get("sha256")).casefold()
                and source_descriptor.get("schema_version")
                == BASE_PREPARATION_SCHEMA
                and isinstance(source_payload, dict)
                and source_payload.get("schema_version")
                == BASE_PREPARATION_SCHEMA
                and source_payload.get("dataset") == actual_dataset
                and _official_preparation_identity(
                    source_payload.get("dataset")
                )
            )
            if source_preparation_path is not None:
                identity_preparation_path = source_preparation_path
            _check(
                checks,
                category,
                "ROI 源 preparation report",
                {
                    "path": str(source_preparation_path)
                    if source_preparation_path
                    else source_descriptor.get("path"),
                    "schema_version": source_descriptor.get(
                        "schema_version"
                    ),
                },
                available=bool(source_descriptor),
                passed=source_preparation_verified,
                detail="ROI 必须直接绑定可复算哈希的正式全帧 preparation",
            )
        actual_official_identity = _official_preparation_identity(
            actual_dataset
        )
        metadata_files_verified, metadata_file_evidence = (
            _verify_official_metadata_files(
                identity_preparation_path.parent
            )
        )
        _check(
            checks,
            category,
            "分类 metadata 实文件",
            metadata_file_evidence,
            available=True,
            passed=metadata_files_verified,
            detail="必须从 preparation 数据目录读取四个文件并复算冻结 SHA-256",
        )
        archive_roots = [
            preparation_path.parent,
            preparation_path.parent / "data_files",
            identity_preparation_path.parent,
            identity_preparation_path.parent / "data_files",
            report_dir,
            base_dir,
            Path.cwd().resolve(),
        ] if preparation_path is not None else roots
        archive_path = _find_report_input(
            actual_archive.get("path"),
            archive_roots,
        )
        if archive_path is not None:
            try:
                actual_archive_hash = _sha256_file(archive_path)
                archive_file_verified = (
                    _is_sha256(actual_archive.get("sha256"))
                    and actual_archive_hash
                    == str(actual_archive.get("sha256")).lower()
                    and _is_int(actual_archive.get("size_bytes"), minimum=1)
                    and actual_archive["size_bytes"] == archive_path.stat().st_size
                )
                official_archive_file_verified = (
                    archive_file_verified
                    and archive_path.stat().st_size
                    == OFFICIAL_ARCHIVE_SIZE_BYTES
                    and actual_archive_hash == OFFICIAL_ARCHIVE_SHA256
                )
                archive_value: Any = {
                    "path": str(archive_path),
                    "size_bytes": archive_path.stat().st_size,
                    "sha256": actual_archive_hash,
                }
                archive_detail = "实算数据归档大小与 SHA-256"
            except OSError as exc:
                archive_value = type(exc).__name__
                archive_detail = f"数据归档无法读取：{exc}"
        else:
            archive_value = actual_archive.get("path")
            archive_detail = "必须能从 preparation report 附近解析数据归档"
        _check(
            checks,
            category,
            "分类数据归档实文件",
            archive_value,
            available=archive_path is not None,
            passed=archive_file_verified,
            detail=archive_detail,
        )
        _check(
            checks,
            category,
            "分类官方数据身份",
            {
                "revision": actual_dataset.get("revision"),
                "archive_sha256": actual_archive.get("sha256"),
                "archive_size_bytes": actual_archive.get("size_bytes"),
            },
            available=True,
            passed=(
                actual_official_identity
                and official_archive_file_verified
                and metadata_files_verified
            ),
            detail=(
                "必须直接核对冻结的官方归档、metadata 和 12,000 路径契约"
            ),
        )
        actual_configuration = (
            preparation_payload.get("configuration")
            if isinstance(preparation_payload.get("configuration"), dict)
            else {}
        )
        if len(matches) == 1:
            actual_split, actual_summary = matches[0]
            actual_preparation_consistent = (
                actual_split == "test"
                and actual_preparation_schema
                in FORMAL_PREPARATION_SCHEMAS
                and actual_preparation_schema
                == preparation.get("schema_version")
                and formal_preparation_reverified
                and source_preparation_verified
                and actual_official_identity
                and official_archive_file_verified
                and metadata_files_verified
                and actual_summary.get("manifest_sha256") == manifest_hash
                and actual_summary.get("failures") == 0
                and actual_summary.get("selected_segments")
                == actual_summary.get("written_samples")
                == dataset.get("manifest_samples")
                and actual_summary.get("class_coverage") == class_coverage
                and actual_archive.get("sha256") == archive.get("sha256")
                and actual_dataset.get("metadata")
                == preparation.get("metadata")
                and (
                    actual_preparation_schema
                    == BASE_PREPARATION_SCHEMA
                    or (
                        actual_preparation_schema
                        == ROI_PREPARATION_SCHEMA
                        and isinstance(
                            preparation.get("roi_derivation"),
                            dict,
                        )
                    )
                )
                and actual_configuration.get("low_support_exceptions", {})
                == preparation.get("low_support_exceptions", {})
            )
    _check(
        checks,
        category,
        "分类 preparation report 内容一致性",
        {
            "path": str(preparation_path) if preparation_path else None,
            "split": preparation.get("split"),
        },
        available=preparation_payload is not None,
        passed=actual_preparation_consistent,
        detail=(
            "全帧或 ROI 准备报告必须唯一绑定 test manifest、官方源数据和逐类覆盖"
        ),
    )
    preparation_schema = preparation.get("schema_version")
    schema_matches_dataset_kind = (
        dataset_kind == "full-frame"
        and preparation_schema == BASE_PREPARATION_SCHEMA
    ) or (
        dataset_kind == "roi"
        and preparation_schema == ROI_PREPARATION_SCHEMA
    )
    prep_valid = (
        preparation.get("manifest_verified") is True
        and preparation.get("coverage_verified") is True
        and preparation_schema in FORMAL_PREPARATION_SCHEMAS
        and schema_matches_dataset_kind
        and preparation.get("split") == "test"
        and preparation.get("formal_eligible") is True
        and _is_sha256(preparation.get("sha256"))
        and _is_sha256(archive.get("sha256"))
        and str(archive.get("sha256")).casefold()
        == OFFICIAL_ARCHIVE_SHA256
        and archive.get("size_bytes") == OFFICIAL_ARCHIVE_SIZE_BYTES
        and archive.get("formal_eligible") is True
        and archive.get("official_size_verified") is True
        and archive.get("official_sha256_verified") is True
        and set(class_coverage) == set(EXPECTED_CLASSES)
        and actual_preparation_consistent
        and archive_file_verified
    )
    _check(
        checks,
        category,
        "分类数据准备证据",
        preparation,
        available=bool(preparation),
        passed=prep_valid,
        detail=(
            "必须验证正式 preparation、coverage、manifest 与官方数据归档哈希"
        ),
    )

    metrics = report.get("metrics") if isinstance(report.get("metrics"), dict) else {}
    matrix = metrics.get("confusion_matrix")
    matrix_valid = (
        isinstance(matrix, list)
        and len(matrix) == len(EXPECTED_CLASSES)
        and all(
            isinstance(row, list)
            and len(row) == len(EXPECTED_CLASSES)
            and all(
                isinstance(value, int)
                and not isinstance(value, bool)
                and 0 <= value <= 1_000_000_000
                for value in row
            )
            for row in matrix
        )
    )
    _check(
        checks,
        category,
        "分类混淆矩阵",
        matrix,
        available=matrix is not None,
        passed=matrix_valid,
        detail="必须是非负整数 5×5 矩阵",
    )
    class_rows = metrics.get("classes")
    class_rows_valid = (
        isinstance(class_rows, list)
        and len(class_rows) == len(EXPECTED_CLASSES)
        and [row.get("class") for row in class_rows if isinstance(row, dict)]
        == list(EXPECTED_CLASSES)
    )
    _check(
        checks,
        category,
        "分类逐类指标结构",
        class_rows,
        available=class_rows is not None,
        passed=class_rows_valid,
        detail="五个类别必须齐全、唯一且顺序固定",
    )
    if not matrix_valid or not class_rows_valid:
        return None

    total = sum(sum(row) for row in matrix)
    manifest_samples = dataset.get("manifest_samples")
    evaluated_samples = dataset.get("evaluated_samples")
    support_sum = sum(int(row["support"]) for row in class_rows if _is_number(row.get("support")))
    sample_consistent = (
        _is_int(manifest_samples)
        and _is_int(evaluated_samples)
        and manifest_samples == evaluated_samples == total == support_sum
        and actual_manifest_counts is not None
        and sum(actual_manifest_counts.values()) == total
    )
    _check(
        checks,
        category,
        "分类样本数一致性",
        {
            "manifest": manifest_samples,
            "evaluated": evaluated_samples,
            "matrix": total,
            "support": support_sum,
        },
        available=manifest_samples is not None and evaluated_samples is not None,
        passed=sample_consistent,
        detail="manifest、实测、混淆矩阵与 support 样本数必须一致",
    )
    image_hashes_verified = dataset.get("image_hashes_verified")
    all_image_hashes_verified = dataset.get(
        "all_evaluated_image_hashes_verified"
    )
    image_hash_evidence_valid = (
        _is_int(image_hashes_verified, minimum=1)
        and all_image_hashes_verified is True
        and image_hashes_verified
        == manifest_samples
        == evaluated_samples
        == actual_manifest_image_hashes
    )
    _check(
        checks,
        category,
        "分类图片哈希复算证据",
        {
            "reported_verified": image_hashes_verified,
            "manifest_hashes": actual_manifest_image_hashes,
            "all_verified": all_image_hashes_verified,
        },
        available=(
            image_hashes_verified is not None
            or all_image_hashes_verified is not None
        ),
        passed=image_hash_evidence_valid,
        detail="正式报告必须证明推理前逐图复算 SHA-256 且覆盖全部样本",
    )

    calculated_classes: list[dict[str, float | int | str]] = []
    class_metrics_consistent = True
    class_ci_consistent = True
    support_ready = True
    for index, class_name in enumerate(EXPECTED_CLASSES):
        tp = matrix[index][index]
        fp = sum(matrix[row][index] for row in range(len(EXPECTED_CLASSES))) - tp
        fn = sum(matrix[index]) - tp
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        support = sum(matrix[index])
        row = class_rows[index]
        coverage = (
            class_coverage.get(class_name)
            if isinstance(class_coverage.get(class_name), dict)
            else {}
        )
        if support >= 160:
            coverage_valid = (
                coverage.get("coverage_status") == "PASS"
                and coverage.get("selected_segments") == support
                and coverage.get("written_samples") == support
                and _is_int(coverage.get("available_segments"), minimum=support)
                and _is_int(coverage.get("unique_videos"), minimum=1)
                and coverage["unique_videos"] <= support
            )
            support_detail = "support≥160，且覆盖证据必须与正式 manifest 一致"
        else:
            exception = (
                preparation.get("low_support_exceptions", {}).get(class_name)
                if isinstance(preparation.get("low_support_exceptions"), dict)
                and isinstance(
                    preparation.get("low_support_exceptions", {}).get(class_name),
                    dict,
                )
                else {}
            )
            declared = exception.get("test")
            coverage_valid = (
                preparation.get("coverage_verified") is True
                and coverage.get("coverage_status") == "LOW_SUPPORT"
                and _is_int(declared, minimum=1)
                and coverage.get("low_support_expected_available") == declared
                and coverage.get("available_segments")
                == coverage.get("selected_segments")
                == coverage.get("written_samples")
                == support
                == declared
                and _is_int(coverage.get("unique_videos"), minimum=1)
                and coverage["unique_videos"] <= support
            )
            support_detail = (
                "LOW_SUPPORT 稀缺例外；以实际独立视频数评估并标记低置信度"
            )
        support_ready = support_ready and coverage_valid
        consistent = (
            row.get("support") == support
            and actual_manifest_counts is not None
            and actual_manifest_counts.get(class_name) == support
            and _metric_close(row.get("precision"), precision)
            and _metric_close(row.get("recall"), recall)
            and _metric_close(row.get("f1"), f1)
        )
        class_metrics_consistent = class_metrics_consistent and consistent
        expected_precision_ci = _wilson_interval(tp, tp + fp)
        expected_recall_ci = _wilson_interval(tp, tp + fn)
        precision_ci_consistent = _wilson_matches(
            row.get("precision_ci95"),
            expected_precision_ci,
        )
        recall_ci_consistent = _wilson_matches(
            row.get("recall_ci95"),
            expected_recall_ci,
        )
        class_ci_consistent = (
            class_ci_consistent
            and precision_ci_consistent
            and recall_ci_consistent
        )
        _check(
            checks,
            category,
            f"{class_name} 指标一致性",
            row,
            available=True,
            passed=consistent,
            detail="逐类指标必须可由混淆矩阵复算",
        )
        _check(
            checks,
            category,
            f"{class_name} 样本规模",
            {"support": support, "coverage": coverage},
            available=coverage_valid,
            passed=coverage_valid,
            detail=support_detail,
        )
        _check(
            checks,
            category,
            f"{class_name} Precision 95% CI",
            row.get("precision_ci95"),
            available="precision_ci95" in row,
            passed=precision_ci_consistent,
            detail="必须与混淆矩阵复算的 95% Wilson 区间一致",
        )
        _check(
            checks,
            category,
            f"{class_name} Recall 95% CI",
            row.get("recall_ci95"),
            available="recall_ci95" in row,
            passed=recall_ci_consistent,
            detail="必须与混淆矩阵复算的 95% Wilson 区间一致",
        )
        calculated_classes.append(
            {
                "class": class_name,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }
        )

    accuracy = sum(matrix[index][index] for index in range(len(EXPECTED_CLASSES))) / max(total, 1)
    macro_f1 = sum(float(row["f1"]) for row in calculated_classes) / len(EXPECTED_CLASSES)
    accuracy_consistent = _metric_close(metrics.get("accuracy"), accuracy)
    macro_f1_consistent = _metric_close(metrics.get("macro_f1"), macro_f1)
    accuracy_ci_consistent = _wilson_matches(
        metrics.get("accuracy_ci95"),
        _wilson_interval(
            sum(
                matrix[index][index]
                for index in range(len(EXPECTED_CLASSES))
            ),
            total,
        ),
    )
    _check(
        checks,
        category,
        "分类 Accuracy 一致性",
        metrics.get("accuracy"),
        available=metrics.get("accuracy") is not None,
        passed=accuracy_consistent,
        detail="Accuracy 必须可由混淆矩阵复算",
    )
    _check(
        checks,
        category,
        "分类 Macro-F1 一致性",
        metrics.get("macro_f1"),
        available=metrics.get("macro_f1") is not None,
        passed=macro_f1_consistent,
        detail="Macro-F1 必须可由混淆矩阵复算",
    )
    _check(
        checks,
        category,
        "分类 Accuracy 95% CI",
        metrics.get("accuracy_ci95"),
        available="accuracy_ci95" in metrics,
        passed=accuracy_ci_consistent,
        detail="必须与混淆矩阵复算的 95% Wilson 区间一致",
    )
    scale_ready = support_ready
    formal_ready = (
        prep_valid
        and sample_consistent
        and scale_ready
        and class_metrics_consistent
        and class_ci_consistent
        and accuracy_consistent
        and accuracy_ci_consistent
        and macro_f1_consistent
        and _is_sha256(model_hash)
        and _is_sha256(expected_model_sha256)
        and model_hash.lower() == str(expected_model_sha256).lower()
    )
    if formal_ready:
        for row in calculated_classes:
            class_name = str(row["class"])
            recall = float(row["recall"])
            f1 = float(row["f1"])
            _check(
                checks,
                category,
                f"{class_name} Recall",
                recall,
                available=True,
                passed=recall >= (0.80 if class_name == "falling" else 0.60),
                detail="falling 最低 0.80，其余类别最低 0.60",
            )
            _check(
                checks,
                category,
                f"{class_name} F1",
                f1,
                available=True,
                passed=f1 >= (0.75 if class_name == "falling" else 0.50),
                detail="falling 最低 0.75，其余类别最低 0.50",
            )
        falling = calculated_classes[-1]
        _check(
            checks,
            category,
            "falling Precision",
            falling["precision"],
            available=True,
            passed=float(falling["precision"]) >= 0.75,
            detail="内部最低线 0.75",
        )
        _check(checks, category, "五分类 Accuracy", accuracy, available=True, passed=accuracy >= 0.75, detail="内部最低线 0.75")
        _check(checks, category, "五分类 Macro-F1", macro_f1, available=True, passed=macro_f1 >= 0.70, detail="内部最低线 0.70")
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "falling_recall": float(calculated_classes[-1]["recall"]),
        "manifest_sha256": manifest_hash,
        "model_sha256": model_hash,
        "formal_ready": formal_ready,
    }


def _event_counts_and_metrics(
    checks: list[dict[str, Any]],
    name: str,
    section: Any,
    *,
    require_scale: bool,
    category: str = "MODEL",
) -> dict[str, Any] | None:
    if not isinstance(section, dict):
        _check(
            checks,
            category,
            f"{name}事件结构",
            section,
            available=section is not None,
            passed=False,
            detail="必须包含 counts、metrics 和 matches",
        )
        return None
    counts = section.get("counts") if isinstance(section.get("counts"), dict) else {}
    metrics = section.get("metrics") if isinstance(section.get("metrics"), dict) else {}
    needed_counts = (
        "tp",
        "fp",
        "fn",
        "ground_truth_events",
        "predicted_events",
        "negative_videos",
        "false_alarms_on_negative_videos",
    )
    counts_valid = all(
        isinstance(counts.get(key), int)
        and not isinstance(counts.get(key), bool)
        and 0 <= counts[key] <= 1_000_000_000
        for key in needed_counts
    )
    if counts_valid:
        counts_valid = (
            counts["ground_truth_events"] == counts["tp"] + counts["fn"]
            and counts["predicted_events"] == counts["tp"] + counts["fp"]
            and counts["false_alarms_on_negative_videos"] <= counts["fp"]
        )
    _check(
        checks,
        category,
        f"{name}事件计数一致性",
        counts,
        available=bool(counts),
        passed=counts_valid,
        detail="事件计数必须为非负整数且满足 GT=TP+FN、Pred=TP+FP",
    )
    negative_duration = metrics.get("negative_duration_s")
    negative_duration_value = (
        float(negative_duration) if _is_number(negative_duration) else None
    )
    negative_hours = (
        negative_duration_value / 3600.0
        if negative_duration_value is not None
        else None
    )
    duration_valid = (
        negative_hours is not None
        and math.isfinite(negative_hours)
        and negative_hours > 0
    )
    total_duration = metrics.get("total_duration_s")
    total_duration_valid = (
        _is_number(total_duration)
        and float(total_duration) >= negative_duration_value
        if duration_valid
        else False
    )
    _check(
        checks,
        category,
        f"{name}负样本时长",
        negative_duration,
        available=negative_duration is not None,
        passed=duration_valid,
        detail="必须为大于 0 的有限数",
    )
    _check(
        checks,
        category,
        f"{name}总视频时长",
        total_duration,
        available=total_duration is not None,
        passed=total_duration_valid,
        detail="必须为有限数且不小于负样本时长",
    )
    if not counts_valid or not duration_valid or not total_duration_valid:
        return None

    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    fa_h = counts["false_alarms_on_negative_videos"] / negative_hours
    calculated = {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_alarms_per_hour": fa_h,
    }
    metrics_consistent = True
    for key, value in calculated.items():
        consistent = _metric_close(metrics.get(key), value)
        metrics_consistent = metrics_consistent and consistent
        _check(
            checks,
            category,
            f"{name} {key} 一致性",
            metrics.get(key),
            available=metrics.get(key) is not None,
            passed=consistent,
            detail="事件指标必须可由计数与负样本时长复算",
        )
    if require_scale:
        _check(
            checks,
            category,
            "正式跌倒事件规模",
            counts["ground_truth_events"],
            available=counts["ground_truth_events"] >= 50,
            passed=counts["ground_truth_events"] >= 50,
            detail="低于 50 属于证据不足，门禁为 BLOCKED",
        )
        _check(
            checks,
            category,
            "正式负样本时长规模",
            negative_duration,
            available=float(negative_duration) >= 36_000,
            passed=float(negative_duration) >= 36_000,
            detail="低于 10 小时属于证据不足，门禁为 BLOCKED",
        )
    return {
        **calculated,
        "counts": counts,
        "negative_duration_s": negative_duration_value,
        "total_duration_s": float(total_duration),
        "metrics_consistent": metrics_consistent,
        "scale_ready": (
            not require_scale
            or (
                counts["ground_truth_events"] >= 50
                and float(negative_duration) >= 36_000
            )
        ),
    }


def _validate_event_report(
    checks: list[dict[str, Any]],
    report: dict[str, Any] | None,
    expected_model_sha256: Any,
    domain_evidence: Any,
    *,
    base_dir: Path,
    report_dir: Path,
    category: str = "MODEL",
) -> dict[str, Any] | None:
    if report is None:
        return None
    schema = report.get("schema_version")
    _check(
        checks,
        category,
        "事件报告 schema",
        schema,
        available=_is_present(schema),
        passed=schema == "fallguard-event-accuracy-v1",
        detail="旧事件 JSON 缺少可追溯字段，只能判为 BLOCKED",
    )
    if schema != "fallguard-event-accuracy-v1":
        return None

    inputs = report.get("inputs") if isinstance(report.get("inputs"), dict) else {}
    gt_input = inputs.get("ground_truth") if isinstance(inputs.get("ground_truth"), dict) else {}
    pred_input = inputs.get("predictions") if isinstance(inputs.get("predictions"), dict) else {}
    manifest_input = (
        inputs.get("input_manifest")
        if isinstance(inputs.get("input_manifest"), dict)
        else {}
    )
    model_input = inputs.get("model") if isinstance(inputs.get("model"), dict) else {}
    roots = [report_dir, base_dir, Path.cwd().resolve()]
    gt_path = _check_report_input_file(
        checks, category, "事件真实标注", gt_input, roots
    )
    pred_path = _check_report_input_file(
        checks, category, "事件预测", pred_input, roots
    )
    manifest_path = _check_report_input_file(
        checks, category, "事件 manifest", manifest_input, roots
    )
    model_path = _check_report_input_file(
        checks, category, "事件模型", model_input, roots
    )

    nested_model_hash = model_input.get("sha256")
    nested_manifest_hash = manifest_input.get("sha256")
    legacy_model_hash = pred_input.get("model_sha256")
    legacy_manifest_hash = pred_input.get("manifest_sha256")
    if _is_present(nested_model_hash) and _is_present(legacy_model_hash):
        _check(
            checks,
            category,
            "事件模型哈希新旧字段一致",
            {"nested": nested_model_hash, "legacy": legacy_model_hash},
            available=True,
            passed=str(nested_model_hash).lower() == str(legacy_model_hash).lower(),
            detail="nested inputs.model 优先；旧字段若同时存在必须一致",
        )
    if _is_present(nested_manifest_hash) and _is_present(legacy_manifest_hash):
        _check(
            checks,
            category,
            "事件 manifest 哈希新旧字段一致",
            {"nested": nested_manifest_hash, "legacy": legacy_manifest_hash},
            available=True,
            passed=str(nested_manifest_hash).lower()
            == str(legacy_manifest_hash).lower(),
            detail="nested inputs.input_manifest 优先；旧字段若同时存在必须一致",
        )
    prediction_model_hash = nested_model_hash or legacy_model_hash
    prediction_manifest_hash = nested_manifest_hash or legacy_manifest_hash
    failures_count = (
        pred_input.get("failures_count")
        if "failures_count" in pred_input
        else pred_input.get("failures")
    )
    _check(
        checks,
        category,
        "事件预测失败数",
        failures_count,
        available=failures_count is not None,
        passed=_is_int(failures_count) and failures_count == 0,
        detail="必须是严格整数 0，布尔值不合法",
    )
    prediction_traceable = (
        _is_sha256(pred_input.get("sha256"))
        and pred_input.get("schema_version") == "fallguard-predictions-v1"
        and _is_int(failures_count)
        and failures_count == 0
        and _is_sha256(prediction_model_hash)
        and _is_sha256(prediction_manifest_hash)
        and str(prediction_model_hash).lower()
        == str(expected_model_sha256).lower()
        and gt_path is not None
        and pred_path is not None
        and manifest_path is not None
        and model_path is not None
    )
    _check(
        checks,
        category,
        "事件预测输入可追溯性",
        pred_input,
        available=(
            bool(pred_input)
            and _is_present(expected_model_sha256)
        ),
        passed=prediction_traceable,
        detail="预测 JSON 必须零失败，并绑定部署模型、事件 manifest 与 SHA-256",
    )
    prediction_payload: dict[str, Any] | None = None
    if pred_path is not None:
        try:
            loaded_predictions = json.loads(pred_path.read_text(encoding="utf-8"))
            prediction_payload = (
                loaded_predictions if isinstance(loaded_predictions, dict) else None
            )
        except (OSError, UnicodeError, ValueError):
            prediction_payload = None
        actual_failures = (
            prediction_payload.get("failures")
            if isinstance(prediction_payload, dict)
            else None
        )
        actual_model = (
            prediction_payload.get("model")
            if isinstance(prediction_payload, dict)
            and isinstance(prediction_payload.get("model"), dict)
            else {}
        )
        actual_manifest = (
            prediction_payload.get("input_manifest")
            if isinstance(prediction_payload, dict)
            and isinstance(prediction_payload.get("input_manifest"), dict)
            else {}
        )
        payload_consistent = (
            isinstance(prediction_payload, dict)
            and prediction_payload.get("schema_version")
            == "fallguard-predictions-v1"
            and isinstance(actual_failures, list)
            and len(actual_failures) == failures_count
            and actual_model.get("sha256") == prediction_model_hash
            and actual_manifest.get("sha256") == prediction_manifest_hash
        )
        _check(
            checks,
            category,
            "事件预测文件内容一致性",
            {
                "schema_version": (
                    prediction_payload.get("schema_version")
                    if isinstance(prediction_payload, dict)
                    else None
                ),
                "failures_count": (
                    len(actual_failures)
                    if isinstance(actual_failures, list)
                    else None
                ),
                "model_sha256": actual_model.get("sha256"),
                "manifest_sha256": actual_manifest.get("sha256"),
            },
            available=True,
            passed=payload_consistent,
            detail="描述字段必须与实际 predictions JSON 内容一致",
        )
        prediction_traceable = prediction_traceable and payload_consistent

    config = report.get("config") if isinstance(report.get("config"), dict) else {}
    config_frozen = (
        _is_number(config.get("cooldown_s"))
        and float(config["cooldown_s"]) == 5.0
        and _is_number(config.get("tolerance_before_s"))
        and float(config["tolerance_before_s"]) == 0.0
        and _is_number(config.get("tolerance_after_s"))
        and float(config["tolerance_after_s"]) == 2.0
    )
    _check(
        checks,
        category,
        "事件匹配参数冻结",
        config,
        available=bool(config),
        passed=config_frozen,
        detail="正式口径固定为 cooldown=5s、before=0s、after=2s",
    )

    source_recomputed_consistent = False
    manifest_content_consistent = False
    ground_truth_payload: dict[str, Any] | None = None
    if gt_path is not None and pred_path is not None and manifest_path is not None:
        try:
            loaded_ground_truth = json.loads(gt_path.read_text(encoding="utf-8"))
            loaded_manifest = json.loads(
                manifest_path.read_text(encoding="utf-8")
            )
            if not isinstance(loaded_ground_truth, dict):
                raise ValueError("ground truth 根节点不是 JSON object")
            ground_truth_payload = loaded_ground_truth
            if not isinstance(loaded_manifest, dict):
                raise ValueError("input manifest 根节点不是 JSON object")
            if prediction_payload is None:
                raise ValueError("predictions 根节点不是 JSON object")
            if (
                loaded_ground_truth.get("schema_version") != "fallguard-events-v1"
                or gt_input.get("schema_version") != "fallguard-events-v1"
            ):
                raise ValueError("ground truth schema_version 不受支持")
            if not config_frozen:
                raise ValueError("事件匹配参数尚未冻结")

            def video_ids(payload: dict[str, Any], label: str) -> set[str]:
                videos = payload.get("videos")
                if not isinstance(videos, list) or not videos:
                    raise ValueError(f"{label} 必须包含非空 videos 数组")
                identifiers: list[str] = []
                for index, video in enumerate(videos, start=1):
                    if not isinstance(video, dict):
                        raise ValueError(f"{label} 第 {index} 项不是 object")
                    video_id = str(video.get("video_id", "")).strip()
                    if not video_id:
                        raise ValueError(f"{label} 第 {index} 项缺少 video_id")
                    identifiers.append(video_id)
                if len(set(identifiers)) != len(identifiers):
                    raise ValueError(f"{label} 存在重复 video_id")
                return set(identifiers)

            manifest_ids = video_ids(loaded_manifest, "input manifest")
            ground_truth_ids = video_ids(loaded_ground_truth, "ground truth")
            prediction_ids = video_ids(prediction_payload, "predictions")
            prediction_manifest = (
                prediction_payload.get("input_manifest")
                if isinstance(prediction_payload.get("input_manifest"), dict)
                else {}
            )
            manifest_content_consistent = (
                manifest_ids == ground_truth_ids == prediction_ids
                and prediction_manifest.get("videos") == len(manifest_ids)
                and loaded_manifest.get("schema_version")
                in {None, "fallguard-input-manifest-v1"}
            )
            recomputed = evaluate_dataset(
                loaded_ground_truth,
                prediction_payload,
                EvaluationConfig(
                    cooldown_s=float(config["cooldown_s"]),
                    tolerance_before_s=float(config["tolerance_before_s"]),
                    tolerance_after_s=float(config["tolerance_after_s"]),
                ),
            )
            source_recomputed_consistent = (
                recomputed.get("overall") == report.get("overall")
                and recomputed.get("by_domain") == report.get("by_domain")
            )
            recompute_value: Any = {
                "overall_matches": recomputed.get("overall") == report.get("overall"),
                "by_domain_matches": recomputed.get("by_domain")
                == report.get("by_domain"),
            }
            recompute_detail = (
                "使用实际 ground truth 与 predictions 调用同一事件评测器复算"
            )
        except Exception as exc:  # 畸形源数据必须变成 FAIL，不能令审计器崩溃
            recompute_value = type(exc).__name__
            recompute_detail = f"事件源文件无法复算：{exc}"
        _check(
            checks,
            category,
            "事件源数据复算一致性",
            recompute_value,
            available=True,
            passed=source_recomputed_consistent,
            detail=recompute_detail,
        )
        _check(
            checks,
            category,
            "事件 manifest 视频集合一致性",
            (
                {
                    "manifest": len(manifest_ids),
                    "ground_truth": len(ground_truth_ids),
                    "predictions": len(prediction_ids),
                }
                if "manifest_ids" in locals()
                and "ground_truth_ids" in locals()
                and "prediction_ids" in locals()
                else None
            ),
            available=True,
            passed=manifest_content_consistent,
            detail="manifest、ground truth 与 predictions 的唯一 video_id 集合必须相同",
        )

    overall = _event_counts_and_metrics(
        checks,
        "总体",
        report.get("overall"),
        require_scale=True,
        category=category,
    )
    overall_section = report.get("overall") if isinstance(report.get("overall"), dict) else {}
    overall_metrics = (
        overall_section.get("metrics")
        if isinstance(overall_section.get("metrics"), dict)
        else {}
    )
    matches = overall_section.get("matches")
    delays = (
        [float(item["delay_s"]) for item in matches if isinstance(item, dict) and _is_number(item.get("delay_s"))]
        if isinstance(matches, list)
        else []
    )
    delay_structure_valid = (
        isinstance(matches, list)
        and len(delays) == len(matches)
        and bool(delays)
        and isinstance(overall_section.get("counts"), dict)
        and len(delays) == overall_section["counts"].get("tp")
    )
    _check(
        checks,
        category,
        "事件 TTD 明细",
        len(delays),
        available=matches is not None,
        passed=delay_structure_valid,
        detail="必须保存每个命中事件的非负 delay_s",
    )
    delay_metrics_consistent = False
    median = p95 = None
    if delay_structure_valid:
        median = _percentile(delays, 50)
        p95 = _percentile(delays, 95)
        median_consistent = _metric_close(
            overall_metrics.get("ttd_median_s"), median
        )
        p95_consistent = _metric_close(overall_metrics.get("ttd_p95_s"), p95)
        delay_metrics_consistent = median_consistent and p95_consistent
        _check(
            checks,
            category,
            "TTD p50 一致性",
            overall_metrics.get("ttd_median_s"),
            available=overall_metrics.get("ttd_median_s") is not None,
            passed=median_consistent,
            detail="TTD p50 必须可由 matches 复算",
        )
        _check(
            checks,
            category,
            "TTD p95 一致性",
            overall_metrics.get("ttd_p95_s"),
            available=overall_metrics.get("ttd_p95_s") is not None,
            passed=p95_consistent,
            detail="TTD p95 必须可由 matches 复算",
        )

    by_domain = report.get("by_domain") if isinstance(report.get("by_domain"), dict) else {}
    domain_results: dict[str, dict[str, float] | None] = {}
    for domain in ("rgb", "ir"):
        present = domain in by_domain
        _check(
            checks,
            category,
            f"{domain.upper()} 分域报告",
            by_domain.get(domain),
            available=present,
            passed=present and isinstance(by_domain.get(domain), dict),
            detail="RGB 与真实 IR 必须分别报告",
        )
        domain_results[domain] = _event_counts_and_metrics(
            checks,
            domain.upper(),
            by_domain.get(domain),
            require_scale=False,
            category=category,
        ) if present else None
        section = by_domain.get(domain) if isinstance(by_domain.get(domain), dict) else {}
        counts = section.get("counts") if isinstance(section.get("counts"), dict) else {}
        gt_count = counts.get("ground_truth_events")
        _check(
            checks,
            category,
            f"{domain.upper()} 事件规模",
            gt_count,
            available=_is_int(gt_count) and gt_count >= 20,
            passed=_is_int(gt_count) and gt_count >= 20,
            detail="低于 20 属于证据不足，门禁为 BLOCKED",
        )

    ir_meta = (
        domain_evidence.get("ir")
        if isinstance(domain_evidence, dict)
        and isinstance(domain_evidence.get("ir"), dict)
        else {}
    )
    ir_source_report = _load_json_report(
        checks,
        category,
        "真实红外来源报告",
        ir_meta.get("metadata_report"),
        ir_meta.get("metadata_report_sha256"),
        base_dir,
    )
    ir_source_valid = False
    if ir_source_report is not None and ground_truth_payload is not None:
        ir_videos = [
            video
            for video in ground_truth_payload.get("videos", [])
            if isinstance(video, dict)
            and str(video.get("domain", "")).lower() == "ir"
        ]
        ir_source_valid = (
            ir_source_report.get("schema_version")
            == "fallguard-ir-source-v1"
            and ir_source_report.get("domain") == "ir"
            and ir_source_report.get("capture_type") == "real"
            and isinstance(ir_source_report.get("sensor_model"), str)
            and bool(ir_source_report["sensor_model"].strip())
            and _is_int(ir_source_report.get("source_videos"), minimum=1)
            and ir_source_report.get("source_videos") == len(ir_videos)
            and ir_source_report.get("ground_truth_sha256")
            == gt_input.get("sha256")
            and ir_source_report.get("input_manifest_sha256")
            == manifest_input.get("sha256")
        )
    _check(
        checks,
        category,
        "真实红外来源",
        {
            "declaration": ir_meta.get("capture_type"),
            "metadata": ir_source_report,
        },
        available=ir_source_report is not None,
        passed=ir_meta.get("capture_type") == "real" and ir_source_valid,
        detail="必须由哈希绑定的真实 IR 采集元数据证明，灰度 RGB 或合成红外无效",
    )

    rgb, ir = domain_results["rgb"], domain_results["ir"]
    aggregate_consistent = False
    if overall is not None and rgb is not None and ir is not None:
        count_keys = (
            "tp",
            "fp",
            "fn",
            "ground_truth_events",
            "predicted_events",
            "negative_videos",
            "false_alarms_on_negative_videos",
        )
        aggregate_consistent = all(
            overall["counts"][key]
            == rgb["counts"][key] + ir["counts"][key]
            for key in count_keys
        ) and all(
            abs(
                overall[key]
                - (rgb[key] + ir[key])
            )
            <= 1e-6
            for key in ("negative_duration_s", "total_duration_s")
        )
        _check(
            checks,
            category,
            "分域与总体聚合一致性",
            {
                "overall_counts": overall["counts"],
                "rgb_counts": rgb["counts"],
                "ir_counts": ir["counts"],
            },
            available=True,
            passed=aggregate_consistent,
            detail="RGB+IR 的计数、总时长和负样本时长必须等于 overall",
        )

    ir_is_real = ir_meta.get("capture_type") == "real" and ir_source_valid
    domain_scale_ready = (
        rgb is not None
        and ir is not None
        and rgb["counts"]["ground_truth_events"] >= 20
        and ir["counts"]["ground_truth_events"] >= 20
    )
    formal_ready = (
        prediction_traceable
        and source_recomputed_consistent
        and manifest_content_consistent
        and config_frozen
        and overall is not None
        and overall["metrics_consistent"]
        and overall["scale_ready"]
        and delay_structure_valid
        and delay_metrics_consistent
        and domain_scale_ready
        and aggregate_consistent
        and ir_is_real
    )
    if formal_ready:
        thresholds = {
            "precision": (0.80, "Event Precision"),
            "recall": (0.85, "Event Recall"),
            "f1": (0.82, "Event F1"),
        }
        for key, (limit, label) in thresholds.items():
            _check(checks, category, label, overall[key], available=True, passed=overall[key] >= limit, detail=f"内部最低线 {limit}")
        _check(checks, category, "事件 FA/h", overall["false_alarms_per_hour"], available=True, passed=overall["false_alarms_per_hour"] <= 0.20, detail="内部上限 0.20")
        _check(checks, category, "TTD p50", median, available=True, passed=median <= 1.0, detail="内部最低线 1.0s")
        _check(checks, category, "TTD p95", p95, available=True, passed=p95 <= 2.0, detail="内部最低线 2.0s")
        _check(checks, category, "RGB Event Recall", rgb["recall"], available=True, passed=rgb["recall"] >= 0.75, detail="主要场景最低线 0.75")
        _check(checks, category, "IR Event Recall", ir["recall"], available=True, passed=ir["recall"] >= 0.80, detail="真实 IR 最低线 0.80")
        _check(checks, category, "IR Event F1", ir["f1"], available=True, passed=ir["f1"] >= 0.75, detail="真实 IR 最低线 0.75")
        _check(checks, category, "IR 相对 RGB F1 降幅", rgb["f1"] - ir["f1"], available=True, passed=rgb["f1"] - ir["f1"] <= 0.10, detail="IR F1 相对 RGB 下降不超过 0.10")
    return {
        "f1": overall["f1"] if overall else None,
        "model_sha256": prediction_model_hash,
        "manifest_sha256": prediction_manifest_hash,
        "formal_ready": formal_ready,
    }


def _validate_quantization(
    checks: list[dict[str, Any]],
    evidence: dict[str, Any],
    base_dir: Path,
    classifier_result: dict[str, Any] | None,
    event_result: dict[str, Any] | None,
    source_model_sha256: Any,
    domain_evidence: Any,
) -> None:
    category = "QUANTIZATION"
    quantization = evidence.get("quantization")
    if not isinstance(quantization, dict):
        _check(checks, category, "量化状态", quantization, available=False, detail="必须明确是否量化")
        return
    applied = quantization.get("applied")
    _check(
        checks,
        category,
        "量化状态",
        applied,
        available=isinstance(applied, bool),
        passed=isinstance(applied, bool),
        detail="applied 必须为布尔值",
    )
    if applied is not True:
        return

    model = evidence.get("model") if isinstance(evidence.get("model"), dict) else {}
    deployed_model_sha256 = model.get("deployed_artifact_sha256")
    quantized_artifact_valid = (
        _is_sha256(source_model_sha256)
        and _is_sha256(deployed_model_sha256)
        and str(source_model_sha256).lower()
        != str(deployed_model_sha256).lower()
    )
    _check(
        checks,
        category,
        "量化产物身份",
        {
            "source_model_sha256": source_model_sha256,
            "deployed_artifact_sha256": deployed_model_sha256,
        },
        available=_is_sha256(source_model_sha256)
        and _is_sha256(deployed_model_sha256),
        passed=quantized_artifact_valid,
        detail="声明 applied=true 时，部署产物必须有合法哈希且与 FP32 源模型不同",
    )

    baseline_classifier = _load_json_report(
        checks,
        category,
        "FP32 分类基线报告",
        quantization.get("baseline_classifier_report"),
        quantization.get("baseline_classifier_report_sha256"),
        base_dir,
    )
    baseline_event = _load_json_report(
        checks,
        category,
        "FP32 事件基线报告",
        quantization.get("baseline_event_report"),
        quantization.get("baseline_event_report_sha256"),
        base_dir,
    )
    if (
        classifier_result is None
        or event_result is None
        or not classifier_result.get("formal_ready")
        or not event_result.get("formal_ready")
    ):
        return
    baseline_classifier_result = _validate_classifier_report(
        checks,
        baseline_classifier,
        source_model_sha256,
        base_dir=base_dir,
        report_dir=(
            _path(quantization.get("baseline_classifier_report"), base_dir).parent
            if _path(quantization.get("baseline_classifier_report"), base_dir)
            is not None
            else base_dir
        ),
        category=category,
    )
    baseline_event_path = _path(
        quantization.get("baseline_event_report"), base_dir
    )
    baseline_event_result = _validate_event_report(
        checks,
        baseline_event,
        source_model_sha256,
        domain_evidence,
        base_dir=base_dir,
        report_dir=(
            baseline_event_path.parent
            if baseline_event_path is not None
            else base_dir
        ),
        category=category,
    )
    if (
        baseline_classifier_result is None
        or baseline_event_result is None
        or not baseline_classifier_result.get("formal_ready")
        or not baseline_event_result.get("formal_ready")
    ):
        return
    baseline_values = {
        "Accuracy": baseline_classifier_result["accuracy"],
        "Macro-F1": baseline_classifier_result["macro_f1"],
        "falling Recall": baseline_classifier_result["falling_recall"],
        "Event F1": baseline_event_result["f1"],
    }
    current_values = {
        "Accuracy": classifier_result["accuracy"],
        "Macro-F1": classifier_result["macro_f1"],
        "falling Recall": classifier_result["falling_recall"],
        "Event F1": event_result["f1"],
    }
    limits = {"Accuracy": 0.03, "Macro-F1": 0.03, "falling Recall": 0.03, "Event F1": 0.02}
    same_manifest = (
        baseline_classifier_result["manifest_sha256"]
        == classifier_result["manifest_sha256"]
        and baseline_event_result["manifest_sha256"]
        == event_result["manifest_sha256"]
    )
    _check(checks, category, "量化前后测试清单一致", same_manifest, available=True, passed=same_manifest, detail="FP32 与部署模型必须使用同一 manifest")
    for label, baseline_value in baseline_values.items():
        current = current_values[label]
        available = _is_number(baseline_value) and _is_number(current)
        loss = float(baseline_value) - float(current) if available else None
        _check(
            checks,
            category,
            f"量化 {label} 损失",
            loss,
            available=available,
            passed=available and loss <= limits[label] + 1e-12,
            detail=f"最大允许下降 {limits[label]:.2f}",
        )


def _validate_engineering(
    checks: list[dict[str, Any]],
    evidence: dict[str, Any],
    base_dir: Path,
) -> None:
    engineering = (
        evidence.get("engineering")
        if isinstance(evidence.get("engineering"), dict)
        else {}
    )
    report = _load_json_report(
        checks,
        "ENGINEERING",
        "工程验收报告",
        engineering.get("report"),
        engineering.get("report_sha256"),
        base_dir,
    )
    if report is None:
        return
    schema = report.get("schema_version")
    _check(
        checks,
        "ENGINEERING",
        "工程验收报告 schema",
        schema,
        available=_is_present(schema),
        passed=schema == "fallguard-engineering-evidence-v1",
        detail="只接受 fallguard-engineering-evidence-v1",
    )
    tests = report.get("tests") if isinstance(report.get("tests"), dict) else {}
    tests_valid = (
        _is_int(tests.get("total"), minimum=1)
        and _is_int(tests.get("failed"))
        and _is_int(tests.get("errors"))
        and tests["failed"] == 0
        and tests["errors"] == 0
    )
    _check(
        checks,
        "ENGINEERING",
        "全量自动测试",
        tests,
        available=bool(tests),
        passed=tests_valid,
        detail="total>0 且 failed=errors=0",
    )
    required_checks = (
        "self_test",
        "smoke_test",
        "onnx_integration",
        "submission_manifest",
        "consistency_audit",
    )
    results = report.get("checks") if isinstance(report.get("checks"), dict) else {}
    _check(
        checks,
        "ENGINEERING",
        "工程集成检查",
        results,
        available=bool(results),
        passed=all(results.get(key) is True for key in required_checks),
        detail=f"必须全部为 true：{list(required_checks)}",
    )
    commit_sha = report.get("commit_sha")
    _check(
        checks,
        "ENGINEERING",
        "代码提交 SHA",
        commit_sha,
        available=_is_present(commit_sha),
        passed=isinstance(commit_sha, str)
        and COMMIT_PATTERN.fullmatch(commit_sha) is not None,
        detail="必须绑定 40 位 Git commit SHA",
    )


def audit_evidence(
    evidence: dict[str, Any],
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """审计统一发布证据；缺证据为 BLOCKED，已提供但不合规为 FAIL。"""

    checks: list[dict[str, Any]] = []
    base_dir = (base_dir or Path.cwd()).resolve()
    if not isinstance(evidence, dict):
        _check(
            checks,
            "ENGINEERING",
            "统一证据根节点",
            evidence,
            available=True,
            passed=False,
            detail="证据根节点必须是 JSON object",
        )
        evidence = {}
    target = evidence.get("target") if isinstance(evidence.get("target"), dict) else {}
    execution = evidence.get("execution") if isinstance(evidence.get("execution"), dict) else {}
    model = evidence.get("model") if isinstance(evidence.get("model"), dict) else {}
    performance = evidence.get("performance") if isinstance(evidence.get("performance"), dict) else {}
    accuracy = evidence.get("accuracy") if isinstance(evidence.get("accuracy"), dict) else {}
    applied = (
        evidence.get("quantization", {}).get("applied")
        if isinstance(evidence.get("quantization"), dict)
        else None
    )
    expected_execution_model_hash = (
        model.get("deployed_artifact_sha256")
        if applied is True
        else model.get("source_model_sha256")
    )

    for key, label in (("device_name", "目标设备名称"), ("chip", "目标 NPU 芯片"), ("sdk_version", "SDK 版本")):
        value = target.get(key)
        _check(checks, "NPU", label, value, available=_is_present(value), passed=isinstance(value, str) and bool(value.strip()), detail="必须由实际板卡环境记录")

    runtime_kind = execution.get("runtime_kind")
    _check(checks, "NPU", "执行 Runtime 类型", runtime_kind, available=_is_present(runtime_kind), passed=isinstance(runtime_kind, str) and runtime_kind in {"onnxruntime", "native"}, detail="支持 onnxruntime 或厂商 native")
    fallback = execution.get("cpu_fallback_allowed")
    _check(checks, "NPU", "禁止 CPU 回退", fallback, available=isinstance(fallback, bool), passed=fallback is False, detail="正式验收必须为 false")
    if runtime_kind == "onnxruntime":
        provider = execution.get("selected_provider")
        _check(checks, "NPU", "NPU Provider", provider, available=_is_present(provider), passed=isinstance(provider, str) and provider in NPU_PROVIDERS, detail="必须是受支持的 NPU Execution Provider")
        providers = execution.get("session_providers")
        _check(
            checks,
            "NPU",
            "实际会话 Provider",
            providers,
            available=isinstance(providers, list) and bool(providers),
            passed=isinstance(providers, list) and bool(providers) and providers[0] == provider and "CPUExecutionProvider" not in providers,
            detail="首个 Provider 必须为目标 NPU，且任意位置不得包含 CPU",
        )
    elif runtime_kind == "native":
        native = execution.get("native_runtime") if isinstance(execution.get("native_runtime"), dict) else {}
        native_fields_ok = all(isinstance(native.get(key), str) and native[key].strip() for key in ("name", "version", "device"))
        _check(checks, "NPU", "厂商原生 Runtime", native, available=bool(native), passed=native_fields_ok, detail="必须记录 Runtime 名称、版本和设备")
        _check_file(checks, "NPU", "原生 Runtime 执行 trace", native.get("execution_trace"), native.get("execution_trace_sha256"), base_dir)

    _validate_operator_report(
        checks,
        execution,
        target,
        expected_execution_model_hash,
        base_dir,
    )

    for key, limit, label in (
        ("parameters", 20_000_000, "总模型参数"),
        ("fp32_size_bytes", 80_000_000, "FP32 总参数体积"),
    ):
        value = model.get(key)
        _check(checks, "NPU", label, value, available=value is not None, passed=_is_int(value) and value <= limit, detail=f"必须为整数；官方十进制上限 {limit:,}")
    source_path = _check_file(checks, "NPU", "源模型", model.get("source_model_path"), model.get("source_model_sha256"), base_dir)
    if source_path is not None:
        actual_parameters, parameter_error = _onnx_parameter_count(source_path)
        _check(
            checks,
            "NPU",
            "总模型参数交叉核对",
            {
                "reported": model.get("parameters"),
                "onnx_initializers": actual_parameters,
                "error": parameter_error,
            },
            available=actual_parameters is not None,
            passed=actual_parameters is not None
            and _is_int(model.get("parameters"))
            and model["parameters"] == actual_parameters,
            detail="按源 ONNX graph.initializer 的维度乘积独立复算",
        )
    try:
        source_actual_size = (
            source_path.stat().st_size if source_path is not None else None
        )
    except OSError:
        source_actual_size = None
    fp32_size = model.get("fp32_size_bytes")
    _check(
        checks,
        "NPU",
        "FP32 文件大小一致性",
        fp32_size,
        available=source_path is not None and fp32_size is not None,
        passed=source_actual_size is not None
        and _is_int(fp32_size)
        and fp32_size == source_actual_size,
        detail=(
            f"源模型实际大小：{source_actual_size} bytes"
            if source_actual_size is not None
            else "必须先提供可读取的源模型"
        ),
    )
    _check_optional_artifact(checks, model, base_dir)
    resolution = performance.get("input_resolution")
    width = height = None
    if isinstance(resolution, str):
        match = re.fullmatch(r"\s*(\d+)\s*[xX×]\s*(\d+)\s*", resolution)
        if match and all(len(group) <= 6 for group in match.groups()):
            try:
                width, height = int(match.group(1)), int(match.group(2))
            except ValueError:
                width = height = None
    elif isinstance(resolution, dict):
        width, height = resolution.get("width"), resolution.get("height")
    resolution_valid = (
        isinstance(width, int) and not isinstance(width, bool)
        and isinstance(height, int) and not isinstance(height, bool)
        and 1920 <= width <= 100_000
        and 1080 <= height <= 100_000
    )
    _check(checks, "NPU", "1080P 输入分辨率", resolution, available=resolution is not None, passed=resolution_valid, detail="宽≥1920 且高≥1080")

    for key, limit, label, comparison, integer_only in (
        ("end_to_end_p95_ms", 100.0, "1080P 端到端 p95", "max", False),
        ("warmup_runs", 20, "性能预热次数", "min", True),
        ("measured_runs", 200, "性能正式采样次数", "min", True),
        ("npu_peak_storage_bytes", 20_000_000, "NPU profiler 峰值存储", "max", True),
    ):
        value = performance.get(key)
        valid_type = _is_int(value) if integer_only else _is_number(value)
        passed = valid_type and (
            value <= limit if comparison == "max" else value >= limit
        )
        _check(checks, "NPU", label, value, available=value is not None, passed=passed, detail=f"{'上限' if comparison == 'max' else '下限'} {limit:,}")
    _validate_profiler_report(
        checks,
        performance,
        target,
        execution,
        expected_execution_model_hash,
        base_dir,
    )

    expected_accuracy_model_hash = expected_execution_model_hash
    classifier_report = _load_json_report(
        checks,
        "MODEL",
        "分类准确率报告",
        accuracy.get("classifier_report"),
        accuracy.get("classifier_report_sha256"),
        base_dir,
    )
    classifier_result = _validate_classifier_report(
        checks,
        classifier_report,
        expected_accuracy_model_hash,
        base_dir=base_dir,
        report_dir=(
            _path(accuracy.get("classifier_report"), base_dir).parent
            if _path(accuracy.get("classifier_report"), base_dir) is not None
            else base_dir
        ),
    )
    event_report = _load_json_report(
        checks,
        "MODEL",
        "视频事件级报告",
        accuracy.get("event_report"),
        accuracy.get("event_report_sha256"),
        base_dir,
    )
    event_result = _validate_event_report(
        checks,
        event_report,
        expected_accuracy_model_hash,
        accuracy.get("domain_evidence"),
        base_dir=base_dir,
        report_dir=(
            _path(accuracy.get("event_report"), base_dir).parent
            if _path(accuracy.get("event_report"), base_dir) is not None
            else base_dir
        ),
    )
    _validate_quantization(
        checks,
        evidence,
        base_dir,
        classifier_result,
        event_result,
        model.get("source_model_sha256"),
        accuracy.get("domain_evidence"),
    )
    _validate_engineering(checks, evidence, base_dir)

    gates: dict[str, dict[str, Any]] = {}
    for category in ("ENGINEERING", "MODEL", "NPU", "QUANTIZATION"):
        category_checks = [item for item in checks if item["category"] == category]
        statuses = [item["status"] for item in category_checks]
        gates[category] = {
            "status": _status(category_checks),
            "pass": statuses.count("PASS"),
            "fail": statuses.count("FAIL"),
            "blocked": statuses.count("BLOCKED"),
        }
    statuses = [item["status"] for item in checks]
    return _json_safe({
        "schema_version": "fallguard-release-acceptance-v2",
        "status": _status(checks),
        "summary": {
            "pass": statuses.count("PASS"),
            "fail": statuses.count("FAIL"),
            "blocked": statuses.count("BLOCKED"),
        },
        "gates": gates,
        "checks": checks,
    })


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="审计跌倒检测模型、事件指标与目标 NPU 的统一发布证据"
    )
    parser.add_argument("--evidence", type=Path, required=True, help="统一验收证据 JSON")
    parser.add_argument("--output", type=Path, required=True, help="审计结果 JSON")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    evidence_path = args.evidence.resolve()
    try:
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise SystemExit(f"无法读取统一验收证据 JSON：{exc}") from exc
    report = audit_evidence(evidence, base_dir=evidence_path.parent)
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["summary"], ensure_ascii=False, allow_nan=False))
    if report["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
