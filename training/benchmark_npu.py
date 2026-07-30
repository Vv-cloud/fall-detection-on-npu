from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fall_detection_mvp import (
    NPU_PROVIDER_ALIASES,
    npu_provider_options,
    select_npu_provider,
)


_DLL_DIRECTORY_HANDLES: list[Any] = []


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_report(path: Path, report: dict[str, Any]) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def summarize_profile_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    provider_counts: dict[str, int] = {}
    node_names: dict[str, set[str]] = {}
    for event in events:
        if event.get("cat") != "Node":
            continue
        args = event.get("args")
        if not isinstance(args, dict):
            continue
        provider = args.get("provider")
        if not isinstance(provider, str) or not provider:
            continue
        provider_counts[provider] = provider_counts.get(provider, 0) + 1
        node_names.setdefault(provider, set()).add(str(event.get("name", "")))
    return {
        "event_counts_by_provider": provider_counts,
        "unique_node_counts_by_provider": {
            provider: len(names) for provider, names in node_names.items()
        },
        "cpu_node_events": provider_counts.get("CPUExecutionProvider", 0),
        "npu_node_events": sum(
            count
            for provider, count in provider_counts.items()
            if provider != "CPUExecutionProvider"
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="在 ONNX Runtime NPU Provider 上执行严格基准")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/fall_mobilenetv3_small_v1/fall_classifier_fp32.onnx"),
        help="待测 ONNX 模型",
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("models/npu_cache"))
    parser.add_argument(
        "--provider",
        default=os.getenv("FALL_NPU_PROVIDER", "auto"),
        help="auto、amd、intel、ascend、qualcomm 或完整 Provider 名称",
    )
    parser.add_argument(
        "--provider-options",
        default=os.getenv("FALL_NPU_PROVIDER_OPTIONS", ""),
        help="合并到 Provider 参数的 JSON 对象",
    )
    parser.add_argument(
        "--provider-library",
        type=Path,
        default=(
            Path(os.environ["FALL_NPU_PROVIDER_LIBRARY"])
            if os.getenv("FALL_NPU_PROVIDER_LIBRARY")
            else None
        ),
        help="可选：通过 ORT 插件 API 注册的外部 Execution Provider DLL",
    )
    parser.add_argument(
        "--provider-library-name",
        default=os.getenv("FALL_NPU_PROVIDER_LIBRARY_NAME", ""),
        help="外部 EP 名称；默认由 --provider 推导",
    )
    parser.add_argument(
        "--allow-cpu-fallback",
        action="store_true",
        help="仅用于诊断；使用后报告不能通过竞赛 NPU 验收",
    )
    parser.add_argument("--device-name", default=os.getenv("FALL_NPU_DEVICE_NAME", ""))
    parser.add_argument("--sdk-version", default=os.getenv("FALL_NPU_SDK_VERSION", ""))
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("models/npu_benchmark.json"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    model_path = args.model.resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"找不到模型：{model_path}")
    if args.warmup < 0 or args.runs <= 0:
        raise ValueError("warmup 不能小于 0，runs 必须大于 0")

    provider_library: dict[str, Any] | None = None
    registered_ep_devices: list[Any] = []
    if args.provider_library is not None:
        library_path = args.provider_library.resolve()
        if not library_path.is_file():
            raise FileNotFoundError(f"找不到 Provider DLL：{library_path}")
        provider_name = args.provider_library_name.strip() or NPU_PROVIDER_ALIASES.get(
            args.provider.strip().lower(),
            args.provider.strip(),
        )
        if not provider_name or provider_name.lower() == "auto":
            raise ValueError("使用 --provider-library 时必须指定可推导的 Provider 名称")
        if os.name == "nt":
            _DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(str(library_path.parent)))
        ort.register_execution_provider_library(provider_name, str(library_path))
        registered_ep_devices = [
            device
            for device in ort.get_ep_devices()
            if device.ep_name == provider_name
        ]
        if not registered_ep_devices:
            raise RuntimeError(f"外部 Provider {provider_name!r} 没有枚举到硬件设备")
        provider_library = {
            "provider_name": provider_name,
            "path": str(library_path),
            "size_bytes": library_path.stat().st_size,
            "sha256": sha256_file(library_path),
            "devices": [
                {
                    "ep_name": device.ep_name,
                    "type": str(device.device.type).rsplit(".", 1)[-1],
                    "vendor": device.device.vendor,
                    "vendor_id": device.device.vendor_id,
                }
                for device in registered_ep_devices
            ],
        }

    providers = ort.get_available_providers()
    selectable_providers = list(providers)
    for device in registered_ep_devices:
        if device.ep_name not in selectable_providers:
            selectable_providers.append(device.ep_name)
    base_report: dict[str, Any] = {
        "schema_version": "fallguard-npu-benchmark-v1",
        "status": "initializing",
        "device_name": args.device_name or None,
        "sdk_version": args.sdk_version or None,
        "requested_provider": args.provider,
        "cpu_fallback_allowed": args.allow_cpu_fallback,
        "available_providers": providers,
        "selectable_providers": selectable_providers,
        "provider_library": provider_library,
        "model": {
            "path": str(model_path),
            "size_bytes": model_path.stat().st_size,
            "sha256": sha256_file(model_path),
        },
    }

    try:
        selected_provider = select_npu_provider(selectable_providers, args.provider)
        cache_dir = args.cache_dir.resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        is_int8 = "int8" in model_path.stem.lower()
        options = npu_provider_options(selected_provider, model_path)
        if selected_provider == "VitisAIExecutionProvider":
            options["cache_dir"] = str(cache_dir)
            os.environ.setdefault("XLNX_ONNX_EP_REPORT_FILE", "vitisai_ep_report.json")
        if args.provider_options:
            overrides = json.loads(args.provider_options)
            if not isinstance(overrides, dict):
                raise ValueError("--provider-options 必须是 JSON 对象")
            options.update({str(key): str(value) for key, value in overrides.items()})

        session_options = ort.SessionOptions()
        session_options.log_severity_level = 1
        if args.profile:
            profile_prefix = args.output.resolve().with_suffix("")
            profile_prefix.parent.mkdir(parents=True, exist_ok=True)
            session_options.enable_profiling = True
            session_options.profile_file_prefix = str(profile_prefix)
        if not args.allow_cpu_fallback:
            session_options.add_session_config_entry(
                "session.disable_cpu_ep_fallback",
                "1",
            )

        compile_started = time.perf_counter()
        if provider_library is not None:
            selected_devices = [
                device
                for device in registered_ep_devices
                if device.ep_name == selected_provider
            ]
            if not selected_devices:
                raise RuntimeError(f"没有找到 {selected_provider} 对应的外部 EP 设备")
            plugin_options = dict(options)
            if args.provider_options:
                plugin_options = {
                    str(key): str(value) for key, value in overrides.items()
                }
            session_options.add_provider_for_devices(selected_devices, plugin_options)
            session = ort.InferenceSession(
                str(model_path),
                sess_options=session_options,
            )
        else:
            selected_providers = [selected_provider]
            selected_options = [options]
            if args.allow_cpu_fallback:
                selected_providers.append("CPUExecutionProvider")
                selected_options.append({})
            session = ort.InferenceSession(
                str(model_path),
                sess_options=session_options,
                providers=selected_providers,
                provider_options=selected_options,
            )
        compile_seconds = time.perf_counter() - compile_started
        actual_providers = session.get_providers()
        if not args.allow_cpu_fallback and "CPUExecutionProvider" in actual_providers:
            raise RuntimeError("严格模式会话仍包含 CPUExecutionProvider")
        if not actual_providers or actual_providers[0] != selected_provider:
            raise RuntimeError(
                f"实际首选 Provider 为 {actual_providers}，并非 {selected_provider}"
            )

        input_meta = session.get_inputs()[0]
        shape = [1 if not isinstance(value, int) else value for value in input_meta.shape]
        tensor = np.random.default_rng(42).normal(0.0, 1.0, size=shape).astype(np.float32)
        for _ in range(args.warmup):
            session.run(None, {input_meta.name: tensor})
        latencies = []
        for _ in range(args.runs):
            started = time.perf_counter()
            session.run(None, {input_meta.name: tensor})
            latencies.append((time.perf_counter() - started) * 1000.0)

        profile_report = None
        if args.profile:
            profile_path = Path(session.end_profiling()).resolve()
            profile_events = json.loads(profile_path.read_text(encoding="utf-8"))
            if not isinstance(profile_events, list):
                raise RuntimeError("ONNX Runtime profile must contain a JSON event list")
            profile_report = {
                "path": str(profile_path),
                "sha256": sha256_file(profile_path),
                **summarize_profile_events(profile_events),
            }

        report = {
            **base_report,
            "status": "completed",
            "selected_provider": selected_provider,
            "precision": "int8" if is_int8 else "provider-managed-from-fp32",
            "session_providers": actual_providers,
            "provider_options": session.get_provider_options(),
            "input_shape": shape,
            "compile_seconds": round(compile_seconds, 3),
            "warmup": args.warmup,
            "runs": args.runs,
            "latency_ms": {
                "scope": "单张随机张量的模型推理，不是视频端到端时延",
                "mean": round(float(np.mean(latencies)), 3),
                "p50": round(float(np.percentile(latencies, 50)), 3),
                "p95": round(float(np.percentile(latencies, 95)), 3),
                "p99": round(float(np.percentile(latencies, 99)), 3),
            },
            "operator_assignment": profile_report,
        }
        write_report(args.output, report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    except Exception as exc:
        blocked_report = {
            **base_report,
            "status": "blocked",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        write_report(args.output, blocked_report)
        print(json.dumps(blocked_report, ensure_ascii=False, indent=2))
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
