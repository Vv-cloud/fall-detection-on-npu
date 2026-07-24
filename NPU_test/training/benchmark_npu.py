from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fall_detection_mvp import npu_provider_options, select_npu_provider


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark FallGuard on an ONNX Runtime NPU provider")
    parser.add_argument(
        "--model", type=Path, default=Path("models/fall_mobilenetv3_small_v1/fall_classifier_fp32.onnx")
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("models/npu_cache"))
    parser.add_argument(
        "--provider",
        default=os.getenv("FALL_NPU_PROVIDER", "auto"),
        help="auto, amd, intel, ascend, qualcomm, or an exact ORT provider name",
    )
    parser.add_argument(
        "--provider-options",
        default=os.getenv("FALL_NPU_PROVIDER_OPTIONS", ""),
        help="JSON object merged into the selected provider options",
    )
    parser.add_argument("--allow-cpu-fallback", action="store_true")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--output", type=Path, default=Path("models/npu_benchmark.json"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    providers = ort.get_available_providers()
    selected_provider = select_npu_provider(providers, args.provider)
    model_path = args.model.resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")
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
            raise ValueError("--provider-options must be a JSON object")
        options.update({str(key): str(value) for key, value in overrides.items()})
    session_options = ort.SessionOptions()
    session_options.log_severity_level = 1
    selected_providers = [selected_provider]
    selected_options = [options]
    if args.allow_cpu_fallback:
        selected_providers.append("CPUExecutionProvider")
        selected_options.append({})
    else:
        session_options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    compile_started = time.perf_counter()
    session = ort.InferenceSession(
        str(model_path),
        sess_options=session_options,
        providers=selected_providers,
        provider_options=selected_options,
    )
    compile_seconds = time.perf_counter() - compile_started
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
    report = {
        "model": str(model_path),
        "selected_provider": selected_provider,
        "precision": "int8" if is_int8 else "provider-managed-from-fp32",
        "cpu_fallback_allowed": args.allow_cpu_fallback,
        "available_providers": providers,
        "providers": session.get_providers(),
        "provider_options": session.get_provider_options(),
        "input_shape": shape,
        "compile_seconds": round(compile_seconds, 3),
        "runs": args.runs,
        "latency_ms": {
            "mean": round(float(np.mean(latencies)), 3),
            "p50": round(float(np.percentile(latencies, 50)), 3),
            "p95": round(float(np.percentile(latencies, 95)), 3),
            "p99": round(float(np.percentile(latencies, 99)), 3),
        },
    }
    args.output.resolve().write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
