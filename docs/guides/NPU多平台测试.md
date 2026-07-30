# NPU 多平台测试与验收

本工程不绑定某一台电脑或某一家 NPU。统一交付物是：

`models/fall_mobilenetv3_small_v1/fall_classifier_fp32.onnx`

模型契约固定为：

- 输入：`float32`，形状 `1x3x224x224`
- 色彩：RGB
- 归一化：ImageNet mean/std
- 输出顺序：`standing, bending, sitting, lying, falling`

目标平台可以把源 ONNX 编译为 BF16、FP16、INT8、OM 或厂商缓存，但不得改变上述输入输出契约。

## Provider 映射

| 参数 | ONNX Runtime Provider | 典型硬件 |
| --- | --- | --- |
| `amd` | `VitisAIExecutionProvider` | AMD Ryzen AI/XDNA |
| `intel` | `OpenVINOExecutionProvider` | Intel Core Ultra NPU |
| `ascend` | `CANNExecutionProvider` | 华为昇腾 |
| `qualcomm` | `QNNExecutionProvider` | Qualcomm HTP/NPU |

厂商驱动、SDK 和对应 Provider 必须在目标机安装。可用 Provider 检查命令：

```powershell
python -c "import onnxruntime as ort; print(ort.get_available_providers())"
```

注意：外部插件 EP 可能不会出现在 `get_available_providers()` 中。ORT 1.27
插件式接入还应使用 `ort.get_ep_devices()` 核对设备类型和厂商；只有枚举到
NPU 并成功创建会话、完成推理，才算可用。

## 严格基准

```powershell
cd D:\path\to\fall-detection-on-npu
python training\benchmark_npu.py --provider intel
```

将 `intel` 换为目标平台。脚本默认关闭 CPU fallback，并输出：编译时间、Provider、输入形状、平均延迟和 P50/P95/P99 延迟。

开发阶段需要定位不支持算子时，可以临时执行：

```powershell
python training\benchmark_npu.py --provider intel --allow-cpu-fallback
```

允许回退的结果不能作为 NPU 性能验收结果。

## 本机 AMD Ryzen AI 诊断

2026-07-30 的开发机环境：

| 项目 | 实测值 |
| --- | --- |
| CPU/NPU | AMD Ryzen AI 7 H 350 / NPU Compute Accelerator Device |
| NPU 驱动 | `32.0.203.314`（2025-10-10） |
| 系统 EP | Windows Workload AMD VitisAI EP `1.8.53.0` |
| EP DLL SHA-256 | `3699b22d64e08be7fe7309f04ba9b8b895c9a0245b63ec96026b6876303a2529` |
| 候选 ONNX SHA-256 | `c184d99d2f453b053eec3e6f31bcb6de9ffb0a851d85f63f5504f3770b78a250` |
| 设备枚举 | `VitisAIExecutionProvider`，`type=NPU`，`vendor=AMD` |
| 混合会话 | 可编译并运行，但包含 CPU fallback |
| 节点级 profiling | CPU 10,505 事件 / 191 唯一节点；NPU 0 事件 |
| 严格结果 | Small 基线和候选均不能禁用 CPU fallback，`BLOCKED` |

系统 Workload 中的外部 EP 不应直接等同于 PyPI ORT 自带 Provider。需要诊断
外部 EP 时可执行：

```powershell
python training/benchmark_npu.py `
  --provider amd `
  --device-name "AMD Ryzen AI 7 H 350 NPU" `
  --sdk-version "Windows ML AMD VitisAI EP 1.8.53.0" `
  --provider-library "<Windows Workload目录>\ExecutionProvider\onnxruntime_vitisai_ep.dll" `
  --provider-library-name VitisAIExecutionProvider `
  --profile
```

适配中修复了外部插件模式未把 `cache_dir/cache_key` 传给
`add_provider_for_devices` 的问题。修复后 Small 基线首次混合会话编译
108.735s，候选首次编译 230.159s，候选可执行 20 次诊断推理；但这些会话
都包含 CPU。严格禁回退时，连不含边缘支路的 Small 基线也因存在 CPU 分配
而拒绝。候选 50 次节点级 profiling 进一步确认 191 个唯一执行节点全部在
CPU，VitisAI 为 0。因此混合会话的任何延迟都不是 NPU 延迟。

这说明边缘支路不是严格模式失败的唯一根因，当前 Windows Workload/PyPI ORT
组合也没有把基线主干实际下沉到 NPU。下一步必须使用 Workload 配套的 Windows
ML Runtime API 或 AMD Ryzen AI SDK，并重新取得无 CPU 回退的算子分配和内存
证据。结构化诊断见 `../../evidence/npu/` 下三个 AMD 报告。

## Web 应用

```powershell
$env:FALL_ONNX_MODEL="path\to\candidate\fall_classifier_fp32.onnx"
$env:FALL_REVIEW_INFERENCE_PROFILE="edge-dual-view"
$env:FALL_REVIEW_POLICY="$PWD\evidence\accuracy\nonfall_rejection_policy_20260730.json"
$env:FALL_REVIEW_DEVICE="npu"
$env:FALL_NPU_PROVIDER="intel"
$env:FALL_NPU_STRICT="1"
python app.py
```

模型、profile 和策略必须先通过匹配校验；这不会放宽 NPU 的无 CPU fallback
门禁。`FALL_NPU_PROVIDER` 可使用别名，也可填写完整 Provider 名称。厂商参数
通过 JSON 覆盖：

```powershell
$env:FALL_NPU_PROVIDER_OPTIONS='{"device_type":"NPU"}'
```

## 验收条件

1. `get_available_providers()` 包含目标 Provider。
2. 严格基准在未开启 `--allow-cpu-fallback` 时成功。
3. 目标机的 NPU 监控显示利用率和功耗变化。
4. 使用相同测试视频比较 CPU 与 NPU 输出，类别概率和事件结论没有不可接受偏差。
5. 记录驱动、SDK、Provider、模型产物、编译时间和 P95 延迟。
6. 保存 `--profile` 生成的节点级报告，必须满足 NPU 节点数大于 0、CPU 节点数为 0。

通用 ONNX Runtime INT8 实验已经因准确率下降 37.75 个百分点被拒绝。若目标平台要求 INT8，必须使用目标厂商量化工具重新校准并复测准确率，不能直接使用 `fall_classifier_int8_rejected.onnx`。
