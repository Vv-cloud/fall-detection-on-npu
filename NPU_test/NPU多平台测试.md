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

## 严格基准

```powershell
cd D:\learning\NPU_test
python training\benchmark_npu.py --provider intel
```

将 `intel` 换为目标平台。脚本默认关闭 CPU fallback，并输出：编译时间、Provider、输入形状、平均延迟和 P50/P95/P99 延迟。

开发阶段需要定位不支持算子时，可以临时执行：

```powershell
python training\benchmark_npu.py --provider intel --allow-cpu-fallback
```

允许回退的结果不能作为 NPU 性能验收结果。

## Web 应用

```powershell
$env:FALL_ONNX_MODEL="D:\learning\NPU_test\models\fall_mobilenetv3_small_v1\fall_classifier_fp32.onnx"
$env:FALL_REVIEW_DEVICE="npu"
$env:FALL_NPU_PROVIDER="intel"
$env:FALL_NPU_STRICT="1"
python app.py
```

`FALL_NPU_PROVIDER` 可使用别名，也可填写完整 Provider 名称。厂商参数通过 JSON 覆盖：

```powershell
$env:FALL_NPU_PROVIDER_OPTIONS='{"device_type":"NPU"}'
```

## 验收条件

1. `get_available_providers()` 包含目标 Provider。
2. 严格基准在未开启 `--allow-cpu-fallback` 时成功。
3. 目标机的 NPU 监控显示利用率和功耗变化。
4. 使用相同测试视频比较 CPU 与 NPU 输出，类别概率和事件结论没有不可接受偏差。
5. 记录驱动、SDK、Provider、模型产物、编译时间和 P95 延迟。
6. 如果厂商能生成算子分配报告，报告中必须确认主干网络进入 NPU。

通用 ONNX Runtime INT8 实验已经因准确率下降 37.75 个百分点被拒绝。若目标平台要求 INT8，必须使用目标厂商量化工具重新校准并复测准确率，不能直接使用 `fall_classifier_int8_rejected.onnx`。
