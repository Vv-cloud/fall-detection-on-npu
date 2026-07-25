# NPU 严格验收规范

## 两类报告不能混用

`training/benchmark_npu.py` 测量单张随机张量的模型推理时延，用于确认 Provider 和排查模型编译问题。它不包含视频解码、人体前端、ROI、状态机和结果输出，因此不能替代赛题要求的端到端时延。

`evaluation/npu_acceptance.py` 审计最终证据包，只有所有项目都具备真实证据且满足硬指标时才返回 `PASS`。

## Provider 基准

目标板卡执行：

```powershell
python training/benchmark_npu.py `
  --provider ascend `
  --device-name "<板卡型号>" `
  --sdk-version "<SDK 版本>" `
  --output runs/npu/benchmark.json
```

默认严格禁止 CPU 回退。若 Provider 不存在或会话不符合严格要求，命令返回非零状态，但仍会写出 `status=blocked` 报告，作为“当前环境不能验收”的证据。

## 最终证据审计

复制 `evaluation/npu_evidence_template.json`，只填写厂商工具和真实复测得到的数据：

```powershell
python -m evaluation.npu_acceptance `
  --evidence runs/npu/evidence.json `
  --output runs/npu/acceptance.json
```

审计项包括：

- 目标设备、NPU 芯片和 SDK 版本；
- 实际 ONNX Runtime Provider，且会话不含 CPU；
- 参数量不超过 20M、FP32 模型不超过 80 MiB；
- NPU 部署产物不超过 20 MiB；
- 1080P 视频端到端 p95 不超过 100 ms；
- 厂商 profiler 记录的 NPU 峰值内存不超过 20 MB；
- 可读取的分类准确率报告和视频事件级报告。

缺少数据记为 `BLOCKED`，有真实数值但超限或 CPU 回退记为 `FAIL`。不得把 `BLOCKED` 改写为“预计通过”。
