# NPU 严格验收规范

## 1. 两类报告不能混用

`training/benchmark_npu.py` 用于确认 Provider、模型编译和单次推理是否可运行。
它不包含视频解码、人体前端、ROI、状态机与结果输出，不能替代赛题要求的
1080P 端到端时延。

`evaluation/npu_acceptance.py` 是统一发布门禁。它同时审计
`ENGINEERING`、`MODEL`、`NPU` 和 `QUANTIZATION` 四类证据；任何必需证据
缺失时为 `BLOCKED`，已提供但内容不合规时为 `FAIL`，全部通过才返回总
`PASS`。当前仓库没有目标板卡、完整 OF-Syn、真实 IR 与正式事件集证据，
因此不能把模板审计结果写成已取得 `NPU_PASS`。

`evaluation/evaluate_candidate.py` 是候选数据运行入口：它读取真实 RGB/IR
视频、生成事件预测，并采集 1080P 全链路 wall-clock 样本。该诊断只有与同一
模型哈希的严格算子报告和厂商 profiler 同时通过时，才能进入统一发布证据。

参数量会从源 ONNX 的 initializer 独立复算，运行门禁前需安装：

```powershell
pip install -r requirements-training.txt
```

## 2. Provider 基准

目标板卡执行：

```powershell
python training/benchmark_npu.py `
  --provider ascend `
  --device-name "<板卡型号>" `
  --sdk-version "<SDK 版本>" `
  --output runs/npu/benchmark.json
```

默认严格禁止 CPU 回退。ONNX Runtime 模式要求目标 NPU 是首个 Provider，
且实际会话列表中不得出现 `CPUExecutionProvider`；厂商原生 Runtime 则必须
提供设备、版本和执行 trace 及其 SHA-256。

## 3. 证据文件

先把以下模板复制到 `runs/npu/` 再填写真实测量值：

- `evaluation/npu_evidence_template.json`：统一入口；
- `evaluation/npu_operator_report_template.json`：算子分配；
- `evaluation/npu_profiler_report_template.json`：板端全链路测量；
- `evaluation/ir_source_report_template.json`：真实 IR 来源；
- `evaluation/engineering_evidence_template.json`：工程回归结果。

统一证据中的所有相对路径均相对于 `runs/npu/evidence.json` 解析。每个外部
文件都必须填写实算 SHA-256，不能只填写文件名或复制历史数字。

### 3.1 NPU 与资源证据

算子分配报告必须绑定本次模型 SHA-256、板卡、芯片、Runtime/Provider，并
记录 NPU 算子数和 CPU 回退算子数。profiler 报告必须绑定同一模型、设备、
1920×1080 或更高输入、至少 20 次预热、至少 200 次正式采样、端到端 p95
和 NPU 峰值存储。

自动门禁执行以下官方十进制硬限制：

| 指标 | 门槛 | 自动核验 |
|---|---:|---|
| 总参数量 | ≤20,000,000 | 从源 ONNX initializer 复算并与报告交叉核对 |
| FP32 总体积 | ≤80,000,000 bytes | 与源模型实际文件大小交叉核对 |
| 输入 | ≥1920×1080 | profiler 与统一证据必须一致 |
| 端到端 p95 | ≤100ms | profiler 与统一证据必须一致 |
| NPU 峰值存储 | ≤20,000,000 bytes | profiler 与统一证据必须一致 |

未量化时，部署产物大小不是“20MB NPU 存储”硬指标，可不填；若填写，
路径、哈希和实际字节数必须一致。声明 `quantization.applied=true` 时，
部署产物证据必须提供，且实算 SHA-256 必须与 FP32 源模型不同。

### 3.2 模型与事件证据

分类报告必须由 `evaluation.classifier_accuracy` 生成，并满足：

- 实际读取 test manifest、preparation report、官方归档、四个 metadata
  文件和全部测试图片，逐一实算哈希；
- `full-frame` 接受 `phasefall-omnifall-preparation-v1`；`roi` 接受
  `phasefall-omnifall-roi-preparation-v1`，并继续复核其全帧源报告、源
  manifest、源图片和 bbox manifest 派生链；
- manifest 行数、逐类数量、混淆矩阵和 support 一致；
- Accuracy、Macro-F1、逐类指标与混淆矩阵可复算；
- Accuracy 与逐类 Precision/Recall 的 95% Wilson 区间可复算；
- 普通类别 support ≥160；经准备工具核验的 `LOW_SUPPORT` 例外必须全量
  使用真实可用片段，不得重复采样伪造支持度。

事件报告必须由 `evaluation.event_metrics` 生成。门禁会重新读取
ground truth、predictions 和 input manifest，核对三者唯一 `video_id`
集合，并用相同的一对一匹配、5 秒冷却和 2 秒后容差重新计算 overall 与
RGB/IR 分域指标。正式结论至少需要 50 个跌倒事件、10 小时纯负视频和
每个 RGB/IR 域 20 个事件；规模不足时只返回 `BLOCKED`，不会把探索结果
误判为性能失败。

真实 IR 不能只写 `capture_type=real`。必须提供
`fallguard-ir-source-v1` 元数据，记录传感器型号、真实视频数，并绑定事件
ground truth 与 input manifest 哈希。

### 3.3 量化与工程证据

若 `quantization.applied=true`，门禁会分别读取 FP32 与部署模型的分类和
事件报告，重新执行完整校验，并要求同一 manifest。允许的最大下降为：
Accuracy、Macro-F1、`falling` Recall 各 3 个百分点，Event F1 2 个
百分点。

工程报告至少记录全量测试总数、失败数、错误数，以及 self-test、视频 smoke、
真实 ONNX 集成、提交清单和材料一致性审计结果，并绑定 40 位 Git commit
SHA。缺少工程证据时，即使模型和板端字段齐全也不能产生总 `PASS`。

## 4. 最终审计

```powershell
python -m evaluation.npu_acceptance `
  --evidence runs/npu/evidence.json `
  --output runs/npu/acceptance.json
```

输出采用 `fallguard-release-acceptance-v2`，每一检查项包含 category、
`PASS/FAIL/BLOCKED`、实际值和中文原因。命令只有总状态为 `PASS` 时返回
0；`BLOCKED` 或 `FAIL` 返回 2，便于 CI 和提交前脚本阻断错误结论。
