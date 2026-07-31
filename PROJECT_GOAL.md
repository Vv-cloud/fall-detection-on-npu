# PhaseFall 项目目标与当前边界

## 1. 最终目标

以组长的 `fall-detection-on-npu` 仓库为唯一工程底座，完成面向校企协同数字
技术大赛华为专项赛道的纯视觉跌倒检测方案，形成两类可交付成果：

1. 可复现代码：视频输入、人体检测、跌倒识别、事件状态机、结果与证据输出、
   数据准备、训练评测和 NPU 验收工具；
2. 中文材料：README、技术说明、初赛 DOCX、答辩 PPTX、原始赛题、实验报告
   和带 SHA-256 的提交清单。

所有“已实现”“已验证”结论必须能够追溯到代码、测试或结构化证据；未经实测
的精度、红外和 NPU 数据只能标记为目标或 `BLOCKED`。

## 2. 验收目标

| 类别 | 目标 |
|---|---|
| 五分类模型 | Accuracy ≥75%，Macro-F1 ≥70%，`falling` Recall ≥80%，`falling` F1 ≥75% |
| 视频事件 | Precision ≥80%，Recall ≥85%，F1 ≥82%，FA/h ≤0.20，TTD p95 ≤2.0s |
| 赛题硬指标 | 参数量 ≤20M，FP32 ≤80MB，输入 ≥1080P，端侧推理 ≤100ms，NPU 存储 ≤20MB |
| NPU 真实性 | 目标 Provider 无 CPU fallback，并保存厂商 profiler 与算子分配证据 |
| 工程质量 | 全量测试、self-test、smoke、真实 ONNX 集成、清单与一致性审计全部通过 |

## 3. 2026-07-30 已验证状态

- 工程基线、数据准备、训练/评测接口、事件链路和证据门禁已经建立。
- 固定 Sobel 边缘先验已接入训练、checkpoint、ONNX 导出和双参考后端测试；
  新 Large 多尺度候选只用 train/val 选择 checkpoint 与双视图，在正式固定
  test 达到 77.0615% Accuracy、68.6333% Macro-F1、81.8750%
  `falling` Recall 和 77.5148% `falling` F1。Macro-F1 与 bending 门槛
  未通过，INT8 也被拒绝，因此不替换正式模型。
- 项目已确定采用同一候选的非跌倒排除报警决策，validation 选定阈值为
  0.882014。该策略在固定 test 将 `falling` Recall 从 81.8750% 提高到
  91.8750%、漏检从 29 降到
  13，但 Accuracy/Macro-F1 降到 73.1634%/63.9589%。它只改变报警取舍，
  不覆盖原模型指标，也不改变 `MODEL_PASS=FAIL`。运行链必须成套加载候选模型、
  `edge-dual-view` 和策略 JSON；原始 argmax 仅用于模型能力审计。
- 官方 OF-Syn 固定 667 张 test 的 full-frame 复测结果为 Accuracy
  `0.662669`、Macro-F1 `0.590577`、`falling` Recall `0.493750`，
  因而 `MODEL_PASS=FAIL`，不得写成达到竞赛准确率目标。
- YOLOv8n Pose 人体检测已完成 4,772/4,772 张推理，其中 12 张零检出；
  同片段重采样诊断为 10/12 找到候选、2/12 仍未恢复。该诊断未修改正式
  数据，也不是准确率证据。
- 后续 YOLOv8s Pose 级联仅在 train/validation 的 4,105 张分析候选上运行，
  以 0.25 主阈值和零检出时 0.05 回退救回 2 张 falling，剩余 2 张为确认
  无人的 standing。ROI v2 双视图校准在 validation 达到 Macro-F1 70.069%、
  bending Recall/F1 61.538%/48.485%、falling Recall 75.625%，仍未同时通过
  门禁，故未读取固定 test、未覆盖正式模型。该链始终为 `analysis_only`。
- 240 张 bbox 盲标复核集已经预注册，但人工 GT 尚未填写，
  `metrics=null`，当前不能宣称人体框 Recall、Precision 或 IoU 达标。
- 真实 IR 的 8/16 位与伪彩预处理、来源哈希绑定、RGB/IR 分域事件评测和
  1080P 全链路采样候选已经接入；但真实红外事件集、目标华为 NPU Runtime、
  无 CPU fallback 的板端 profiler 仍缺少实机证据，因此 IR、`NPU_PASS` 和
  最终 `RELEASE_PASS` 均为 `BLOCKED`。
- 本机 AMD Ryzen AI 7 H 350 已能通过 Windows Workload VitisAI EP 枚举为
  `NPU`。修复外部 EP 参数传递后混合会话可运行，但节点级 profiling 显示
  191 个唯一节点全部在 CPU、NPU 节点为 0，严格模式仍失败；该开发机诊断
  不能替代目标华为 NPU 验收。
- 2026-07-31 使用 ROI v2 双 stem 候选重跑严格 VitisAI，会话在预热前因
  `Invalid NodeIndex` 于厂商 EP 内原生崩溃，0 次推理；因此端到端 p95 和
  NPU 峰值存储继续为 `null`，不能引用混合会话历史延迟。

## 4. 当前交付定位

当前提交定位为“可复现的竞赛工程与证据基线”，不是已经达到最终精度和板端
指标的成品。后续只有在人工 bbox 门禁、ROI 同清单复测、正式事件集、真实
红外和目标 NPU 实机验收全部完成后，才能把最终发布状态改为 `PASS`。

当前 ROI/级联实验明细见
`docs/evaluation/ROI级联与门禁实验_20260730.md`。
