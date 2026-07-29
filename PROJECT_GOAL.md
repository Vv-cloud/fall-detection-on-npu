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

## 3. 2026-07-29 已验证状态

- 工程基线、数据准备、训练/评测接口、事件链路和证据门禁已经建立。
- MobileNetV3-Small 的固定 Sobel 边缘先验候选已接入训练、checkpoint、ONNX
  导出和双参考后端测试；探索性同清单消融未提高总体 Accuracy，且本地清单
  不满足正式证据门禁，因此不替换正式模型、不改变当前模型门禁结论。
- 官方 OF-Syn 固定 667 张 test 的 full-frame 复测结果为 Accuracy
  `0.662669`、Macro-F1 `0.590577`、`falling` Recall `0.493750`，
  因而 `MODEL_PASS=FAIL`，不得写成达到竞赛准确率目标。
- YOLOv8n Pose 人体检测已完成 4,772/4,772 张推理，其中 12 张零检出；
  同片段重采样诊断为 10/12 找到候选、2/12 仍未恢复。该诊断未修改正式
  数据，也不是准确率证据。
- 240 张 bbox 盲标复核集已经预注册，但人工 GT 尚未填写，
  `metrics=null`，当前不能宣称人体框 Recall、Precision 或 IoU 达标。
- 真实红外事件集、目标华为 NPU Runtime、无 CPU fallback 的板端 profiler
  仍缺少实机证据，因此 `NPU_PASS` 和最终 `RELEASE_PASS` 均为 `BLOCKED`。

## 4. 当前交付定位

当前提交定位为“可复现的竞赛工程与证据基线”，不是已经达到最终精度和板端
指标的成品。后续只有在人工 bbox 门禁、ROI 同清单复测、正式事件集、真实
红外和目标 NPU 实机验收全部完成后，才能把最终发布状态改为 `PASS`。
