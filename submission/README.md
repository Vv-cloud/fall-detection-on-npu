# PhaseFall 初赛提交包

本目录保存华为专项赛道初赛材料及其可复现生成脚本。

## 交付物

- `PhaseFall_初赛解题文档.docx`：初赛解题文档；
- `PhaseFall_初赛答辩.pptx`：13 页可编辑答辩演示；
- `manifest.json`：关键材料、模型、正式/历史报告和外部实测证据的 SHA-256 清单。

## 证据边界

- 文档中的 66.12% Accuracy、57.90% Macro-F1 和 64.09% `falling` F1 均来自仓库既有 `test_report.json`，属于 full-frame 历史基线；
- 2026-07-29 官方 OF-Syn full-frame 正式复测评估 667/667 个样本，
  图片哈希 667/667 通过，Accuracy 66.2669%、Macro-F1 59.0577%、
  `falling` Recall 49.3750%、F1 60.0760%；证据完整但低于团队内部
  `MODEL_PASS` 门槛；
- 2026-07-30 边缘先验候选在相同正式 test 达到 Accuracy 77.0615%、
  Macro-F1 68.6333%、`falling` Recall/F1 81.8750%/77.5148%；三项过线，
  但 Macro-F1 与 bending 门槛失败，候选不覆盖正式模型；
- validation 选定的非跌倒排除阈值 0.882014 在相同 test 将 `falling` Recall
  提高到 91.8750%（漏检 29→13），但 Accuracy/Macro-F1 降到
  73.1634%/63.9589%；项目已将其确定为正式报警决策，但不把它写成模型精度
  提升，原始五分类指标仍负责 `MODEL_PASS` 审计；
- 固定 YOLOv8n Pose ONNX 已完成 4,772/4,772 张人体检测推理，运行失败
  为 0，共输出 6,893 个框；其中 4,760 张有框、12 张零检出，因此
  bbox/ROI 正式转换门禁保持 `FAIL`。固定 test 为 667/667 有框，但图片
  覆盖率不能写成 bbox Recall 或准确率；
- bbox 正式人工复核已按固定 seed 从 667 张 test 均匀无放回预注册
  240 张，并提供盲标清单。人工 GT 尚未填写，当前报告严格为
  `awaiting_human_annotation`、`metrics=null`，不得提前引用 Recall、
  Precision 或 bbox 准确率；
- 通用 INT8 比对应 FP32 低 37.75 个百分点，当前不作为部署方案；
- IR 输入契约已支持 8/16 位和伪彩输入，并校验真实来源报告；当前没有真实 IR
  数据和独立报告。1080P RGB 的灰度/伪热转换只用于增强或链路回归，不计入
  真实 IR、IR 分域指标或 1080P IR 证据；
- 本机 AMD Ryzen AI 7 H 350 已由 Windows Workload VitisAI EP 枚举为 NPU；修复外部 EP 参数传递后混合会话可运行，但 50 次 profiling 中 191 个唯一节点全部在 CPU、NPU 节点为 0，严格模式失败，没有有效 NPU p95 或峰值内存证据，状态保持 `BLOCKED`；
- 合成视频测试只验证工程链路，不作为模型准确率；
- Le2i 外部真实数据压力测试使用 130 个视频的三帧摘要和视频级标签。任一帧 argmax 为 falling 时，Accuracy 为 68.46%、Recall 为 66.67%、F1 为 76.30%；该结果不等价于逐帧五分类准确率；
- 正式 OF-Syn 文件为 9,716,480,000 字节，SHA-256 为
  `c1f7b3be...f13a`，严格扫描为 1 个 TAR 逻辑流、12,000/12,000 个官方
  视频路径；train/val/test 写入 3,439/666/667 张代表帧且失败数均为 0。
  首次取得的错误文件仅保留为失败案例，未用于生成上述指标。

## 重新生成与检查

解题文档使用带有 `python-docx` 的项目文档运行时生成：

```powershell
python submission/build_docx.py
```

答辩演示使用 `@oai/artifact-tool` 生成：

```powershell
node submission/build_pptx.mjs submission/PhaseFall_初赛答辩.pptx <临时渲染目录>
```

正式提交前依次运行：

```powershell
python submission/check_consistency.py
python submission/build_manifest.py
python submission/build_manifest.py --check
```

外部真实视频级压力测试复现命令和标签边界见
`docs/evaluation/外部真实数据压力测试.md`。

最终提交以本目录中的 DOCX、PPTX 和 `manifest.json` 为准；源 Markdown、构建脚本、
结构化 evidence 和正式模型哈希均由清单绑定。任何未完成门禁保持 `FAIL` 或
`BLOCKED`，不使用合成 IR、CPU fallback 或估算数字补齐。
