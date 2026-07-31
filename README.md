# FallGuard Edge：端侧跌倒检测工程基线

FallGuard Edge 是本仓库面向华为专项赛道构建的本地视频分析工程。系统接收视频文件，使用低成本 CPU 筛查候选事件，再调用启发式或 ONNX 模型复核候选窗口，最后生成标注视频、事件 JSON 和证据帧。

当前仓库已经形成可运行的工程基线，但尚不能视为最终竞赛模型：

- 已实现：视频处理、事件缓存、状态机、Web 任务队列、结果视频和事件证据。
- 初步验证：MobileNetV3-Small 五分类模型、FP32 ONNX 导出、CPU 参考推理。
- 候选实现：模型内固定 Sobel 边缘先验已接入训练、checkpoint 和 ONNX 导出；Large 多尺度候选配合验证集选出的三视图，在本地探索清单达到 75.5622% Accuracy，但证据不满足正式门禁，因此未替换正式模型。
- 已实现候选接口：真实 8/16 位 IR 与伪彩输入适配、来源哈希校验、RGB/IR 分域事件评测和 1080P 全链路采样。
- 待验证：仓库尚无真实红外视频/标注和厂商 profiler，真实红外效果、正式视频事件指标、纯 NPU 峰值存储及可声明的端到端时延仍为 `BLOCKED`。

最终目标、量化门禁和当前边界见[项目目标与当前边界](PROJECT_GOAL.md)，
竞赛技术路线和现有实现的对应关系见[竞赛路线与实现对照](docs/architecture/竞赛路线与实现对照.md)。

## 1. 安装与运行

在仓库根目录执行：

```powershell
python -m pip install -r requirements.txt
python app.py
```

浏览器访问 `http://127.0.0.1:8000`。

训练和 ONNX 导出需要额外依赖：

```powershell
python -m pip install -r requirements-training.txt
```

重新生成 DOCX 需要独立安装文档依赖：

```powershell
python -m pip install -r requirements-docs.txt
```

也可以直接使用 Uvicorn：

```powershell
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

## 2. 检测模式

- 默认模式：使用 CPU 运动框和启发式复核，不依赖模型文件。该模式用于验证完整工程流程，不代表竞赛精度。
- MediaPipe 模式：安装 MediaPipe，并设置 `FALL_POSE_BACKEND=mediapipe`。
- ONNX 正式报警模式：必须成套设置 `FALL_ONNX_MODEL`、`FALL_REVIEW_INFERENCE_PROFILE` 和 `FALL_REVIEW_POLICY`。输出顺序必须为 `standing, bending, sitting, lying, falling`；模型、双视图 profile 或策略 SHA 不匹配时拒绝运行。
- NPU 模式：安装目标平台的 ONNX Runtime Execution Provider，设置 `FALL_REVIEW_DEVICE=npu`，再选择对应 Provider。

环境变量：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `FALL_RUNTIME_DIR` | `runtime` | 上传视频和任务结果目录 |
| `FALL_MAX_UPLOAD_MB` | `500` | 最大上传文件大小 |
| `FALL_WORKERS` | `2` | 并发分析任务数 |
| `FALL_POSE_BACKEND` | `auto` | `auto`、`mediapipe` 或 `motion` |
| `FALL_ONNX_MODEL` | 未设置 | 五分类 ONNX 模型路径 |
| `FALL_REVIEW_INFERENCE_PROFILE` | 未设置 | 正式候选固定为 `edge-dual-view`；与模型、策略成套配置 |
| `FALL_REVIEW_POLICY` | 未设置 | validation 选定的非跌倒排除策略 JSON；与模型、profile 成套配置 |
| `FALL_REVIEW_DEVICE` | `auto` | `auto`、`npu`、`cpu` 或 `opencv` |
| `FALL_NPU_PROVIDER` | `auto` | NPU 别名或完整 Provider 名称 |
| `FALL_NPU_PROVIDER_OPTIONS` | 未设置 | Provider 参数 JSON |
| `FALL_NPU_STRICT` | `0` | 设为 `1` 时禁止 CPU 回退 |
| `FALL_NPU_CACHE` | 模型旁缓存目录 | AMD Vitis AI 编译缓存 |
| `FALL_OPENVINO_DEVICE` | `NPU` | Intel OpenVINO 目标设备 |
| `FALL_CANN_DEVICE_ID` | `0` | Huawei Ascend 设备编号 |
| `FALL_QNN_BACKEND` | 平台默认值 | Qualcomm QNN HTP 后端库 |

## 3. 使用已训练模型

仓库中的 FP32 ONNX 模型位于：

```text
models/fall_mobilenetv3_small_v1/fall_classifier_fp32.onnx
```

不配置模型时可启动启发式工程演示；它不代表竞赛精度：

```powershell
python app.py
```

确定采用的候选报警链必须同时配置候选 ONNX、双视图和策略：

```powershell
$env:FALL_ONNX_MODEL=(Resolve-Path "path\to\candidate\fall_classifier_fp32.onnx")
$env:FALL_REVIEW_INFERENCE_PROFILE="edge-dual-view"
$env:FALL_REVIEW_POLICY=(Resolve-Path "evidence\accuracy\nonfall_rejection_policy_20260730.json")
$env:FALL_REVIEW_DEVICE="cpu"
python app.py
```

策略 JSON 绑定候选模型 SHA-256 `c184d99d...b78a250`。仓库正式基线模型的 SHA
不同，不能与该策略混用；缺少三项中的任一项时 Web 任务会明确失败。

当前模型使用 OmniFall 合成数据子集进行五分类训练。仓库既有历史测试报告为：

| 指标 | 结果 |
|---|---:|
| Accuracy | 66.12% |
| Macro F1 | 0.5790 |
| `falling` Precision | 73.39% |
| `falling` Recall | 56.88% |
| `falling` F1 | 0.6409 |

这些结果是单帧分类指标，不能替代视频事件级 Precision、Recall、FA/h 和报警延迟。

2026-07-29 使用官方 OF-Syn 归档、固定 test manifest 和同一 FP32 ONNX
完成了本机正式复测。667/667 个样本均参与推理，667 个图片 SHA-256
全部通过，且未使用 `--limit`：

| 正式复测指标 | 结果 |
|---|---:|
| Accuracy | 66.2669% |
| Macro F1 | 0.590577 |
| `falling` Precision | 76.6990% |
| `falling` Recall | 49.3750% |
| `falling` F1 | 0.600760 |

本次结果与历史 Accuracy 相差 +0.1499 个百分点，但仍低于团队内部
Accuracy ≥75%、Macro-F1 ≥70%、`falling` Recall ≥80% 和
`falling` F1 ≥75% 的模型发布线。因此它是可审计的 full-frame 基线，
不是已达标候选模型。正式证据位于
`evidence/accuracy/ofsyn_full_frame_fp32.json`。

2026-07-30 继续在同一正式数据链上训练边缘先验候选。只用 train/val 选择
checkpoint 和双视图口径后，未校准候选在固定 test 上达到 Accuracy
77.0615%、Macro-F1 68.6333%、`falling` Recall/F1
81.8750%/77.5148%。其中三项过线，但 Macro-F1 和 bending Recall/F1
仍未通过，因此候选状态为 `DO_NOT_PROMOTE`，正式模型 SHA-256 不变。结构化
结果见 `evidence/accuracy/formal_edge_prior_candidate_20260730.json`。

项目已确定采用同一候选的“先排除非跌倒”报警决策。阈值只在 666 张 validation
上选择：只有聚合 `P(non-fall) >= 0.882014` 才允许排除跌倒，否则保留报警。
固定 667 张 test 的逐图 SHA 全部通过后，`falling` Recall 从 81.8750%
提高到 **91.8750%**，漏检从 29 降到 13；代价是 Accuracy 降到 73.1634%、
Macro-F1 降到 63.9589%、`falling` Precision 降到 59.5142%。因此原五分类
指标继续用于模型门禁，策略后结果作为实际报警决策，不能冒充模型精度
提升。策略与正式复测证据分别位于
`evidence/accuracy/nonfall_rejection_policy_20260730.json` 和
`evidence/accuracy/nonfall_rejection_formal_test_20260730.json`。

固定 YOLOv8n Pose ONNX 随后完成 4,772/4,772 张人体检测推理，0 个运行
失败、输出 6,893 个框；4,760 张有框，12 张零检出，故 ROI 正式转换门禁
仍为 `FAIL`。12 张全部位于 train/val，固定 test 为 667/667 全覆盖。
阈值从 0.25 降至 0.10 仍只恢复 7/12 且产生明显背景假框，因此不做全局
降阈值。12 张逐图目视诊断已写入
`evidence/bbox/yolov8n_pose_zero_detection_visual_review.json`，但该记录
仍需团队成员确认，不属于正式 GT 或准确率证据。

同片段重采样审计随后检查了 163 个候选帧，10/12 个零检出样本找到原始
检测候选，2/12 仍未恢复。报告位于
`evidence/bbox/yolov8n_pose_resampling_audit.json`，其边界固定为
`diagnostic_not_formal_source`：未修改正式数据，不能作为 bbox 准确率或
正式 ROI 证据。

后续分析实验没有改写上述正式链。YOLOv8s Pose 级联只处理 train/validation
4,105 张，以 0.25 主阈值和零检出时 0.05 回退救回 2 张 falling；其余 2 张
是确认无人的 standing。基于 `fallguard-roi-v2` 的最接近候选在 validation
双视图校准后达到 Macro-F1 70.069%、bending Recall/F1
61.538%/48.485%、falling Recall 75.625%，仍未同时过线。该实验保持
`analysis_only`、`DO_NOT_PROMOTE`，未读取固定 test，详见
`docs/evaluation/ROI级联与门禁实验_20260730.md`。

bbox 正式准确率集已经预注册：固定 seed=20260729，从 667 张 test 均匀
无放回抽取 240 张，并提供不暴露 detector 结果的盲标清单。当前尚未填写
人工 GT，报告严格为 `awaiting_human_annotation`、`metrics=null`，不能把
99.7485% 图片覆盖率写成 bbox Recall。证据和模板位于
`evidence/bbox/yolov8n_pose_review_test_uniform_240/`。

通用 ONNX INT8 实验造成 37.75 个百分点的准确率下降，因此已拒绝该量化结果。正式部署应保留 FP32 ONNX 作为源模型，再使用目标 NPU 厂商工具重新量化、编译和验证。

新候选的通用 INT8 全量复测同样被拒绝：Accuracy 从 FP32 单视图 71.514%
降至 47.526%。本机 AMD 外部 VitisAI EP 的适配参数已修复，混合会话可以
运行；但 50 次 profiling 中 191 个唯一节点全部在 CPU、NPU 节点为 0，
严格禁回退也失败，所以这些延迟不属于 NPU 成绩，`NPU_PASS` 仍为 `BLOCKED`。
2026-07-31 对 ROI v2 双 stem 候选再次严格复测，会话在预热前因 VitisAI
`Invalid NodeIndex` 原生崩溃；实测推理次数为 0，p95 与峰值存储均为 `null`。

## 4. NPU 验证

NPU 测试必须使用严格模式，避免将 CPU 回退误认为 NPU 推理：

```powershell
$env:FALL_NPU_STRICT="1"
python training/benchmark_npu.py --provider <目标平台>
```

当前支持的 Provider 别名：

- `amd`：Vitis AI Execution Provider
- `intel`：OpenVINO Execution Provider
- `ascend`：CANN Execution Provider
- `qualcomm`：QNN Execution Provider

详细命令见[NPU 多平台测试](docs/guides/NPU多平台测试.md)。仓库当前没有可证明满足赛题要求的目标板卡日志，因此 NPU 峰值存储和端到端时延仍标记为待验证。

2026-07-29 已在本机 AMD Ryzen AI 7 H 350 上注册 Windows Workload VitisAI EP，设备枚举结果为 AMD `NPU`。候选 ONNX 在 ORT 1.27.0 和 1.23.2 中均进入 VAIML 编译，但最终因 `Invalid NodeIndex`、`Failed to convert ONNX to MLIR` 和图无法拓扑排序而失败，没有产生有效 NPU 推理或时延数据。该结果证明硬件可枚举，不构成 `NPU_PASS`；结构化诊断见 `evidence/npu/amd_vitisai_local_attempt_20260729.json`。

基准脚本即使因无 NPU Provider 而失败，也会写出 `status=blocked` 的 JSON。
最终发布门禁需要 `requirements-training.txt` 中的 ONNX 依赖，并使用
`evaluation/npu_evidence_template.json` 收集统一证据。算子、profiler、
真实 IR 来源和工程回归分别使用 `evaluation/` 下对应的
`*_template.json`，再由以下命令审计：

```powershell
python -m evaluation.npu_acceptance `
  --evidence runs/npu/evidence.json `
  --output runs/npu/acceptance.json
```

审计器会从实际 ONNX、分类 manifest/preparation/archive、事件
ground truth/predictions 和厂商报告复算关键字段；只有
`ENGINEERING/MODEL/NPU/QUANTIZATION` 全部通过才返回总 `PASS`。详细字段
见 [NPU 严格验收规范](docs/evaluation/NPU严格验收规范.md)。

真实红外与完整候选评测使用统一入口。IR 清单必须绑定真实传感器来源报告；
灰度 RGB 不会被接受为 IR 证据：

```powershell
python -m evaluation.evaluate_candidate `
  --manifest runs/candidate/video_manifest.json `
  --ground-truth runs/candidate/ground_truth.json `
  --model path/to/candidate.onnx `
  --classifier-report runs/candidate/classifier.json `
  --npu-report runs/npu/strict.json `
  --vendor-profiler runs/npu/profiler.json `
  --output-dir runs/candidate/result
```

字段、输入示例和当前阻塞项见
[红外与候选全链路评测](docs/evaluation/红外与候选全链路评测.md)。

## 5. 验证工程基线

```powershell
python -B fall_detection_mvp.py --self-test
python -B -m tests.smoke_test
python -B tests/model_integration_test.py
```

冒烟测试会生成一个“站立到倒地”的合成视频，运行完整视频处理流程，并检查标注视频和事件证据。该测试默认使用启发式复核，只验证工程流程，不验证训练模型或 NPU。

模型集成测试会强制使用 OpenCV DNN 加载仓库中的 FP32 ONNX 模型，并验证真实模型参与了候选窗口复核。由于输入是合成矩形，该测试不要求模型确认跌倒，也不能作为准确率结论。

检查竞赛文档引用的基线摘要是否与模型和 JSON 报告一致：

```powershell
python -m training.report_baseline --check
python -B tests/test_event_metrics.py
```

真实测试图片准备完成后，使用实际 ONNX 模型复测五分类准确率：

正式运行前必须先确认 `data/omnifall/preparation_report.json` 存在，
`failures` 全部为 0，且其中 test manifest 的 SHA-256 与本次输入文件一致。
正式报告还会校验逐类 `PASS/LOW_SUPPORT` 覆盖，并输出 Accuracy 与逐类
Precision/Recall 的 95% Wilson 置信区间。

```powershell
python -m evaluation.classifier_accuracy `
  --data-root data/omnifall `
  --manifest data/omnifall/test_manifest.csv `
  --model models/fall_mobilenetv3_small_v1/fall_classifier_fp32.onnx `
  --dataset-kind full-frame `
  --preparation-report data/omnifall/preparation_report.json `
  --source-report models/fall_mobilenetv3_small_v1/test_report.json `
  --output evidence/accuracy/ofsyn_full_frame_fp32.json
```

当前命令已在官方 9,716,480,000 字节归档上完成：归档 SHA-256 为
`c1f7b3be...f13a`，12,000/12,000 个视频路径匹配，train/val/test
分别写入 3,439/666/667 张代表帧且失败数均为 0。由于本机文件过滤器会
阻塞以 `.jpg` 结尾的高并发写入，准备器把标准 JPEG 字节保存为
`.jpg.bin`；OpenCV/Pillow 按文件内容解码，manifest 中的逐图 SHA-256
用于验证载荷未被替换。

当前还使用 Le2i 三帧摘要公开集完成了一次独立的真实外部视频级压力测试。该集合只有视频级 `has_fall`，因此不报告逐帧准确率。固定阈值 0.5 规则得到 Accuracy 63.08%、F1 71.08%、Recall 59.60%；“任一帧 argmax 为 `falling`”规则得到 Accuracy 68.46%、F1 76.30%、Recall 66.67%。这组结果不与 OF-Syn 五分类历史基线合并：

```powershell
python -m evaluation.binary_fall_accuracy `
  --data-root data/le2i_sentinel_frames `
  --model models/fall_mobilenetv3_small_v1/fall_classifier_fp32.onnx `
  --threshold 0.5 `
  --output evidence/accuracy/le2i_video_level.json
```

## 6. 项目文档

完整文档按“使用与工程、架构与评测、数据与模型、竞赛交付、工作记录”分类，
统一入口见 [文档中心](docs/README.md)。涉及当前完成度和发布状态时，优先查阅
[项目目标与当前边界](PROJECT_GOAL.md)和
[代码验收指标与发布门禁](docs/delivery/代码验收指标与发布门禁.md)。

批量视频评测可先运行：

```powershell
python -m evaluation.run_dataset `
  --manifest data/evaluation/manifest.json `
  --output-dir runs/evaluation `
  --pose-backend motion `
  --model models/fall_mobilenetv3_small_v1/fall_classifier_fp32.onnx
```

生成的 `runs/evaluation/predictions.json` 可直接交给事件级评测器。正式准确率结论不得使用 `motion` 占位前端。

常用入口：

- 使用与构建：[使用手册](docs/guides/使用手册.md)、[文件结构](docs/文件结构.md)、[训练说明](training/README.md)
- 架构与评测：[竞赛路线与实现对照](docs/architecture/竞赛路线与实现对照.md)、[事件级评测规范](docs/evaluation/事件级评测规范.md)、[NPU 严格验收规范](docs/evaluation/NPU严格验收规范.md)
- 数据与模型：[ROI 数据对齐规范](docs/evaluation/ROI数据对齐规范.md)、[分类准确率复测规范](docs/evaluation/分类准确率复测规范.md)、[OF-Syn 可复现准备规范](docs/evaluation/OF-Syn可复现准备规范.md)
- 竞赛交付：[初赛解题文档](docs/delivery/初赛解题文档.md)、[初赛 PPT 内容](docs/delivery/初赛PPT内容.md)、[提交包说明](submission/README.md)

初赛交付物位于 `submission/`。解题文档可使用内置文档运行时重新生成：

```powershell
python submission/build_docx.py
```

答辩 PPT 使用 `@oai/artifact-tool` 生成，源码为 `submission/build_pptx.mjs`；其生成环境与逐页渲染验证方法见文件内说明和项目进度日志。正式提交前运行：

```powershell
python submission/check_consistency.py
```

## 7. 协作要求

仓库协作、中文文档和 Commit 规范见根目录的 `CONTRIBUTING.md`。每个功能或文档增量应独立验证并使用 Conventional Commits 提交。
