# FallGuard 模型训练说明

## 1. 当前训练目标

当前基线模型是五分类 MobileNetV3-Small 单帧复核模型：

| 类别 | 包含动作 |
|---|---|
| `standing` | 行走、站立、起立、跳跃和其他直立动作 |
| `bending` | 跪下、跪姿、下蹲和蹲姿 |
| `sitting` | 坐下和坐姿 |
| `lying` | 主动躺下和躺卧 |
| `falling` | 跌倒过程和跌倒后状态 |

该模型用于验证训练、ONNX 导出和候选窗口复核流程，是竞赛对比基线，不是最终的视频时序模型。

训练脚本默认在 MobileNetV3-Small 前加入固定 Sobel 边缘先验，提取水平边、
垂直边和组合边缘。默认 `dual_stem` 将 RGB 与边缘分别归一化后做门控残差融合，
只增加 480 个可训练参数；探索用 `multiscale` 会在三个尺度继续注入边缘特征。
模块不改变 ONNX 输入接口。结构和消融要求见
`../docs/architecture/边缘先验分类器.md`。

## 2. 安装训练依赖

在仓库根目录执行：

```powershell
python -m pip install -r requirements-training.txt
```

`requirements.txt` 只包含 Web 和视频推理所需的运行依赖；`requirements-training.txt` 额外包含 PyTorch、ONNX、ONNX Runtime、Pillow 和 Hugging Face Hub。

目标 NPU 的编译器、Runtime 和 ONNX Runtime Execution Provider 不放入通用依赖文件，应按照目标芯片厂商文档在独立环境中安装。

## 3. 数据准备

仓库历史基线记录来自 OmniFall OF-Syn：

- 训练帧：3,439；
- 验证帧：666；
- 测试帧：667；
- 划分依据：OmniFall 的源视频划分；
- 采样方式：每个标注动作片段抽取一个代表帧。

2026-07-29 已按固定官方划分重新生成完全相同的 3,439/666/667 样本，
`preparation_report.json` 标记 `formal_eligible=true`，三个 split
写入失败数均为 0。上述数字现在既是历史基线规模，也是本轮正式准备实测规模。

复现正式数据时执行：

```powershell
python -m training.prepare_omnifall `
  --root data/omnifall `
  --archive data/omnifall/data_files/omnifall-synthetic_av1.tar `
  --train-per-class 800 `
  --val-per-class 160 `
  --test-per-class 160 `
  --seed 42 `
  --jpeg-quality 90 `
  --workers 6 `
  --low-support-exception bending=239,26,27 `
  --expected-archive-bytes 9716480000 `
  --expected-archive-sha256 c1f7b3beeedf2ffbdb3a3c131da512ceef0d788a93aac93c656b3978a945f13a
```

工具默认要求官方归档恰好为 9,716,480,000 字节且 SHA-256 为
`c1f7b3be...f13a`。它会扫描至物理文件末尾，兼容串接 TAR 并拒绝段间
非零无效块、危险或重复路径，要求归档视频与三个官方 split 的
12,000 条路径全集完全一致。随后才验证 split 互斥、抽样和抽帧。清单行使用
稳定排序；任一视频缺失或抽帧失败都会阻止写入正式清单。输出报告同时记录
archive 全段结构、metadata 覆盖和三个 manifest 的大小与 SHA-256。
本次官方文件实测 `tar_stream_count=1`。每张代表帧都会关闭后复算实际文件
SHA-256 并写入 manifest；正式准确率工具在推理前逐图复算，旧图片缓存或
事后篡改不能进入正式报告。

普通解压器的可见文件数不能替代官方哈希、完整物理扫描和路径全集审计。
由于本机文件过滤器会阻塞以 `.jpg` 结尾的批量写入，准备器把标准 JPEG
字节保存为 `.jpg.bin`。训练使用 Pillow、评测使用 OpenCV，二者均按文件
内容正确解码。
归档恢复、错误文件历史审计和正式准备结论见
`../docs/evaluation/OF-Syn可复现准备规范.md`。

`--allow-frame-failures` 只允许用于排查坏视频，不得用于正式复测。
`--expected-archive-bytes 0` 与 `--expected-archive-sha256 ""` 只允许用于
明确接受重新打包归档的非官方实验，结果不得进入正式竞赛准确率表。

当前数据准备流程使用完整视频帧，而应用运行时会裁剪人体 ROI。该训练—部署
分布差异是已知问题，后续必须统一 ROI 后重新训练和评测。完整证据要求见
`../docs/evaluation/OF-Syn可复现准备规范.md`。

## 4. 模型训练

```powershell
python -m training.train_classifier `
  --output models/fall_mobilenetv3_small_v1 `
  --batch-size 128 `
  --workers 8
```

默认启用 `--edge-prior`。训练原始 MobileNetV3-Small 对照组时使用
`--no-edge-prior`；两组必须使用相同 manifest、随机种子和训练超参数。
正式消融还应同时传入 `--deterministic`，脚本会关闭 cuDNN benchmark、启用
确定性算法，并把 seed、超参数和确定性设置写入 checkpoint 与测试报告。
本轮探索性结果见 `../docs/evaluation/边缘先验消融实验.md`。Large 多尺度候选
配合验证集选出的三视图达到 75.5622% 本地 Accuracy，但数据证据不满足正式口径，因此当前
仍保留原始发布模型及其门禁状态。

当 CUDA 可用时，训练脚本会使用 NVIDIA GPU。训练结束后保存模型权重、训练日志和测试报告。

现有测试报告：

```text
models/fall_mobilenetv3_small_v1/test_report.json
```

报告中的 Accuracy 和 F1 是单帧分类指标，不能替代视频事件级 Precision、Recall、FA/h 和报警延迟。

本轮正式 full-frame 复测证据为
`evidence/accuracy/ofsyn_full_frame_fp32.json`：667/667 样本、
667/667 图片哈希通过，Accuracy 0.662669、Macro-F1 0.590577、
`falling` Precision/Recall/F1 为 0.766990/0.493750/0.600760。
该结果低于团队内部模型发布线，应作为下一轮 ROI 对齐与重训练的可审计基线。

## 5. ONNX 导出与量化

```powershell
python -m training.export_quantize `
  --checkpoint models/fall_mobilenetv3_small_v1/best.pt `
  --output models/fall_mobilenetv3_small_v1
```

模型输入输出约定：

| 项目 | 内容 |
|---|---|
| 输入名称 | 以导出模型为准 |
| 输入形状 | `1 × 3 × 224 × 224` |
| 颜色顺序 | RGB |
| 归一化 | ImageNet mean/std |
| 模型内先验 | checkpoint 启用时由 ONNX 内部计算 Sobel 三通道边缘特征 |
| 输出形状 | `1 × 5` |
| 类别顺序 | `standing, bending, sitting, lying, falling` |

通用 ONNX Runtime INT8 QDQ 量化因准确率下降超过 3% 门槛而被拒绝。部署时保留 `fall_classifier_fp32.onnx` 作为源模型，再使用目标 NPU 厂商工具重新校准、量化和编译。

## 6. NPU 严格验证

在目标厂商环境中执行：

```powershell
python training/benchmark_npu.py --provider <目标平台>
```

Provider 别名：

- `amd`
- `intel`
- `ascend`
- `qualcomm`

验收时必须禁止 CPU 回退，并记录：

- 目标芯片、OS、SDK 和驱动版本；
- 模型文件和 SHA256；
- 实际 Provider 和算子分配；
- 预处理、NPU 推理、后处理和端到端 p50/p95；
- NPU 峰值存储；
- 至少 1,000 帧连续运行结果。

诊断时可加 `--profile` 保存 ORT 节点级 Provider 分配；正式验收要求 NPU 节点
数大于 0 且 CPU 节点数为 0。

详细步骤见 `../docs/guides/NPU多平台测试.md`。

### 6.1 本机 AMD NPU 诊断结果

2026-07-29 在 AMD Ryzen AI 7 H 350（NPU 驱动 `32.0.203.314`）上，通过
Windows Workload AMD VitisAI EP `1.8.53.0` 的外部插件接口成功枚举到
`type=NPU`、`vendor=AMD` 的设备。可用以下参数复现外部 EP 注册：

```powershell
python training/benchmark_npu.py `
  --provider amd `
  --provider-library "<Windows Workload目录>\ExecutionProvider\onnxruntime_vitisai_ep.dll" `
  --provider-library-name VitisAIExecutionProvider
```

外部插件模式原先丢失默认 VitisAI cache 参数，现已修复。修复后 Small 基线
和多尺度候选均能建立带 CPU fallback 的缓存会话，但严格模式仍失败；候选
50 次 profiling 中 CPU 节点事件 10,505、唯一 CPU 节点 191，NPU 节点事件
为 0。因此混合会话延迟不能作为 NPU 成绩，状态保持 `BLOCKED`。后续应使用
对应 Windows ML Runtime API 或 AMD 官方 Ryzen AI SDK。

## 7. 已知限制

- 训练数据目前以合成数据为主；
- 训练使用全帧，部署复核使用人体 ROI；
- `falling` 类合并了跌倒过程和跌倒后状态；
- 模型是单帧分类器，不能直接理解动作阶段；
- Sobel 先验强调轮廓方向，但不能替代跨帧时序建模；
- 尚无真实红外独立测试结果；
- 本机 AMD NPU 可枚举且混合会话可运行，但 profiling 显示全部节点在 CPU，尚无有效 NPU 性能和内存证据；

这些限制应作为下一阶段的数据、时序模型和端侧验证任务，不得在竞赛文档中写成已解决问题。

## 8. 生成基线摘要

执行：

```powershell
python -m training.report_baseline
python -m training.report_baseline --check
```

第一条命令根据模型、`test_report.json` 和 `export_report.json` 生成
`docs/evaluation/基线指标摘要.md`；第二条命令用于检查文档是否因模型或报告更新而过期。

## 9. 生成统一人体 ROI 数据

官方 OF-Syn metadata 只有时间片段标签，没有人体空间坐标。先保存审计证据：

```powershell
python -m training.omnifall_bbox_manifest audit `
  --root data/omnifall `
  --output evidence/bbox/omnifall_bbox_readiness.json
```

完整帧清单生成后，使用固定版本的人体检测器输出像素级 `pixel_xyxy` 清单。
当前固定资产为 YOLOv8n Pose ONNX（Ultralytics 8.4.102，640 输入，仅
`person` 类）：

```text
models/person_yolov8n_pose_v8.4.102/yolov8n-pose.onnx
SHA-256 6f462098d9222390ce170b567a9f2479da7ff3ae617a24df37c1802114ed2363
```

模型二进制不进入普通 Git 提交；来源、大小、许可证与哈希复核方法见同目录
`README.md`。正式生成前先在 train/val 做固定抽样短测，禁止根据 test 调参：

```powershell
python -m training.generate_person_detections `
  --data-root data/omnifall `
  --model models/person_yolov8n_pose_v8.4.102/yolov8n-pose.onnx `
  --output evidence/bbox/yolov8n_pose_smoke_025/person_detections.csv `
  --report evidence/bbox/yolov8n_pose_smoke_025/person_detections.report.json `
  --checkpoint evidence/bbox/yolov8n_pose_smoke_025/person_detections.progress.jsonl `
  --splits train val `
  --sample-per-class 5 `
  --confidence-threshold 0.25 `
  --nms-iou-threshold 0.45
```

本机 50 张固定短测达到 50/50 解码与检测覆盖、0 张零检出；按 ROI 规则选框
后的最低置信度为 0.434139。它只验证运行链、阈值余量和覆盖率，不等于 bbox
准确率。人工 IoU 复核必须另行报告。

全量检测支持逐图 checkpoint 与 `--resume`。完成后再把检测清单转换成可追溯
的归一化 bbox：

本轮全量执行实际处理 4,772/4,772 张、0 失败，输出 6,893 个框并覆盖
4,760 张；12 张零检出使 report 保持 `formal_eligible=false`。低阈值审计
只使用 train/val，并明确不使用 test 调参：

```powershell
python -m training.audit_person_detection_thresholds `
  --data-root data/omnifall `
  --baseline-report data/omnifall/person_detections.report.json `
  --model models/person_yolov8n_pose_v8.4.102/yolov8n-pose.onnx `
  --thresholds 0.20 0.15 0.10 `
  --allowed-splits train val `
  --output evidence/bbox/yolov8n_pose_threshold_audit.json
```

0.20/0.15/0.10 分别只恢复 3/6/7 张，且低阈值出现明显背景假框，因此没有
推荐全量重跑阈值，正式 confidence 继续为 0.25。

12 张逐图目视诊断另保存在
`evidence/bbox/yolov8n_pose_zero_detection_visual_review.json`。它绑定
阈值审计 SHA 和每张源图 SHA，但明确为非正式 GT、待团队成员确认，不能把
其中的可用候选直接晋升为正式 bbox。

同片段重选只产生待目视复核的诊断候选，不直接改数据。正式执行会流式复算
9.72 GB 归档 SHA，并逐字节核对 12 个目标 TAR 成员和本地视频，因此应放到
后台：

```powershell
python -m training.audit_person_detection_resampling `
  --data-root data/omnifall `
  --baseline-report data/omnifall/person_detections.report.json `
  --baseline-report-sha256 c4de1dbede6959654a5c5a8192250af6df6713cc3bc3a27930ed3792855923e7 `
  --model models/person_yolov8n_pose_v8.4.102/yolov8n-pose.onnx `
  --archive data/omnifall/data_files/omnifall-synthetic_av1.tar `
  --output evidence/bbox/yolov8n_pose_resampling_audit.json `
  --job-state data/omnifall/background_logs/person_resampling_audit_job.json
```

任何 `raw_detector_candidate` 都必须人工目视确认；工具输出明确为
`diagnostic_not_formal_source`，不能直接替换源图片。

正式 bbox 准确率使用独立 test 概率样本，不使用按 detector difficulty
过采样的诊断集：

```powershell
python -m training.build_bbox_review_set `
  --data-root data/omnifall `
  --detector-csv data/omnifall/person_detections.csv `
  --detector-report data/omnifall/person_detections.report.json `
  --preparation-report data/omnifall/preparation_report.json `
  --output-dir evidence/bbox/yolov8n_pose_review_test_uniform_240 `
  --sampling-mode formal_uniform_test `
  --splits test `
  --sample-size 240 `
  --seed 20260729

python -m evaluation.bbox_accuracy `
  --review-manifest evidence/bbox/yolov8n_pose_review_test_uniform_240/review_manifest.csv `
  --review-report evidence/bbox/yolov8n_pose_review_test_uniform_240/review_report.json `
  --detector-csv data/omnifall/person_detections.csv `
  --ground-truth evidence/bbox/yolov8n_pose_review_test_uniform_240/ground_truth.csv `
  --output evidence/bbox/yolov8n_pose_review_test_uniform_240/bbox_accuracy.json
```

标注前使用 `ground_truth_template.csv`，不要改写已冻结的 review manifest。
盲标 GT 尚未完成时不要传 `--ground-truth`；评估器只核验证据链并输出
`metrics=null`。GT 完成后会同时复算全人 Recall/Precision/F1、FP/图、
最大面积唯一 ROI 的动作主体命中率和源视频 cluster bootstrap 区间。

只有零检出完成可审计处置、人工 GT 指标通过且 detector report 获得
`formal_eligible=true` 后，才能继续：

```powershell
python -m training.omnifall_bbox_manifest convert `
  --data-root data/omnifall `
  --detector-manifest data/omnifall/person_detections.csv `
  --detector-report data/omnifall/person_detections.report.json `
  --output data/omnifall/person_boxes.csv `
  --min-confidence 0.25
```

这些框属于 `detector-derived bbox`，不是 OmniFall ground truth。转换报告
必须保留检测器版本、模型 SHA-256、源清单哈希和覆盖率。正式转换会重算检测
CSV、模型、preparation、三个 manifest 和逐图源图片哈希，并要求覆盖率为
100%。

随后执行：

```powershell
python -m training.prepare_roi_dataset `
  --data-root data/omnifall `
  --bbox-manifest data/omnifall/person_boxes.csv `
  --bbox-report data/omnifall/person_boxes.report.json `
  --source-preparation-report data/omnifall/preparation_report.json `
  --output-root data/omnifall_roi
```

正式转换会先核对全帧 preparation、源 manifest 和每张源图 SHA-256，且不允许
缺失 bbox；同时必须核对 bbox report 及其引用的 detector report，任一报告或
模型来源被替换都会失败。完成后除 `roi_report.json` 外还会生成
`roi_preparation_report.json`，供 ROI 准确率复测继续核验证据链。转换器调用
与应用运行时相同的 `fallguard-roi-v2` 等比例缩放与居中填充规则。详细格式和验收要求见
`../docs/evaluation/ROI数据对齐规范.md`。
官方标注缺口、检测输出格式和人工抽查要求见
`../docs/evaluation/OmniFall人体框标注缺口与格式契约.md`。

## 10. 多尺度边缘候选

当前受控候选使用 MobileNetV3-Large、三尺度边缘金字塔和正则化训练：

```powershell
python -m training.train_classifier `
  --data data/omnifall `
  --output runtime/experiments/multiscale_regularized `
  --epochs 16 --batch-size 64 --workers 4 --seed 42 `
  --backbone large --edge-prior --edge-fusion multiscale `
  --augmentation-profile strong --sampler balanced `
  --focal-gamma 1 --mixup-alpha 0.2 --mixup-probability 0.35 `
  --early-stopping-patience 5 --selection-falling-recall-weight 0.2 `
  --no-evaluate-test --edge-learning-rate-multiplier 5 --deterministic
```

部署或复测时显式启用验证集选出的双视图；默认单视图不会被改变：

```powershell
python fall_detection_mvp.py `
  --model path/to/fall_classifier_fp32.onnx `
  --review-inference-profile edge-dual-view
```

双视图执行两次推理，不增加参数或 ONNX 体积，但目标 NPU 必须重新完成 p95、
峰值存储和无 CPU fallback 验收。

## 11. 确定采用的非跌倒排除报警策略

正式报警决策不修改 ONNX，而是在 validation 上选择“允许排除跌倒”的最低
`P(non-fall)`。候选选择阶段不得读取 test：

```powershell
python -m training.calibrate_nonfall_policy `
  --model path/to/fall_classifier_fp32.onnx `
  --data-root data/omnifall `
  --manifest data/omnifall/val_manifest.csv `
  --inference-profile edge-dual-view `
  --minimum-falling-recall 0.90 `
  --output evidence/accuracy/nonfall_rejection_policy.json
```

正式复测通过 `evaluation.classifier_accuracy --decision-policy <策略 JSON>`
加载策略；候选运行时必须使用相同文件和 inference profile：

```powershell
python fall_detection_mvp.py `
  --model path/to/fall_classifier_fp32.onnx `
  --review-inference-profile edge-dual-view `
  --review-policy evidence/accuracy/nonfall_rejection_policy.json
```

加载器会核对策略的模型 SHA、validation 选择口径和 inference profile。
策略报告必须与原始五分类指标分开呈现：它以 Precision、Accuracy 和 Macro-F1
下降为代价提高 `falling` Recall，不能表述成模型精度提升。策略后指标用于
正式报警决策，原始 argmax 指标继续用于模型能力和 `MODEL_PASS` 审计。

## 12. bending 训练期时序扩充

只扩充 train 中已标注 bending 片段，validation/test 清单保持不变：

```powershell
python -m training.expand_bending_training `
  --source-root data/omnifall `
  --output-root runtime/experiments/omnifall_temporal_bending4 `
  --bending-frames-per-segment 4 --workers 8
```

工具会验证视频划分无交叉，为源图片建立硬链接并从每个 bending 标注区间抽取
补充帧，输出 `training_derivation_report.json`。补充帧只用于训练多样性，不得
计为新的独立 support。训练脚本还支持默认关闭的
`--class-weight-multipliers` 和 `--bending-hard-negative-weight`；它们必须只根据
validation 选择，不能用 test 调参。本轮结果与拒绝原因见
`../docs/evaluation/bending时序扩充实验.md`。
