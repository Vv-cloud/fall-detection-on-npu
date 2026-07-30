# 人体检测与 ROI 阶段执行记录

> 本文主体记录早期 YOLOv8n 正式链。2026-07-30 的后续 YOLOv8s
> train/validation 级联、`fallguard-roi-v2` 重训和门禁淘汰结果见
> [ROI v2 级联与门禁实验](../evaluation/ROI级联与门禁实验_20260730.md)。
> 后续实验为 `analysis_only`，没有覆盖本文记录的正式证据边界。

## 1. 本阶段目标

本阶段不再重复独立 YOLO 跌倒分类跑通，而是把固定人体检测模型接入组长仓库
的竞赛主线，补齐以下链路：

```text
OF-Syn 正式抽帧与逐图 SHA
→ 固定 YOLOv8n Pose ONNX 人体检测
→ phasefall-person-detection-v1 报告
→ 归一化 person_boxes.csv
→ omnifall-detector-bbox-v1 报告
→ fallguard-roi-v1 数据
→ ROI 重训练与 667 张测试集准确率复测
```

本阶段已经完成全量人体检测、零检出阈值审计和 240 张 bbox 正式盲标集
预注册。由于全量检测仍有 12 张零检出，且人工 GT 尚未填写，当前不继续
bbox 转换、ROI 裁剪或训练，不把覆盖率冒充 bbox 准确率。

## 2. 固定模型与运行环境

| 项目 | 固定值 |
|---|---|
| 模型 | YOLOv8n Pose ONNX |
| 导出版本 | Ultralytics 8.4.102 |
| 模型 SHA-256 | `6f462098d9222390ce170b567a9f2479da7ff3ae617a24df37c1802114ed2363` |
| 模型大小 | 13,484,668 字节 |
| 输入/输出 | `1×3×640×640` / `1×56×8400` |
| 类别 | 仅 `person` |
| Runtime | ONNX Runtime 1.28.0 |
| Provider | `CPUExecutionProvider` |
| 预处理 | RGB、NCHW、`[0,1]`、640 居中 letterbox |
| 阈值 | confidence 0.25、NMS IoU 0.45 |
| 许可证 | 模型内嵌元数据标记 `AGPL-3.0`，公开交付前需完成合规确认 |

模型二进制由 `.gitignore` 排除；路径、来源和复核规则见
`models/person_yolov8n_pose_v8.4.102/README.md`。

## 3. 短测证据

阈值仅使用 train/val 固定抽样确定，没有读取 test 结果调参。每个 split、每个
类别按图片路径稳定哈希选择 5 张，共 50 张。

证据目录：

```text
evidence/bbox/yolov8n_pose_smoke_025/
```

实测结果：

| 指标 | 结果 |
|---|---:|
| 待测/解码/推理成功 | 50 / 50 / 50 |
| 有人体框图片 | 50 |
| 零检出图片 | 0 |
| 输出人体框 | 63 |
| 多框图片 | 11 |
| ROI 选框最低/中位置信度 | 0.434139 / 0.900103 |
| ROI 选框面积占比最小/中位/最大 | 0.066849 / 0.269473 / 0.793189 |
| 首次执行平均推理耗时 | 38.601880 ms/图 |

结论仅为：

1. 模型、预处理、坐标还原和 NMS 能处理正式 `.jpg.bin` 内容；
2. 0.25 阈值在固定短测中有覆盖余量；
3. checkpoint 能在第二次执行时复用 50/50 结果且不重复推理。

该短测没有人体空间 ground truth，不能写成 bbox Accuracy、Recall 或 mAP。
正式发布门禁仍要求至少 200 张跨场景人工框，以 IoU ≥0.5 统计人体检测
Recall ≥95%。

## 4. 新增正式门禁

人体检测生成器会逐图重算源图片 SHA-256，保存模型、许可证、Runtime、
Provider、preparation、三个 manifest、阈值、checkpoint、覆盖率和输出 CSV
哈希。限量、失败或零检出的结果不会获得 `formal_eligible=true`。

bbox 转换器在正式 OF-Syn 根目录下强制要求 `--detector-report`，并拒绝：

- 缺失或被替换的模型、CSV、preparation、manifest 和源图片；
- NaN/Inf、退化框、未知图片；
- 空或同图重复 `track_id`；
- 混合检测器、版本或模型 SHA；
- 任一图片零覆盖。

ROI 转换器在正式模式下再强制要求 `--bbox-report`，复核 bbox CSV 与上游
detector report，并将两级路径和 SHA 写入
`phasefall-omnifall-roi-preparation-v1`。

## 5. 后台作业与恢复

全量范围固定为 train 3,439、val 666、test 667，共 4,772 张。后台作业使用：

```text
data/omnifall/background_logs/person_detector_latest_job.json
data/omnifall/background_logs/person_detector.stdout.log
data/omnifall/background_logs/person_detector.stderr.log
data/omnifall/background_logs/person_detections.progress.jsonl
```

状态文件记录 PID、完整参数、模型 SHA、开始时间、最后图片和已处理数量。
checkpoint 每张追加并定期刷盘；进程中断后使用同一模型、清单与阈值加
`--resume` 才能续跑，任一身份字段变化都会拒绝复用旧结果。

## 6. 全量后台任务结果

PID 20104 已正常退出，stderr 为空。状态为 `gate_failed`，原因不是推理
异常，而是正式覆盖门禁拒绝 12 张零检出：

| 指标 | 结果 |
|---|---:|
| 待处理 / 成功 / 失败 | 4,772 / 4,772 / 0 |
| 有检测框图片 | 4,760 |
| 零检出图片 | 12 |
| 输出人体框 | 6,893 |
| 当前批耗时 | 218.931583 秒 |
| 平均吞吐 | 21.796764 张/秒 |
| `formal_eligible` | `false` |

报告、检测 CSV、checkpoint、模型、preparation、三个 manifest 和 4,772 张
源图片的 SHA-256 已全部复算一致。分划分覆盖为：

| 划分 | 检出 / 总数 | 覆盖率 | 零检出 |
|---|---:|---:|---:|
| train | 3,428 / 3,439 | 99.6801% | 11 |
| val | 665 / 666 | 99.8498% | 1 |
| test | 667 / 667 | 100% | 0 |

目视诊断确认 10 张包含横卧、裁边、遮挡或特殊服装人体，是实际 detector
miss；另外两张源帧中没有可见人体：

- `train/standing/fallen__fallen_yo_015__0_0000000_0.jpg.bin`
- `val/standing/fallen__fallen_to_115__9_0000000_1.jpg.bin`

逐图路径、图片 SHA、可见人体判断和低阈值候选结论已固化到：

```text
evidence/bbox/yolov8n_pose_zero_detection_visual_review.json
```

该文件标记为 `accuracy_claim=false`、`formal_ground_truth=false` 且
`team_confirmation_required=true`，只用于把目视诊断变成可追踪记录；
它不能替代 240 张正式盲标 GT，也不能授权候选框进入正式 ROI。

因此当前 99.7485% 图片覆盖率不能写成 bbox Recall。另已发现
`train/falling/fallen__fallen_te_138__1_0000000_0.jpg.bin` 的最大面积
规则只选到远景旁人，没有覆盖近景倒地动作主体，说明“有框”也不等于最终
单人 ROI 正确。

## 7. 阈值与同片段重选审计

阈值审计只读取 train/val 的 12 个零检出，不使用 test 调参：

| 阈值 | 恢复图片 | 仍零检出 |
|---|---:|---:|
| 0.20 | 3 / 12 | 9 |
| 0.15 | 6 / 12 | 6 |
| 0.10 | 7 / 12 | 5 |

低阈值候选中出现货架、器械和球架假框；0.10 的 7 张候选中仅 4 张经诊断
目视可用。因此 `recommended_threshold_for_full_rerun=null`，全局
confidence 继续冻结为 0.25。证据为：

```text
evidence/bbox/yolov8n_pose_threshold_audit.json
```

同一官方标注片段内的候选帧审计已经完成。工具复核了完整 detector report、
官方 split、原采样时刻、9.72 GB 归档 SHA 和对应 TAR 成员，限制动态动作
时间窗，并以关键点、面积和贴边规则筛掉明显假框。12 个零检出样本共审计
163 个候选帧，79 帧产生检测，70 帧存在通过原始质量门禁的框；10/12 个样本
找到 raw detector candidate，另外 2 个仍未恢复：

- `train/lying/lying__lying_te_068__6_0000000_0.jpg.bin`：19 个候选帧仅
  产生 1 个框，因触边被质量门禁拒绝；
- `val/standing/fallen__fallen_to_115__9_0000000_1.jpg.bin`：19 个候选帧
  均未产生检测框。

报告 SHA-256 为
`3a56a2b34f1cec664f9879fdc93a5f818aef725768fa6a995f4c6711517181ee`，
job-state 为 `completed` 且 stderr 为空。输出仍明确为
`diagnostic_not_formal_source`、`accuracy_claim=false`、
`formal_source_modified=false`，必须人工目视复核，不能直接替换正式数据：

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

本次后台任务耗时 83.568672 秒，未持久化候选图片，也未使用 test 结果选择
候选。候选只有在人工确认和正式数据处置规则通过后才可进入后续链路。

## 8. bbox 人工准确率预注册

正式总体指标与困难案例诊断已经分离：

- `formal_uniform_test`：固定 seed=20260729，从固定 667 张 test 中按源图片
  路径和 SHA 均匀无放回抽取 240 张，抽样不依赖 detector 结果；
- `diagnostic_stratified`：可按 split、类别和 detector difficulty 过采样
  困难样本，但永远不能输出正式总体准确率。

当前正式预注册包位于：

```text
evidence/bbox/yolov8n_pose_review_test_uniform_240/
```

240 张样本的类别数为 bending/falling/lying/sitting/standing =
9/56/65/62/48，抽中概率为 0.3598200899550225。盲标清单不暴露框数、
置信度、面积或 difficulty；本地图片目录由 `.gitignore` 排除，可从正式
manifest 确定性再生。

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
  --output evidence/bbox/yolov8n_pose_review_test_uniform_240/bbox_accuracy_pending.json
```

当前 review set 已通过证据完整性门禁，但 detector 全量覆盖门禁仍失败。
由于 `ground_truth_template.csv` 尚未由人工填写，accuracy report 状态是
`awaiting_human_annotation`、`metrics=null`，不得引用 Recall、Precision
或“准确率”数字。

GT 要求每张有人图恰好一个动作主体 `target_person`，其余可见人员标记为
`person`，无人图只能标记一个 `no_person`。完成后评估器会同时报告：

- 全部可见人员的 Recall、Precision、F1、FP/图及 Wilson 区间；
- 实际“最大面积优先、置信度次优先”唯一 ROI 对动作主体的 IoU≥0.5 命中率；
- 选错旁人、可避免错选和失败样例；
- 以源视频为 cluster 的主 95% bootstrap 区间。

## 9. 剩余工作（本批不执行）

1. 人工目视确认同片段重选候选；
2. 对全片段无可靠人体候选的帧形成显式数据质量处置，不用全帧伪框绕过；
3. 由团队成员完成 240 张盲标 GT，运行正式 bbox 准确率评估；
4. 只有零检出处置和目标人物 ROI 门禁均通过后，才冻结 detector report 并
   转换 `person_boxes.csv`；
5. 生成统一 ROI，核对全部图片和派生报告；
6. 用 ROI train/val 重训练，最终只在固定 667 张 test 上评一次；
7. 与 full-frame Accuracy 0.662669、Macro-F1 0.590577、
   falling Recall 0.493750 做同口径比较。
