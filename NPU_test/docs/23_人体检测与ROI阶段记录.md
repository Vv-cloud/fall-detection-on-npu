# 人体检测与 ROI 阶段执行记录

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

本批只执行到“全量人体检测后台任务启动”。按照任务约定，长任务转入后台后
暂停，不在同一批自动继续 bbox 转换、ROI 裁剪或训练。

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

## 6. 后台完成后的下一批任务

1. 检查进程退出状态、stderr、report 与 checkpoint SHA；
2. 验证 4,772/4,772 覆盖、失败 0、零检出 0；
3. 若未全覆盖，只使用 train/val 研究阈值或人工修框，不用 test 调参；
4. 冻结 detector report 后转换 `person_boxes.csv`；
5. 抽取并人工标注至少 200 张，计算 IoU Recall；
6. 生成 4,772 张统一 ROI，核对全部图片和派生报告；
7. 用 ROI train/val 重训练，最终只在固定 667 张 test 上评一次；
8. 与 full-frame Accuracy 0.662669、Macro-F1 0.590577、
   falling Recall 0.493750 做同口径比较。
