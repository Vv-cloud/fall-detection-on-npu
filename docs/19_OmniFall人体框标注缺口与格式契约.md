# OmniFall 人体框标注缺口与格式契约

## 1. 审查结论

当前 OmniFall 官方元数据不能稳定生成每帧人体 `bbox`，也不能作为人体框
ground truth。

本地证据如下：

- `labels/of-syn.csv` 有 19,228 条时间片段，覆盖 12,000 个视频；
- 19 个字段只包含视频路径、动作类别、起止时间以及人口和场景属性；
- 文件中不存在 `x/y/w/h`、`x1/y1/x2/y2` 或同义空间坐标字段；
- 随机划分包含 9,600 个训练视频、1,200 个验证视频和 1,200 个测试视频，
  三者没有重叠，且完整覆盖 12,000 个视频；
- 官方 `STRUCTURE.md` 将 `of-syn.csv` 定义为 temporal segment annotations；
- 官方 `framewise-syn` 的公开 schema 只有 `path`、`dataset`、
  `frame_labels` 和人口/场景字段，`frame_labels` 是逐帧动作类别序列，
  仍然没有人体空间坐标。

因此不能根据动作区间、相机方位或人物属性反推人体框。这类反推结果没有空间
标注依据，禁止写入 `person_boxes.csv`，也禁止在材料中称为“真实标注框”。

官方依据：

- <https://huggingface.co/datasets/simplexsigil2/omnifall>
- <https://huggingface.co/datasets/simplexsigil2/omnifall/blob/main/STRUCTURE.md>
- <https://datasets-server.huggingface.co/first-rows?dataset=simplexsigil2%2Fomnifall&config=framewise-syn&split=train>

## 2. 本地证据审计

不需要下载视频归档即可运行：

```powershell
python -m training.omnifall_bbox_manifest audit `
  --root data/omnifall `
  --output evidence/bbox/omnifall_bbox_readiness.json
```

报告中的关键边界：

- `can_generate_ground_truth_bbox_from_metadata=false` 表示官方本地元数据没有
  空间标注；
- `detector_conversion_ready=true` 仅表示已生成待检测的
  `train/val/test_manifest.csv`，不代表已有 bbox；
- 标签和划分文件均记录 SHA-256，便于复核审查所针对的数据版本。

## 3. 后续检测输出格式

取得完整视频并按 `training.prepare_omnifall` 生成帧清单后，应使用确定版本的
人体检测器或姿态模型对每张实际输入帧推理。当前批处理实现为
`training.generate_person_detections`，固定使用 YOLOv8n Pose ONNX、
ONNX Runtime CPU、640 居中 letterbox、置信度阈值 0.25 和 NMS IoU 0.45。
检测输出使用 CSV：

```csv
image,source_image_sha256,category,x1,y1,x2,y2,image_width,image_height,confidence,track_id,coordinate_space,detector,detector_version,model_sha256
train/standing/example.jpg.bin,89e7ff753a4bbf07700fa4a68ac709937bd9e06d623604b1fca38e22dd73630e,person,320,90,790,1010,1920,1080,0.93,0,pixel_xyxy,ultralytics-yolov8n-pose-onnx,8.4.102,6f462098d9222390ce170b567a9f2479da7ff3ae617a24df37c1802114ed2363
```

约束如下：

- `image` 必须精确对应数据清单中相对于 `frames/` 的路径；
- `source_image_sha256` 必须与源 manifest 和实际文件内容同时一致；
- 坐标必须是原始帧上的 `pixel_xyxy`，工具会与实际图片宽高交叉验证；
- `category` 只有 `person` 会进入 bbox 清单；
- `confidence` 必须位于 `[0, 1]`；
- 同图 `track_id` 必须非空且不能重复；
- `detector`、`detector_version` 和 64 位 `model_sha256` 不得缺失；
- 同一输出清单只能使用一个检测器版本和一个模型哈希；
- 默认要求每张清单图像至少有一个合格人体框，防止静默丢样本。

这些框是 `detector-derived bbox`，不是 OmniFall ground truth。用于训练前必须
保留检测模型、阈值、源清单和输出清单哈希，并进行人工抽查。
`phasefall-person-detection-v1` 报告会绑定模型文件、许可证、Runtime、
Provider、preparation、三个源 manifest、逐图哈希、覆盖率、checkpoint 和输出
CSV。限量短测或存在零检出的报告必须标记 `formal_eligible=false`。

本轮 4,772 张全量实测得到 4,760 张有框、12 张零检出，test 为
667/667 全覆盖，但 train/val 仍有 11/1 张零检出。因此报告证据完整，
ROI 转换门禁仍失败。把全帧坐标写成伪人体框、无依据地下调全局阈值或静默
丢弃样本都不允许作为修复。

## 4. 转换为 ROI 工具链格式

```powershell
python -m training.generate_person_detections `
  --data-root data/omnifall `
  --model models/person_yolov8n_pose_v8.4.102/yolov8n-pose.onnx `
  --output data/omnifall/person_detections.csv `
  --report data/omnifall/person_detections.report.json `
  --checkpoint data/omnifall/background_logs/person_detections.progress.jsonl `
  --job-state data/omnifall/background_logs/person_detector_latest_job.json `
  --confidence-threshold 0.25 `
  --nms-iou-threshold 0.45 `
  --resume `
  --require-full-coverage
```

全量执行是长任务，应在后台运行并保留 stdout、stderr、PID 和上述状态文件。
报告完成且 `formal_eligible=true`、动作主体人工复核门禁通过后才执行：

```powershell
python -m training.omnifall_bbox_manifest convert `
  --data-root data/omnifall `
  --detector-manifest data/omnifall/person_detections.csv `
  --detector-report data/omnifall/person_detections.report.json `
  --output data/omnifall/person_boxes.csv `
  --min-confidence 0.25

python -m training.prepare_roi_dataset `
  --data-root data/omnifall `
  --bbox-manifest data/omnifall/person_boxes.csv `
  --bbox-report data/omnifall/person_boxes.report.json `
  --source-preparation-report data/omnifall/preparation_report.json `
  --output-root data/omnifall_roi
```

转换器会：

1. 校验 detector report、检测 CSV、模型文件和 preparation 的路径与 SHA-256；
2. 校验图像属于指定数据划分并逐图重算源图片 SHA-256；
3. 读取实际图片并核对检测清单宽高；
4. 拒绝 NaN/Inf、空/重复 track、未知图片和混合模型来源；
5. 裁剪越界坐标并拒绝零面积框；
6. 按 `image`、框面积、置信度生成确定性顺序；
7. 输出归一化 `x/y/w/h` 和带 SHA-256 的转换报告；
8. 在写文件前要求正式人体框覆盖率为 100%。

`prepare_roi_dataset` 会沿用现有“最大面积优先、置信度次优先”规则选择单人
ROI，并再次核对 bbox report 及其引用的 detector report。多人物场景只选择
一个目标，因此人工复核必须额外标记动作主体，直接验证最终唯一 ROI，而不能
只统计“画面里至少检测到某个人”。

## 5. 正式训练前验收

1. 固定人体检测模型文件并计算 SHA-256；
2. 训练、验证、测试划分分别统计 bbox 缺失率；
3. 先做 train/val 每类固定抽样短测；阈值不得根据 test 调整；
4. 正式总体评测固定 seed，从 test 均匀无放回抽取不少于 200 张；按 detector
   difficulty 过采样的集合只能用于诊断，不能无权汇总成总体准确率；
5. 使用盲标清单，标注员不得看到检测框、置信度、框数或 difficulty；
6. GT 必须覆盖全部可见人员，并在有人图中恰好标记一个动作主体
   `target_person`；无人图使用唯一 `no_person`；
7. 以 IoU ≥0.5 同时报告全人 Recall、Precision、F1、FP/图和最大面积唯一
   ROI 的动作主体命中率；50 张覆盖短测不能替代该准确率测试；
8. 单独复核躺卧、跌倒、画面边缘、遮挡和多人场景；
9. 记录检测阈值和所有人工修订，不得用测试集效果反向挑选阈值；
10. 将 detector-derived bbox 与人工复核子集分开报告；
11. 使用同一数据清单比较 full-frame 与 ROI 模型，报告 Macro-F1、
   falling Recall 和逐类混淆矩阵。
