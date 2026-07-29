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
人体检测器或姿态模型对每张实际输入帧推理。检测输出使用 CSV：

```csv
image,category,x1,y1,x2,y2,image_width,image_height,confidence,track_id,coordinate_space,detector,detector_version,model_sha256
train/standing/example.jpg,person,320,90,790,1010,1920,1080,0.93,person-1,pixel_xyxy,yolo-person,1.0.0,0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
```

约束如下：

- `image` 必须精确对应数据清单中相对于 `frames/` 的路径；
- 坐标必须是原始帧上的 `pixel_xyxy`，工具会与实际图片宽高交叉验证；
- `category` 只有 `person` 会进入 bbox 清单；
- `confidence` 必须位于 `[0, 1]`；
- `detector`、`detector_version` 和 64 位 `model_sha256` 不得缺失；
- 同一输出清单只能使用一个检测器版本和一个模型哈希；
- 默认要求每张清单图像至少有一个合格人体框，防止静默丢样本。

这些框是 `detector-derived bbox`，不是 OmniFall ground truth。用于训练前必须
保留检测模型、阈值、源清单和输出清单哈希，并进行人工抽查。

## 4. 转换为 ROI 工具链格式

```powershell
python -m training.omnifall_bbox_manifest convert `
  --data-root data/omnifall `
  --detector-manifest data/omnifall/person_detections.csv `
  --output data/omnifall/person_boxes.csv `
  --min-confidence 0.35

python -m training.prepare_roi_dataset `
  --data-root data/omnifall `
  --bbox-manifest data/omnifall/person_boxes.csv `
  --source-preparation-report data/omnifall/preparation_report.json `
  --output-root data/omnifall_roi
```

转换器会：

1. 校验图像属于指定数据划分；
2. 读取实际图片并核对检测清单宽高；
3. 裁剪越界坐标并拒绝零面积框；
4. 按 `image`、框面积、置信度生成确定性顺序；
5. 输出归一化 `x/y/w/h` 和带 SHA-256 的转换报告；
6. 在写文件前检查人体框缺失率。

`prepare_roi_dataset` 会沿用现有“最大面积优先、置信度次优先”规则选择单人
ROI。多人物场景尚未解决，必须作为当前局限单独报告。

## 5. 正式训练前验收

1. 固定人体检测模型文件并计算 SHA-256；
2. 训练、验证、测试划分分别统计 bbox 缺失率；
3. 每个动作类别随机检查不少于 20 张，总计不少于 100 张；
4. 单独复核躺卧、跌倒、画面边缘、遮挡和多人场景；
5. 记录检测阈值和所有人工修订，不得用测试集效果反向挑选阈值；
6. 将 detector-derived bbox 与人工复核子集分开报告；
7. 使用同一数据清单比较 full-frame 与 ROI 模型，报告 Macro-F1、
   falling Recall 和逐类混淆矩阵。
