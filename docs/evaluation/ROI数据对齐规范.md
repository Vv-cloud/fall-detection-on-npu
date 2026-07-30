# FallGuard 训练与部署 ROI 对齐规范

## 1. 问题

现有 MobileNetV3-Small 基线使用 OmniFall 完整视频帧训练，而应用复核阶段输入人体框裁剪图。两者在人物比例、背景范围和边界扩展上不一致，模型可能依赖训练背景，也可能无法适应运行时放大的人体 ROI。

本次改动建立统一 ROI 契约和数据转换工具。2026-07-30 已使用 detector-derived train/validation bbox 生成分析候选并重训，但 bbox report 明确为 `analysis_only`，且两个确认无人的 standing 没有伪造人体框，因此结果仍不能替代正式人工 bbox 门禁。完整结果见 [ROI v2 级联与门禁实验](ROI级联与门禁实验_20260730.md)。

## 2. 统一 ROI 契约

当前策略版本：`fallguard-roi-v2`。v1 将人体框直接拉伸为正方形，已被验证会破坏人体宽高比，因此不再作为当前训练与运行时契约。

处理步骤：

1. bbox 使用相对图片宽高的归一化坐标 `x, y, w, h`；
2. 人体框在水平和垂直方向分别扩展自身宽高的 10%；
3. 扩展结果裁剪到画面范围；
4. 按矩形区域裁剪 BGR 图像；
5. 保持宽高比缩放到最长边 256，并以 ImageNet 均值色居中填充到 `256 × 256`，不拉伸人体姿态；
6. 模型预处理再缩放到模型输入 `224 × 224`。

共享实现位于：

```text
fallguard/roi.py
```

运行时事件缓存和训练数据转换器必须调用该模块，禁止各自实现不同的扩边和缩放规则。

## 3. bbox 清单格式

```csv
image,x,y,w,h,confidence,track_id
train/standing/example.jpg,0.25,0.08,0.32,0.84,0.93,person-1
```

字段：

- `image`：相对于数据集 `frames/` 的图片路径；
- `x, y, w, h`：归一化人体框；
- `confidence`：检测置信度；正式清单必填；
- `track_id`：人物编号；正式清单必须非空且同图唯一；
- `bbox_source`、`bbox_source_version`、`bbox_model_sha256`：正式清单必填，
  用于绑定检测器与模型身份。

同一图片允许出现多个人体框。为与当前运行时只处理最大目标的行为一致，转换器按“最大面积优先、置信度次优先”选择一个框。多人正式方案上线后，应同时升级运行时和训练清单策略。

## 4. 生成 ROI 数据

先使用确定的人体检测或姿态前端，为现有 `frames/` 图片生成 bbox 清单，再执行：

```powershell
python -m training.prepare_roi_dataset `
  --data-root data/omnifall `
  --bbox-manifest data/omnifall/person_boxes.csv `
  --bbox-report data/omnifall/person_boxes.report.json `
  --source-preparation-report data/omnifall/preparation_report.json `
  --output-root data/omnifall_roi `
  --roi-size 256 `
  --roi-margin 0.10
```

提供 `--source-preparation-report` 表示正式转换，此时 `--bbox-report` 也为
必填。工具会重新核对官方数据身份、三个源 manifest、每张源图 SHA-256、
逐类覆盖、bbox CSV、bbox report 及其引用的 detector report，并强制 bbox
缺失数为 0。任一源图、清单、报告或模型身份被替换都会在裁剪前失败，避免把
未审计的人体框重新签发为合法 ROI。

仅在分析检测失败率时才允许省略正式源报告并临时放宽：

```powershell
python -m training.prepare_roi_dataset `
  --data-root data/omnifall `
  --bbox-manifest data/omnifall/person_boxes.csv `
  --output-root data/omnifall_roi `
  --max-missing-rate 0.02
```

放宽后缺失样本会被跳过，报告必须记录各数据划分的跳过数量。

## 5. 输出

输出目录包含：

- `frames/`：统一裁剪后的 ROI 图片；
- `train_manifest.csv`；
- `val_manifest.csv`；
- `test_manifest.csv`；
- `roi_report.json`；
- `roi_preparation_report.json`（仅正式转换生成）。

新 manifest 会增加：

- ROI 图片内容的 `image_sha256`；
- 实际使用的 bbox；
- bbox 置信度和 track_id；
- ROI 尺寸、扩边比例和策略版本。

`roi_report.json` 会记录 bbox 清单 SHA-256、选择规则、缺失率和每个数据划分
的处理数量。`roi_preparation_report.json` 使用
`phasefall-omnifall-roi-preparation-v1`，绑定官方全帧 preparation、源/ROI
manifest、bbox 清单、bbox/detector report、模型身份、裁剪契约、逐类覆盖和
全部 SHA-256。

## 6. 验收

完成 ROI 数据生成后必须：

1. 随机检查不少于 100 张裁剪图；
2. 分别统计站立、弯腰、坐下、躺卧和跌倒的 bbox 缺失率；
3. 对比整帧基线与 ROI 重训练结果；
4. 使用同一真实视频集合计算事件级 Recall、FA/h 和 TTD；
5. 固定 detector/bbox report、bbox 清单、源/ROI manifest、全帧/ROI
   preparation 和全部 SHA-256；
6. 在文档中说明当前最大目标策略对多人场景的限制。

在完成上述实验前，竞赛材料只能写“已建立统一 ROI 工具链”，不能写“ROI 对齐已提升准确率”。
