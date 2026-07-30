# bending 时序扩充与边界训练实验

## 结论

2026-07-30 的本轮实验没有产生可发布模型。训练期时序扩充能把 validation
上的 `bending` Recall 提高到 65.38% 以上，但 Precision 只有约 20%，因此
`bending` F1、Macro-F1 和 `falling` Recall 无法同时通过门禁。所有候选均在
validation 阶段淘汰，没有再次读取固定 test，也没有执行 INT8 或 NPU 晋级测试。

正式候选、正式 test 结果、非跌倒排除报警策略和 `DO_NOT_PROMOTE` 状态保持不变。

## 数据派生

`training.expand_bending_training` 只扩充 train：对 239 个独立 bending 标注片段
各保留原代表帧，并从同一标注时间区间抽取 3 个补充时序位置，得到 956 张真实
训练帧。补充帧不是同一图片的重复采样，也不增加独立样本 support。

- 派生训练集：4,156 张，其中 bending 956 张；
- validation：666 张，manifest 与正式源文件逐字节一致；
- test：667 张，manifest 与正式源文件逐字节一致；
- train/validation/test 视频路径交集：0；
- 派生报告 SHA-256：`8e8a4d6d1855182a683160738dfda0797e2fb4e0dc352a0bfb43fb264fb9be03`。

## 验证结果

| 候选 | Macro-F1 | bending P/R/F1 | falling Recall | 结论 |
|---|---:|---:|---:|---|
| 多尺度 + sqrt 采样/损失 | 59.24% | 21.52% / 65.38% / 32.38% | 64.38% | 拒绝 |
| 多尺度 + 强 bending 权重 | 58.37% | 16.03% / 80.77% / 26.75% | 66.88% | 拒绝 |
| 多尺度 + 温和权重 | 59.33% | 21.95% / 34.62% / 26.87% | 63.75% | 拒绝 |
| 双 stem + 时序扩充 | 60.45% | 20.73% / 65.38% / 31.48% | 66.88% | 拒绝 |
| 多尺度 + 时序扩充 | 61.19% | 23.08% / 34.62% / 27.69% | 68.75% | 拒绝 |
| 双 stem + 类别边界权重 | 59.38% | 15.52% / 34.62% / 21.43% | 80.00% | 拒绝 |
| 双 stem + 难负样本权重 | 60.15% | 25.00% / 42.31% / 31.43% | 65.63% | 拒绝 |

双 stem 时序候选的 validation 双视图结果为 Accuracy 67.27%、Macro-F1 61.88%、
`bending` Precision/Recall/F1 20.48%/65.38%/31.19%、`falling` Recall 67.50%。
双视图保住了 bending Recall，但没有解决误报。

## 工程改动

- `training.expand_bending_training`：生成仅训练集时序派生数据和审计报告；
- `--selection-bending-f1-weight`：允许选模分数关注 bending F1，默认 0；
- `--augmentation-profile pose-preserving`：固定整帧 resize 后做轻量姿态保持增强；
- `--class-weight-multipliers`：可选逐类损失倍率，默认不启用；
- `--bending-hard-negative-weight`：可选 bending 难负样本倍率，默认 1；
- 上述参数均默认兼容旧训练配置，实验 checkpoint 只保存在 `runtime/`。

机器可读汇总见
[`evidence/accuracy/bending_temporal_training_20260730.json`](../../evidence/accuracy/bending_temporal_training_20260730.json)。

## 后续门禁顺序

下一轮应先补齐经过复核的人体 ROI 或更多独立 bending 数据。只有 validation 同时
接近 Macro-F1 70%、bending Recall 60%、bending F1 50% 和 falling Recall 80%，
才允许运行一次固定 test。FP32 通过后再进行厂商 PTQ/QAT 和纯 NPU 算子分配验收。
