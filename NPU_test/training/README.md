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

## 2. 安装训练依赖

在 `NPU_test` 目录执行：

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

这些数量只描述旧报告对应的数据，不代表本轮复测已重建完成。本轮实际样本数
必须以新生成的 `data/omnifall/preparation_report.json` 为准。

官方归档下载完成后执行：

```powershell
python -m training.prepare_omnifall `
  --root data/omnifall `
  --archive <omnifall-synthetic_av1.tar 的完整路径> `
  --train-per-class 800 `
  --val-per-class 160 `
  --test-per-class 160 `
  --seed 42
```

工具默认要求官方归档恰好为 9,716,480,000 字节，并在抽帧前检查 tar
结构、计算 archive SHA-256、验证 train/val/test 视频互斥。清单行使用稳定
排序；任一视频缺失或抽帧失败都会阻止写入正式清单。输出报告同时记录
archive、metadata 和三个 manifest 的大小与 SHA-256。

`--allow-frame-failures` 只允许用于排查坏视频，不得用于正式复测。
`--expected-archive-bytes 0` 只允许用于明确接受重新打包归档的非官方实验。

当前数据准备流程使用完整视频帧，而应用运行时会裁剪人体 ROI。该训练—部署
分布差异是已知问题，后续必须统一 ROI 后重新训练和评测。完整证据要求见
`../docs/18_OF-Syn可复现准备规范.md`。

## 4. 模型训练

```powershell
python -m training.train_classifier `
  --output models/fall_mobilenetv3_small_v1 `
  --batch-size 128 `
  --workers 8
```

当 CUDA 可用时，训练脚本会使用 NVIDIA GPU。训练结束后保存模型权重、训练日志和测试报告。

现有测试报告：

```text
models/fall_mobilenetv3_small_v1/test_report.json
```

报告中的 Accuracy 和 F1 是单帧分类指标，不能替代视频事件级 Precision、Recall、FA/h 和报警延迟。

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

详细步骤见 `../NPU多平台测试.md`。

## 7. 已知限制

- 训练数据目前以合成数据为主；
- 训练使用全帧，部署复核使用人体 ROI；
- `falling` 类合并了跌倒过程和跌倒后状态；
- 模型是单帧分类器，不能直接理解动作阶段；
- 尚无真实红外独立测试结果；
- 尚无目标 NPU 板端性能和内存证据。

这些限制应作为下一阶段的数据、时序模型和端侧验证任务，不得在竞赛文档中写成已解决问题。

## 8. 生成基线摘要

执行：

```powershell
python -m training.report_baseline
python -m training.report_baseline --check
```

第一条命令根据模型、`test_report.json` 和 `export_report.json` 生成 `docs/08_基线指标摘要.md`；第二条命令用于检查文档是否因模型或报告更新而过期。

## 9. 生成统一人体 ROI 数据

官方 OF-Syn metadata 只有时间片段标签，没有人体空间坐标。先保存审计证据：

```powershell
python -m training.omnifall_bbox_manifest audit `
  --root data/omnifall `
  --output evidence/bbox/omnifall_bbox_readiness.json
```

完整帧清单生成后，使用固定版本的人体检测器输出像素级 `pixel_xyxy` 清单，
再转换成可追溯的归一化 bbox：

```powershell
python -m training.omnifall_bbox_manifest convert `
  --data-root data/omnifall `
  --detector-manifest data/omnifall/person_detections.csv `
  --output data/omnifall/person_boxes.csv `
  --min-confidence 0.35
```

这些框属于 `detector-derived bbox`，不是 OmniFall ground truth。转换报告
必须保留检测器版本、模型 SHA-256、源清单哈希和覆盖率。

随后执行：

```powershell
python -m training.prepare_roi_dataset `
  --data-root data/omnifall `
  --bbox-manifest data/omnifall/person_boxes.csv `
  --output-root data/omnifall_roi
```

转换器调用与应用运行时相同的 `fallguard-roi-v1` 裁剪规则。详细格式和验收要求见 `../docs/10_ROI数据对齐规范.md`。
官方标注缺口、检测输出格式和人工抽查要求见
`../docs/19_OmniFall人体框标注缺口与格式契约.md`。
