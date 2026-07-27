# OF-Syn 可复现准备规范

## 1. 目的

本规范用于重新构建 OmniFall OF-Syn 五分类帧数据，并确保同一归档、同一
官方划分和同一随机种子得到稳定清单。历史 `test_report.json` 没有保存完整
数据清单哈希，因此本轮复测必须产生新的独立证据，不能覆盖或拼接旧报告。

## 2. 正式输入

- 数据仓库：`simplexsigil2/omnifall`
- 视频归档：`data_files/omnifall-synthetic_av1.tar`
- 官方归档预期大小：9,716,480,000 字节
- 标签：`labels/of-syn.csv`
- 划分：`splits/syn/random/train.csv`、`val.csv`、`test.csv`
- 类别：`standing, bending, sitting, lying, falling`

正式流程拒绝：

- 未下载完整的归档；
- 不能读取的 tar；
- train/val/test 出现同一源视频；
- 入选视频不在归档中；
- 任一代表帧解码或写入失败；
- 模型、manifest 或 metadata 哈希缺失。

## 3. 归档安全恢复

不要把大文件恢复点放在可能被系统清理的临时目录，也不要手工覆盖内容不一致
的残片。先显式审计候选并复制到项目已忽略的持久路径：

```powershell
python -m training.resume_omnifall audit `
  --candidate <候选残片1> `
  --candidate <候选残片2>

python -m training.resume_omnifall prepare `
  --candidate <候选残片1> `
  --candidate <候选残片2> `
  --destination data/omnifall/data_files/omnifall-synthetic_av1.tar.candidate
```

`audit` 会逐字节验证小文件是否为最大候选的前缀；任一残片冲突、为空或超过
9,716,480,000 字节都会失败。`prepare` 使用临时文件、SHA-256 和原子替换，
不会静默覆盖内容不同的持久候选。

默认 `resume` 只打印 curl 参数数组，不访问网络；确认目标后才显式执行：

```powershell
python -m training.resume_omnifall resume `
  --candidate data/omnifall/data_files/omnifall-synthetic_av1.tar.candidate

python -m training.resume_omnifall resume `
  --candidate data/omnifall/data_files/omnifall-synthetic_av1.tar.candidate `
  --execute
```

下载结束后必须严格核对字节数并完整扫描 tar，成功后才可晋升正式归档：

```powershell
python -m training.resume_omnifall finalize `
  --candidate data/omnifall/data_files/omnifall-synthetic_av1.tar.candidate `
  --archive data/omnifall/data_files/omnifall-synthetic_av1.tar
```

`finalize` 只允许替换与完整候选前缀一致的旧残片；内容冲突时拒绝覆盖。

## 4. 固定准备命令

在 `NPU_test` 目录执行：

```powershell
python -m training.prepare_omnifall `
  --root data/omnifall `
  --archive <完整归档路径> `
  --train-per-class 800 `
  --val-per-class 160 `
  --test-per-class 160 `
  --seed 42 `
  --jpeg-quality 90 `
  --workers 6
```

默认严格模式不接受抽帧失败。`--allow-frame-failures` 只用于定位坏视频，
其输出不得用于正式准确率。`--expected-archive-bytes 0` 只用于明确接受
重新打包归档的非官方实验，报告中必须说明数据口径变化。

`--train-per-class`、`--val-per-class`、`--test-per-class` 同时也是覆盖
门禁目标，不再只是静默截断上限。任一普通类别可用片段少于目标时，准备程序
必须在扫描大归档和抽帧前失败。OF-Syn 官方标签过滤小于 0.12 秒的片段后，
`bending` 的 train/val/test 可用量为 239/26/27，因此默认采用可审计例外：

```text
bending=239,26,27
```

该例外只允许将真实片段全量选入，并在报告中标记 `LOW_SUPPORT`；不得重复采样
伪造独立样本。如果元数据得到的实际数量与声明不一致，流程仍会失败。数据口径
经人工核验后需要替换或增加例外时，应显式传入，例如：

```powershell
--low-support-exception bending=239,26,27
```

一旦传入任意 `--low-support-exception`，显式列表将完全替代默认例外，且每个
例外都必须依次给出 train、val、test 三个正整数。

## 5. 可复现性规则

1. 每类候选片段先按视频路径、起止时间和源标签排序，再使用固定种子打乱。
2. train、val、test 沿用官方源视频划分，并在选样前验证三者互斥。
3. 并发抽帧只影响执行速度；最终清单按图片、视频、时间戳和源标签稳定排序。
4. 代表帧时间由固定规则计算：动态动作取片段 60%，静态动作取片段中点。
5. 准备报告不写本机时间戳，避免相同输入产生无意义的文件差异。
6. 抽样不放回；`LOW_SUPPORT` 类别选择全部真实可用片段，不生成重复行。

## 6. 输出与验收

成功后必须存在：

- `train_manifest.csv`
- `val_manifest.csv`
- `test_manifest.csv`
- `preparation_report.json`

`preparation_report.json` 必须记录：

- archive 文件大小、SHA-256 和首个 tar 成员；
- 标签与三个官方 split 文件的大小、SHA-256；
- 随机种子、每类上限、JPEG 质量、类别顺序和标签映射；
- 每个 split 的入选数、写入数、失败数、视频数、逐类数量和 manifest
  SHA-256。
- 每个 split/class 的 `available_segments`、`selected_segments`、
  `written_samples`、`unique_videos`、`target_max` 和
  `coverage_status`；状态只能为 `PASS` 或已声明的 `LOW_SUPPORT`。

正式复测前检查：

- 三个 split 的 `failures` 均为 0；
- `selected_segments == written_samples`；
- 每个普通类别的 `coverage_status == PASS`；
- `LOW_SUPPORT` 只出现在 `configuration.low_support_exceptions` 声明的类别，
  且 `available_segments == selected_segments == written_samples`；
- test manifest 当前 SHA-256 与准备报告一致；
- 模型 SHA-256 为本次计划使用的固定模型；
- `dataset_kind` 明确写为 `full-frame` 或 `roi`。

## 7. 五分类复测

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

报告必须单独呈现 Accuracy、Macro-F1、混淆矩阵、逐类 Precision/Recall/F1，
并同时给出 Accuracy 与逐类 Precision/Recall 的 95% Wilson 置信区间。
`LOW_SUPPORT` 类别必须连同实际 support 和宽置信区间展示，不得重复采样后
宣称达到独立样本下限。只有在同一 test manifest 上，full-frame、统一 ROI
和短时序方案才允许直接对比。
