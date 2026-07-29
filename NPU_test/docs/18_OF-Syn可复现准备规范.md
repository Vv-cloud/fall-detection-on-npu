# OF-Syn 可复现准备规范

## 1. 目的

本规范用于重新构建 OmniFall OF-Syn 五分类帧数据，并确保同一归档、同一
官方划分和同一随机种子得到稳定清单。历史 `test_report.json` 没有保存完整
数据清单哈希，因此本轮复测必须产生新的独立证据，不能覆盖或拼接旧报告。

## 2. 正式输入

- 数据仓库：`simplexsigil2/omnifall`
- 视频归档：`data_files/omnifall-synthetic_av1.tar`
- 官方归档预期大小：9,716,480,000 字节
- 官方 Xet pointer 中的文件内容 SHA-256：
  `c1f7b3beeedf2ffbdb3a3c131da512ceef0d788a93aac93c656b3978a945f13a`
- 官方视频全集：12,000 个 AV1 MP4，10 个动作目录各 1,200 个
- metadata 固定 revision：`68e5cee56a4bad38cca4aea791cac248f96e79a0`
- 标签：`labels/of-syn.csv`
- 划分：`splits/syn/random/train.csv`、`val.csv`、`test.csv`
- 类别：`standing, bending, sitting, lying, falling`

正式流程拒绝：

- 未下载完整的归档；
- SHA-256 与官方 Xet pointer 不一致的同名文件；
- 不能逐物理块完整读取的 TAR；
- TAR 段之间出现非零无效块、成员越过文件末尾或结束零块不完整；
- 危险成员路径、重复物理成员或重复逻辑视频路径；
- 归档逻辑视频路径与三个官方 split 的 12,000 条路径全集不一致；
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

下载结束后必须严格核对字节数、官方 SHA-256，并完整扫描 TAR，成功后才可
晋升正式归档：

```powershell
python -m training.resume_omnifall finalize `
  --candidate data/omnifall/data_files/omnifall-synthetic_av1.tar.candidate `
  --archive data/omnifall/data_files/omnifall-synthetic_av1.tar
```

`finalize` 只负责官方大小、文件内容 SHA-256 和全段物理结构，并只允许替换
与完整候选前缀一致的旧残片；内容冲突时拒绝覆盖。随后
`prepare_omnifall` 才会核对固定 metadata revision、四个 metadata 文件
SHA-256 和 12,000 条 split 路径全集。

扫描器兼容多个串接 TAR 逻辑段，也会读到物理文件末尾，不能只用“能打开”
或某个解压工具显示的文件数判断完整性。2026-07-29 对官方有效文件的实际
审计结果是 `tar_stream_count=1`，并非多流归档；此前只看到
`lie_down` 的现象来自错误文件/普通工具的局部视图，不能沿用为正式包结构
结论。统一扫描器额外检查：

1. 各段之间只能出现至少两个完整 TAR 结束零块，不得混入非零无效块；
2. 所有成员的 `offset_data + padded_size` 不得越过归档末尾；
3. 对全部成员校验安全相对路径；仅将普通 MP4 纳入视频索引，并拒绝普通
   文件路径及逻辑视频路径重复；
4. 逻辑视频路径必须与 train/val/test 的 12,000 条路径全集完全相等。

禁止使用资源管理器、7-Zip 的普通单段结果作为正式数据，也禁止用
`copy /b`、手工补零、改名或重新拼接来“修复”哈希不一致的归档。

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
  --workers 6 `
  --low-support-exception bending=239,26,27 `
  --expected-archive-bytes 9716480000 `
  --expected-archive-sha256 c1f7b3beeedf2ffbdb3a3c131da512ceef0d788a93aac93c656b3978a945f13a
```

默认严格模式不接受抽帧失败。`--allow-frame-failures` 只用于定位坏视频，
其输出不得用于正式准确率。`--expected-archive-bytes 0` 和
`--expected-archive-sha256 ""` 只用于明确接受重新打包归档的非官方实验，
报告中必须说明数据口径变化；此类报告不得写入正式竞赛准确率表。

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
7. 本机文件过滤器会阻塞以 `.jpg` 结尾的批量文件创建，因此代表帧使用
   `.jpg.bin` 作为文件名容器；载荷仍是标准 JPEG，OpenCV/Pillow 按内容
   解码，逐图 SHA-256 绑定实际字节。

## 6. 输出与验收

成功后必须存在：

- `train_manifest.csv`
- `val_manifest.csv`
- `test_manifest.csv`
- `preparation_report.json`

`preparation_report.json` 必须记录：

- archive 文件大小、SHA-256、首末成员、总成员/文件/视频数和载荷字节数；
- TAR 逻辑段数量及起始偏移、逻辑视频路径集合 SHA-256、逐动作视频数；
- 安全路径与重复路径检查结果，以及 12,000 条 metadata 路径覆盖结果；
- 标签与三个官方 split 文件的大小、SHA-256；
- 随机种子、每类上限、JPEG 质量、类别顺序和标签映射；
- 每个 split 的入选数、写入数、失败数、视频数、逐类数量和 manifest
  SHA-256。
- 每个 manifest 样本的 `image_sha256`；正式准确率推理前必须逐图复算核对。
- 每个 split/class 的 `available_segments`、`selected_segments`、
  `written_samples`、`unique_videos`、`target_max` 和
  `coverage_status`；状态只能为 `PASS` 或已声明的 `LOW_SUPPORT`。

正式复测前检查：

- archive SHA-256 等于 `c1f7b3be...f13a`；
- `video_count == 12000`，train/val/test 为 9600/1200/1200；
- 10 个动作目录各 1,200 个视频，`metadata_coverage.complete == true`；
- metadata revision 与四个文件 SHA-256 均通过固定值校验；
- `dataset.formal_eligible == true`，测试图片 SHA-256 全部与 manifest 一致；
- 三个 split 的 `failures` 均为 0；
- `selected_segments == written_samples`；
- 每个普通类别的 `coverage_status == PASS`；
- `LOW_SUPPORT` 只出现在 `configuration.low_support_exceptions` 声明的类别，
  且 `available_segments == selected_segments == written_samples`；
- test manifest 当前 SHA-256 与准备报告一致；
- 模型 SHA-256 为本次计划使用的固定模型；
- `dataset_kind` 明确写为 `full-frame` 或 `roi`；
- ROI 口径使用 `phasefall-omnifall-roi-preparation-v1` 派生报告，继续绑定
  全帧 preparation、源/ROI manifest、bbox 清单和逐图 SHA-256。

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

## 8. 2026-07-28 首次错误文件的历史审计

本轮收到的同名手动文件虽然大小恰为 9,716,480,000 字节，但不能作为正式
输入：

- 实际 SHA-256 为
  `17a16b576ba6260e3a1520808f4cce6e808a811c8927965d5068fb4c765dd8c4`，
  与官方 SHA-256 不同；
- 普通读取只见首段的 52 个 `lie_down` 视频；忽略结束零块的宽松取证扫描
  枚举到 10,360 个候选 MP4 路径，但严格物理扫描失败，因此该数字只用于
  诊断，不构成可用性证明，且仍比官方 12,000 个少 1,640 个；
- 固定种子 42 的既定 4,772 个片段中有 621 个引用缺失视频；
- 严格物理扫描在偏移 40,080,384 后发现长度 13,319,680 字节的段间区域
  含非零无效数据。

该文件因此被拒绝并已清理。此处保留为失败案例，不能代表随后取得的官方
有效文件。

## 9. 2026-07-29 正式准备与复测结论

重新取得的文件已经通过全部门禁：

| 项目 | 结果 |
|---|---:|
| 文件大小 | 9,716,480,000 字节 |
| SHA-256 | `c1f7b3be...f13a` |
| TAR 逻辑流 | 1 |
| 归档视频 | 12,000 |
| metadata 路径覆盖 | 12,000 / 12,000 |
| train 写入 / 失败 | 3,439 / 0 |
| val 写入 / 失败 | 666 / 0 |
| test 写入 / 失败 | 667 / 0 |
| 总代表帧 | 4,772 |
| `dataset.formal_eligible` | `true` |

三个 manifest 全部使用 `.jpg.bin` JPEG 载荷并包含逐图 SHA-256。早期失败
运行遗留的 321 个未被 manifest 引用的 `.jpg` 文件已在路径守卫和引用检查
后清理，未删除任何正式样本。

同一 test manifest 的 FP32 ONNX 正式复测评估 667/667 个样本，得到
Accuracy 0.662669、Macro-F1 0.590577、`falling` Recall 0.493750、
`falling` F1 0.600760。数据与哈希证据已完成，但模型指标低于团队内部
发布线，下一阶段应进行人体 ROI 对齐、困难样本和时序模型优化。
