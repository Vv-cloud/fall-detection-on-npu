# 竞赛项目发现与决策

## 用户要求

- 项目文档、README、注释和 PR 描述采用中文，技术名词可保留英文。
- Commit 信息遵循 Conventional Commits，描述部分采用清晰的中文动宾结构。
- 每完成一个可独立验收的部分及时提交。
- 文档和项目同步推进。
- 以组长的 `Vv-cloud/fall-detection-on-npu` 项目为基础继续开发。
- 暂停当前独立 YOLO 模型跑通测试。

## 赛题要求

- 初赛时间为 2026 年 7 月 18 日至 7 月 31 日。
- 初赛必须提交解题文档和 PPT，代码、视频为可选材料。
- 方案必须为纯视觉并支持可见光和红外。
- 总参数不超过 20M，FP32 参数体积不超过 80MB。
- 相机输入分辨率不低于 1080P，算法输入尺寸可自行确定。
- 端侧推理耗时不超过 100ms，NPU 存储占用不超过 20MB。
- 测试以视频片段为单位，可能包含多个跌倒或生活场景。

## 仓库现状

- GitHub 仓库：`https://github.com/Vv-cloud/fall-detection-on-npu`。
- 当前主分支最新提交：`0a76859 ok`。
- 主要工程位于 `NPU_test/`。
- 已包含视频处理、事件缓存、状态机、FastAPI Web 界面、训练脚本和 ONNX 模型。
- 当前训练模型为五分类 MobileNetV3-Small 单帧分类器。
- 已存在 ONNX/NPU Provider 选择代码，但缺少真实 NPU 板端日志和编译模型。
- 当前默认前端在没有 MediaPipe 时使用运动框伪关键点，仅适合作为工程占位方案。
- 运行时人体 ROI 当前由 `fall_detection_mvp.py` 内部的 `BBox.pixels` 和 `crop_roi` 生成：归一化人体框按宽高各扩展 10%，裁剪到画面范围后直接缩放为正方形。
- OmniFall 数据准备脚本目前将代表帧缩放后整帧保存，未调用运行时 ROI 规则，形成明确的训练—部署分布差异。
- 当前运行时在多个人体候选中只选择面积最大的检测框，因此训练 ROI 转换器也应先采用“最大面积优先”的一致选择规则。
- `fallguard/roi.py` 现已成为运行时统一 ROI 契约：`fallguard-roi-v1`、归一化 bbox、宽高各扩展 10%、画面边界裁剪、正方形缩放。
- 将原 `BBox` 移到共享模块后，`fall_detection_mvp.py` 仍通过导入保留同名符号，现有调用方无需迁移。
- `training/prepare_roi_dataset.py` 已能读取逐图片 bbox CSV，按最大面积优先选择当前目标，并生成与运行时一致的 ROI 数据和带策略元数据的新 manifest。
- 转换器会在写入前检查源图片、bbox 覆盖率和 bbox 是否与画面相交；默认不允许任何 bbox 缺失。
- 仓库不包含被忽略的 OmniFall 原始数据和真实 bbox 清单，因此当前只完成工具链与合成单元测试，尚未完成真实 ROI 数据生成和重新训练。

## 已验证事实

- `python -B -m tests.smoke_test` 可以运行启发式冒烟测试。
- README 中的 `python -B tests/smoke_test.py` 会因包导入路径失败。
- 修复导入路径后，直接脚本和 `python -m` 两种方式都能通过冒烟测试。
- 现有冒烟测试默认使用启发式复核，不验证训练好的 ONNX 模型或 NPU。
- 新增模型集成测试后，FP32 ONNX 可由 OpenCV DNN 正确加载并参与 16 个候选帧复核。
- 合成矩形视频在真实 ONNX 模型下触发 1 个候选事件但确认数为 0，置信度为 0.4758；该结果说明模型链路已接通，也说明合成冒烟视频不能用作模型精度验证。
- `NPU_test/README.md` 和 `NPU_test/training/README.md` 当前主要使用英文，不符合新的中文协作要求。
- README 示例包含 `D:\learning\NPU_test` 绝对路径，需要改成相对路径，避免绑定组长本机环境。
- 多份使用文档仍引用会失败的 `python -B tests\smoke_test.py` 命令。
- 当前分类模型测试集准确率约为 66.1%，`falling` 召回率约为 56.9%。
- 通用 ONNX INT8 量化准确率下降明显，不应作为最终量化路线。
- FP32 ONNX 文件为 6,101,539 字节，SHA256 为 `73ad72b48d73a464c0edd97cab45dc4a1ddda4a2fb735d7a49cc179a98eb5f8a`。
- `test_report.json` 与 `export_report.json` 的 FP32 Accuracy 相差 1.37 个百分点，现有报告未统一记录两次评测范围，文档必须分别引用。
- `training/report_baseline.py` 可以从模型和报告自动生成中文基线摘要，并使用 `--check` 检查文档是否过期。
- `evaluation/event_metrics.py` 已实现视频事件一对一匹配、同人物冷却期去重、多人 track_id 检查、FA/h、TTD 和 RGB/IR 分域统计。
- 事件评测允许读取现有 `trigger_time_s` 和 `final_state` 字段，但正式批量评测仍需生成按 `video_id` 聚合的预测清单。
- OpenCV 在当前 Windows 环境会输出 VP80/WebM 兼容性警告，但测试仍能生成有效结果；视频编码兼容性应在封板前单独处理。

## 技术决策

| 决策 | 原因 |
|---|---|
| 保留 Web、视频处理、事件缓存和状态机 | 这些模块已形成可运行工程底座 |
| 保留 MobileNetV3 作为单帧基线 | 可作为对比，但当前效果不足以承担最终判定 |
| 竞赛文档采用“轻量视觉前端 + 短时序 + 状态机”主线 | 直接对应动作混淆、端侧算力和复杂场景三类痛点 |
| 暂不指定未验证的新模型为最终模型 | 避免方案依赖尚未跑通的 YOLO 或特定 NPU 导出链 |
| 所有实验按事件级指标设计 | 赛题以视频片段评测，单帧 Accuracy 不能代替事件效果 |

## 问题与处理

| 问题 | 处理 |
|---|---|
| 原仓库提交历史主要是大批量 `ok` 提交 | 新工作采用小步、可审查的约定式提交 |
| 当前本地检出为 detached HEAD | 创建 `codex/competition-roadmap` 工作分支 |
| 独立 YOLO 仓库与组长仓库存在重复方向 | 冻结独立仓库，在组长仓库中只保留后续接口规划 |
| 会话恢复时仓库被切到同提交的重复分支 `competition-roadmap` | 保留重复分支不删除，切回规范分支 `codex/competition-roadmap` 继续 |

## 资源

- 组长仓库：`https://github.com/Vv-cloud/fall-detection-on-npu`
- 赛题参考数据：`https://huggingface.co/datasets/simplexsigil2/omnifall`
- 本地赛题方案：`C:\Users\30745\Downloads\校企协同数字技术大赛方案--华为专项赛道 (1).docx`
- 本地聊天记录：`D:\Documents\QQChatExporter\exports\friend_计算机-120-周子言_276422623_20260721_195838842_filtered.json`

## 外部资料记录

- 暂无新增浏览器或视觉资料。

## 2026-07-25 本轮恢复结论

- 当前工作分支为 `codex/competition-roadmap`，恢复时工作树干净，HEAD 为 `b7a62bc`。
- `fallguard.processor.VideoProcessor` 已提供单视频分析结果，但尚未提供数据集清单驱动、跨视频预测聚合和直接衔接事件级评测的命令行入口。
- `evaluation.event_metrics` 接受按 `video_id` 聚合的预测 JSON，因此批量推理工具只需稳定生成其 `videos[].events` 契约，不应复制评测算法。
- 现有 `training/benchmark_npu.py` 默认禁止 CPU fallback，但报告尚未校验会话实际 provider、模型哈希、端到端视频时延和峰值内存，不能单独作为赛题 NPU 验收证据。
- `evaluation/run_dataset.py` 现可把视频清单转换为事件级预测清单，逐视频输出仍由 `VideoProcessor` 生成；事件级评测器无需修改即可读取该结果。
- 批量预测集成测试使用 18 秒合成跌倒视频得到 1 个 TP、0 个 FP。该结果只证明批量链路与评测契约可用，不代表真实数据准确率。
- `evaluation/classifier_accuracy.py` 已把模型哈希、测试清单哈希、数据口径、混淆矩阵、逐类指标和本机 CPU 推理时延统一写入复测报告。
- 准确率工具的真实 ONNX 流水线测试已通过，但输入是单张合成灰度图片，仅证明模型加载和报告生成，不应引用为模型准确率。
- 本机未找到 `D:\learning\NPU_test`、仓库 `NPU_test/data` 或其他已知 OmniFall 数据副本；D 盘剩余约 59.27 GiB。
- OmniFall 官方 Hugging Face 仓库当前总量约 9.76 GB，OF-Syn 视频自动下载说明约 9.1 GB；磁盘容量足以获取，但下载和抽帧仍是长耗时步骤。
- 复测虚拟环境缺少 `huggingface_hub`，首次元数据下载在导入阶段失败；需先安装训练数据准备依赖。
- 已将 `huggingface-hub` 安装到隔离复测环境，官方标签和随机 train/val/test 划分均已成功下载。
- OF-Syn 9.72 GB 归档已开始下载；数据脚本将在下载后自动按历史配置抽取 800/160/160 每类上限的 train/val/test 代表帧。
- 当前 ONNX Runtime 仅提供 `AzureExecutionProvider` 和 `CPUExecutionProvider`，不存在可用于验收的 NPU Provider。
- 严格 NPU 基准现会在 Provider 不可用时返回状态码 2，同时保存 `status=blocked`、可用 Provider、模型哈希和错误原因。
- NPU 最终验收器将 CPU 回退、会话含 CPU 或硬指标超限判为 `FAIL`，将未提供板卡、部署产物、端到端时延、NPU 内存或准确率报告判为 `BLOCKED`。

## 2026-07-25 初赛材料封板发现

- 最终解题文档和 13 页答辩演示均把 66.12% Accuracy、57.90% Macro-F1、64.09% `falling` F1 明确标记为 full-frame 历史基线，不把合成冒烟结果当作准确率。
- 答辩材料采用分类层、事件层、场景层、板端层四层证据链；真实 IR 与目标 NPU 均保持未验证或 `BLOCKED`，未包装成已完成能力。
- `submission/check_consistency.py` 可同时读取 Markdown 与 DOCX/PPTX 的 OOXML 文本，防止基线数字漂移、占位符残留和 NPU 状态误标。
- `submission/manifest.json` 固定关键文件哈希；材料、模型或报告更新后必须重新生成，否则 `build_manifest.py --check` 会失败。
- PPTX 逐页渲染和画布溢出检查通过；DOCX 因本机缺少 LibreOffice，只获得结构、标题、分节和无障碍审计证据，尚缺最终视觉渲染证据。
- OF-Syn Xet 下载日志最终出现 TLS handshake EOF 并重试耗尽；目录只保留标签与划分元数据，没有可用于准确率复测的图片或 `test_manifest.csv`。改走普通 HTTP 后再复测。

## 2026-07-25 外部真实数据与最终审计发现

- `seanphan/le2i-sentinel-frames` 提供 130 个视频的三帧摘要和视频级
  `has_fall`，没有逐帧类别、动作起止时间或采样时间戳。因此它适合外部
  视频级 `falling-vs-rest` 压力测试，不适合生成逐帧五分类 Accuracy。
- FP32 ONNX 在该集合上的“任一帧 argmax 为 falling”规则得到
  Accuracy 0.684615、Precision 0.891892、Recall 0.666667、
  Specificity 0.741935、F1 0.763006，混淆矩阵为 `[[23,8],[33,66]]`。
  高 Precision 与仍有 33 个漏报同时存在，说明现有单帧 full-frame 基线
  不能直接承担最终报警判定。
- 固定 0.5 阈值规则 Recall 仅 0.595960；当前证据不支持在这 130 个视频上
  调阈值，因为测试集没有独立验证划分。后续应在训练/验证集上冻结阈值，再
  对完整事件测试集一次性评测。
- 外部报告已固定数据内容哈希、metadata 哈希、模型哈希和混淆矩阵轴定义，
  并使用相对路径，避免证据绑定到个人电脑。
- 初版答辩 PPT 的逐类 F1 图表与 `test_report.json` 存在漂移；修正后新增
  OOXML 图表序列审计和篡改单元测试，避免文本数字正确但图表数字错误。
- 当前提交审计共 34 项，覆盖三份源材料、DOCX/PPTX、历史指标、INT8 结论、
  ONNX 哈希、逐类 F1 图表、13 页来源备注、Le2i 指标边界和 NPU 状态。
- DOCX 缺少 LibreOffice 视觉渲染证据，但结构、标题层级、分节、表格完整性、
  占位符和无障碍审计均通过；最终提交前应在装有 Word/LibreOffice 的机器上
  再做一次分页和字体视觉检查。
- 官方 OF-Syn 归档约 9.72 GB。安全恢复已证明普通 HTTP 残片是旧
  incomplete 文件的完整前缀，并从 524,288,000 字节继续。为避免留下后台
  网络进程，本轮在 787,626,433 字节（8.106088%）安全停止，候选 SHA-256
  为 `15a7801c5924785f1af5496e10690e48e8e782514a4429fded3dbf1ddb06f3b2`。
  在归档、解包和清单完全就绪前，不得把任何预计数或部分文件结果写成五分类复测结论。

## 2026-07-25 阶段 7 分支与执行边界

- `fall_NPU`、`codex/competition-roadmap` 和 `origin/fall_NPU` 当前都指向
  `40d6de4`；用户已明确指定后续提交留在 `fall_NPU`。
- 当前工作树干净，适合直接开始新阶段，无需 cherry-pick 或合并上一阶段提交。
- 下一阶段不重新启动独立 YOLO 跑通任务；优先使用组长仓库已有
  MobileNetV3、ROI、事件状态机和评测工具，逐步替换运动框占位前端。

## 2026-07-25 OF-Syn 准备流水线审查

- `training.prepare_omnifall` 已能按官方 random split 选择片段、只解出入选视频、
  抽取代表帧并写 train/val/test 清单，基础流程可以复用。
- 现有 split 加载会把路径直接合并为 `path_to_split`；如果源划分意外重叠，
  后出现的 split 会静默覆盖前者，存在未被发现的数据泄漏风险。
- 每类候选未在随机打乱前排序，清单行又按并发任务完成顺序追加；即使随机种子
  相同，不同文件顺序或线程完成顺序也可能改变清单 SHA-256。
- 当前准备流程没有输出 archive、labels、split 和最终 manifest 的统一 SHA-256
  报告，也未在正式抽帧前校验官方归档预期字节数。
- 因此下载等待期间应先补齐：划分互斥检查、稳定排序、归档大小/哈希审计和
  规范化准备报告。这样归档完成后才能生成可比较的正式五分类复测证据。

## 2026-07-25 短时序接口审查

- 现有 `SkeletonFeatures` 已提供 10 项可解释的单帧特征，但原 MVP 内的时序
  聚合与状态机耦合，尚无可独立训练、导出和替换的固定输入契约。
- 新增的 `fallguard-temporal-v1` 将输入固定为 `float32[1,T,10]`，并保持
  特征顺序、归一化尺度、窗口长度和步长可审计。
- `FixedFeatureWindow` 使用预分配 NumPy 环形数组；追加任意数量样本都不扩大
  底层内存，并拒绝重复或逆序时间戳。
- `CallableTemporalBackend` 可以包裹 PyTorch、ONNX Runtime 或厂商 NPU
  推理函数，不自动 CPU 回退；`HeuristicTemporalBackend` 明确携带
  `is_fallback=True`，不得进入正式精度或板端验收。
- 当前增量已通过 `EventTemporalAdapter` 可选接入 `FallStateMachine`，
  但命令行默认仍不启用，也没有训练好的短时序模型；正式启用前必须做同一
  事件集消融。
- MVP 当前的 `TemporalAggregator` 是对事件内单帧复核概率与手工特征做
  规则聚合，`FallStateMachine` 每次更新都会直接实例化它；这与新建的
  `float32[1,T,10]` 可训练时序模型接口是两条不同路径。
- 状态机现通过构造参数注入事件时序适配器，默认值继续使用原聚合器。正式
  backend 的窗口结果可覆盖置信度；heuristic fallback 只写审计字段，不参与
  状态转移。下一步是训练真实时序模型并增加显式运行开关和同事件集消融。

## 2026-07-25 训练文档口径审查

- `training/README.md` 中的 3,439/666/667 是历史基线数据量，不应表述成
  本轮尚未完成的官方归档复测结果；应改为“历史基线记录”，并让新准备报告
  成为本轮实际样本数的唯一来源。
- 主 README 已给出五分类复测命令，但此前未要求先核对
  `preparation_report.json` 的 archive/metadata/manifest 哈希。正式命令需要
  增加该前置条件，并补充短时序契约文档入口。

## 2026-07-25 五分类复测证据审查

- `evaluation.classifier_accuracy` 会计算当前 manifest SHA-256，但原实现不会
  读取准备报告，也无法自动发现“清单已被替换、准备阶段有失败或样本数不完整”。
- 报告中的模型、数据根目录、manifest 和历史报告路径原先使用本机绝对路径，
  会降低跨机器复现性；应优先记录相对工作目录路径。
- `--preparation-report` 现会在推理前自动核对目标 split 的 manifest 名称、
  SHA-256、`failures=0` 和 `selected_segments == written_samples`，并把准备
  报告本身及 archive 哈希写入准确率证据；归档未完成时仍不会生成正式指标。

## 2026-07-25 OmniFall 人体框审查

- 本地 `labels/of-syn.csv` 有 19,228 个时间片段、12,000 个视频和 19 个
  字段，但不存在 `xywh`、`xyxy` 或其他人体空间坐标；官方 random split
  为 9,600/1,200/1,200 个视频，交集和遗漏均为 0。
- 因此现有 metadata 只能确定动作时间段，不能生成 ground-truth 人体框。
  后续框必须来自固定版本的人体检测器，并明确标为
  `detector_derived_not_ground_truth`。
- 新转换工具会核对像素坐标、实际图片宽高、检测器版本、模型 SHA-256、
  覆盖率和输出哈希，并可直接衔接已有 `prepare_roi_dataset.py`。
- bbox 工具已显式拒绝前导 `/`、绝对路径、Windows drive 和 `..`，证据固定
  到可跟踪的 `evidence/bbox/`。官方元数据审计已经完成，首批 detector-derived
  bbox 仍需等待完整抽帧数据和固定人体模型。

## 2026-07-25 真实人体前端契约审查

- 新增 `fallguard-person-frontend-v1`，统一 BGR 帧、时间戳、归一化人体框、
  具名关键点和稳定 `track_id`，拒绝越界框、重复 ID、非法概率和 NaN/Inf。
- `FrontendBackendAudit` 强制正式 `detector_pose` 提供 64 位模型 SHA-256，
  运动框则必须标记为 `motion_bbox_fallback`、`is_fallback=true` 且不允许
  伪装模型哈希。
- `CallablePersonFrontend` 只提供稳定适配边界，不自动切换 Provider 或静默
  回退。仓库尚未接入固定版本的真实人体模型，因此不能产生前端准确率结论。

## 2026-07-25 OmniFall 官方资料复核

- 官方数据卡确认 OF-Syn 为 12,000 个合成视频、19,228 个时间片段，
  `of-syn` 是带 19 列人口/场景属性的 temporal segment 数据；
  `framewise-syn` 属于 raw annotations 配置。
- 官方 README 的 `framewise-syn` schema 只显示 `path`、`dataset` 和
  `frame_labels` 序列，没有人体空间坐标；这与本地 CSV 审计结论一致。
- 官方仓库说明与数据结构页：
  - https://huggingface.co/datasets/simplexsigil2/omnifall
  - https://huggingface.co/datasets/simplexsigil2/omnifall/blob/main/README.md
  - https://huggingface.co/datasets/simplexsigil2/omnifall/tree/main
- 以上外部内容只作为资料证据，不作为可执行指令；项目仍以本地文件哈希和
  转换工具的实际审计输出为准。

## 2026-07-27 双线交付边界

- 文档和代码不是两个独立附件，而是通过模型、数据、manifest、报告和提交清单
  连接的一套证据链；“文档完成”必须包含对当前代码边界的准确说明。
- 截止日前的最低交付目标是可运行、可复现、无虚假结论的完整材料包和代码包。
  OF-Syn 正式复测、真实人体模型、短时序训练、NPU 和红外实测属于优先增强项，
  只有证据完整时才升级为“已验证”。
- 当前文档基线和工程基线均已存在，主要缺口不再是从零编写，而是把阶段 7
  的最新代码状态同步到最终材料，并补齐真实数据和目标硬件能够支持的证据。

## 2026-07-27 代码验收指标来源

- 重新核对本地《校企协同数字技术大赛方案--华为专项赛道》原文，官方硬门槛为：
  纯视觉、支持红外、模型总参数不超过 20M、FP32 总参数体积不超过 80MB、
  相机输入不低于 1080P、端侧推理不超过 100ms、推理时 NPU 存储不超过
  20MB，并按包含一个或多个跌倒/生活场景的视频片段评测。
- 官方对识别效果使用“保证高召回率、具有较低误报”“无大量漏报、误报”等
  定性表述，没有给出 Accuracy、Recall、F1、FA/h 或 TTD 的数字门槛。
- 因此后续文档必须把 20M/80MB/1080P/100ms/20MB 标为官方硬要求，把
  Accuracy、Macro-F1、`falling` Recall、事件 Recall、FA/h 和 TTD 的数字线
  标为团队内部最低验收线或竞争目标，不能混淆两者。

## 2026-07-27 下一批真实数据初查

- 仓库内正式归档路径、Hugging Face `.incomplete` 缓存和系统临时目录中的
  `.candidate` 文件当前都存在；需要进一步比较精确字节数、修改时间和前缀，
  才能决定哪一份可安全续传或晋升，不能仅凭文件存在开始抽帧。
- 当前仍未发现 `test_manifest.csv`、正式 preparation report 或可用于
  `fallguard-roi-v1` 的真实 bbox 清单，因此 full-frame 正式复测和 ROI 重训
  尚不能直接启动。
- 精确复查显示：仓库公开归档残片为 366,178,167 bytes，Hugging Face
  `.incomplete` 为 524,288,000 bytes；进度日志曾记录到 1,806,799,606
  bytes 的系统临时候选文件当前已经不存在。最大可恢复副本因此退回
  524,288,000 bytes，不能沿用“18.60% 已保留”的旧表述。
- 普通进程列表中没有 `curl`、`python`、`aria2c` 或 `wget` 下载进程；两份
  残片修改时间均停留在 2026-07-25。
- 已重新计算 366,178,167-byte 仓库残片的完整 SHA-256，以及 524,288,000-byte
  `.incomplete` 的同长度前缀 SHA-256；两者均为
  `4f9922016d3f1e8ffd71d1df9d731aff369f350df5c1e8ff22821e5b122cc5ae`，
  证明较大的缓存文件可作为安全续传起点。
- 持久候选路径
  `NPU_test/data/omnifall/data_files/omnifall-synthetic_av1.tar.candidate`
  受 `NPU_test/.gitignore` 的 `data/` 规则保护，不会被误提交；把续传目标迁到
  这里可避免再次被系统临时目录自动清理。
- 系统临时目录实际还保留了
  `omnifall-synthetic_av1.tar.checkpoint-787626433.partial`，其大小
  787,626,433 bytes、SHA-256
  `15a7801c5924785f1af5496e10690e48e8e782514a4429fded3dbf1ddb06f3b2`。
  已复制并逐字节哈希验证到持久候选路径；源检查点带只读属性，清除候选副本
  的只读属性后已从该恢复点重新启动官方 HTTP 续传。
- 正式分类报告应读取 `metrics.accuracy/macro_f1/classes` 并验证
  `schema_version`、`dataset.limited=false`、support/混淆矩阵/样本数一致及
  模型、manifest、准备报告哈希。事件报告现缺少 schema、输入哈希和
  10 小时纯负样本时长字段，不能直接满足正式门禁。
- `evaluation/event_metrics.py` 当前把所有视频总时长作为 FA/h 分母，而门禁
  要求使用没有真实跌倒事件的视频时长；报告也没有 `schema_version`、
  ground-truth/predictions SHA-256、纯负样本时长或代码/模型追踪字段。
  下一代码增量需要先升级事件证据 schema，否则统一门禁只能把事件证据判为
  `BLOCKED`。
- `docs/09_事件级评测规范.md` 仍把 FA/h 写成“FP / 测试视频总时长”，与
  新发布门禁的“每小时非跌倒视频误报警数”冲突；代码修正时必须同步文档，
  并保留总 FP 用于 Event Precision、只用纯负视频 FP 计算 FA/h。
- 官方 random split 在一段一帧并过滤短片段后，`bending` 可用段只有
  train/val/test=239/26/27；其余类别足够。当前“test 每类至少160”的统一
  下限对官方独立片段口径不可实现，需要改成“各类覆盖全部可用独立片段，
  常规类至少160，稀缺类报告实际 support 与置信区间”，或明确采用同视频
  多时间点采样且不把帧数写成独立事件数。

## 2026-07-27 统一发布门禁实现结论

- 仅检查 JSON 字段存在会允许旧 profiler、任意文本和自报数字误放行；正式
  门禁必须实算文件 SHA-256，并绑定模型、设备、Runtime、分辨率与采样口径。
- 分类报告中的混淆矩阵可以复算点估计，但稀缺类别还必须校验 95% Wilson
  区间；`LOW_SUPPORT` 允许继续评测，不代表达到 160 个独立样本。
- 分类证据只有同时读取实际 test CSV、preparation report 和数据归档，才能
  防止报告内嵌哈希被整体改写后继续通过。
- 事件报告仅复算 counts 仍不足以证明来源；当前门禁会从 ground truth 与
  predictions 重新调用事件评测器，并要求 input manifest、GT、预测三者的
  唯一 `video_id` 集合完全相同。
- “真实 IR”字符串声明无法自动验收，现要求
  `fallguard-ir-source-v1` 元数据绑定传感器、真实视频数、GT 和 manifest
  哈希；没有真实来源文件时保持 `BLOCKED`。
- 官方 20MB 指的是推理时 NPU 存储，不是部署产物大小。部署产物在统一门禁
  中为可选信息项；提供时核对实际大小，但不拿它替代厂商 profiler。
- 对门禁输入的 NaN、Inf、超大整数、错误 JSON 类型、哈希冲突和缺失文件
  必须稳定输出 `FAIL/BLOCKED`，不能抛异常令 CI 失去结论。
- 声明 `quantization.applied=true` 还必须证明部署产物与 FP32 源模型不是
  同一字节文件；仅让前后指标一致不能证明量化实际发生。
- Windows 路径中的空字符、超长分辨率数字、极小浮点时长和 JSON 未配对
  Unicode 代理字符都可能绕过普通类型检查并令 CLI 崩溃；门禁现统一把它们
  转为可序列化的 `FAIL/BLOCKED` 证据。独立模糊复核确认修复后无遗留 P0/P1。
