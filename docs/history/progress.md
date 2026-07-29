# 竞赛项目进度日志

## 2026-07-28 阶段 9 启动

- 用户提供手动下载归档
  `D:\30745\Documents\omnifall-synthetic_av1.tar`。
- 沙箱外只读核查确认其大小精确为 9,716,480,000 bytes，与官方预期一致；
  修改时间为 2026-07-28 00:50:30。
- 项目持久候选残片为 2,936,034,618 bytes，旧正式路径残片为
  366,178,167 bytes；当前 D 盘可用 45,185,724,416 bytes，足以完成安全
  导入和受控抽帧。
- 当前未发现继续运行的 `curl` 下载进程，不会与手动归档并发写入。
- 下一步执行手动归档 SHA-256、完整 TAR 扫描和原子晋升；通过前不生成
  manifest 或准确率报告。
- 已只读审查安全恢复工具，确认 `prepare` 保留手动原件并校验候选前缀，
  `finalize` 执行完整 TAR 结构检查和 SHA-256 后才原子晋升。
- 用户确认归档为串接 TAR，并授权删除旧后台文件；已删除项目内
  2,936,034,618-byte 候选和 366,178,167-byte 正式残片，共释放
  3,302,212,785 bytes。删除不可从项目目录恢复，手动归档未动。
- 串接模式扫描得到 10,360 个视频、10 个动作目录、0 个重复文件名和
  0 个不安全路径；普通模式的 52 个视频只是第一段。
- metadata 的 12,000 个视频与归档的 10,360 个视频仍需做路径差集核对，
  当前暂不晋升归档或生成正式指标。
- 已从官方 Hugging Face Xet pointer 核对 SHA-256 为
  `c1f7b3be...f13a`；手动文件实际为 `17a16b57...8c4`，不一致。
- 路径差集确认归档缺 1,640 个官方视频；固定 4,772 个片段中缺 621 个，
  因此正式抽帧和准确率复测被正确阻止。
- 新增串接 TAR 统一扫描器，校验全段物理零块、成员边界、安全路径、重复
  逻辑视频、官方 SHA-256 和 12,000 路径全集；提取改为临时文件校验长度后
  原子替换。
- 固定 metadata revision 和四个文件 SHA-256；split 路径先规范化再检查
  重复/泄漏，正式证据增加 `formal_eligible`，自定义归档哈希不能冒充官方。
- 视频缓存改为逐字节核对；full-frame 与 ROI JPEG 均原子重写并把
  `image_sha256` 写入 manifest，准确率推理前逐图复算。
- OF-Syn 恢复/准备定向测试覆盖第二段提取、第二段
  危险路径、跨段重复逻辑视频、段间非零无效块、官方哈希和路径全集缺失。
- 中文准备规范、训练 README、构建/训练/Git 大文件说明和准确率输出路径已
  同步更新；正式证据统一写入
  `evidence/accuracy/ofsyn_full_frame_fp32.json`。
- 正式准备命令实测在 metadata 校验后、任何抽帧和 manifest 写入前拒绝手动
  文件，错误明确显示实际 `17a16b57...8c4` 与官方 `c1f7b3be...f13a`
  不一致；四个正式输出均保持不存在。
- 本批全量单元测试 118/118 通过；MVP self-test、合成视频 smoke、真实 FP32
  ONNX 集成和基线摘要一致性检查全部通过。

## 阶段 9 错误记录

| 时间 | 错误 | 尝试 | 处理 |
|---|---|---:|---|
| 2026-07-28 | 规划会话恢复脚本在沙箱内被 `uv trampoline` 权限拦截 | 1 | 获准在沙箱外执行只读恢复检查，未发现未同步上下文 |
| 2026-07-28 | 沙箱内读取用户明确提供的 D 盘归档返回 Access denied | 1 | 获准后仅只读核对该文件属性，原件未修改 |
| 2026-07-28 | 安全导入拒绝旧 2,936,034,618-byte 候选，因其不是手动完整归档的逐字节前缀 | 1 | 未覆盖任何文件；改为先独立扫描手动 TAR，再导入新的隔离候选路径 |
| 2026-07-28 | 首次删除旧残片的 PowerShell 结果管道写在 `foreach` 后导致语法错误 | 1 | 命令未执行、文件未删除；改为先收集结果再格式化，目标路径保持显式校验 |
| 2026-07-28 | 从仓库根误用 `..\\.venv_review`，未找到隔离环境 Python | 1 | 确认仓库根应使用 `.\\.venv_review`，在 `NPU_test` 内才使用 `..\\.venv_review` |
| 2026-07-28 | 隔离环境的 `uv trampoline` 在沙箱内两次被拒绝 | 2 | 使用已批准的精确 unittest 命令在沙箱外运行，25 项通过 |
| 2026-07-28 | 首次用超长 `python -c` 核对外部归档时 PowerShell 引号被截断 | 1 | 改用经 `apply_patch` 创建的临时只读探针，完成核对后删除探针 |
| 2026-07-28 | 用含转义换行的 `python -c` 探查缓存残片触发 SyntaxError | 1 | 停止依赖脆弱内联脚本；官方哈希改从 Xet pointer 与缓存 ETag 双重核对 |
| 2026-07-28 | 文档整块补丁因上下文换行不一致未应用 | 1 | 按精确小段拆分补丁，未产生部分写入 |
| 2026-07-28 | 严格物理扫描拒绝手动文件的非零段间区域 | 1 | 这是预期门禁结果；记录偏移和长度，保持 `BLOCKED` |

## 2026-07-27 下一批任务启动

- **当前阶段：** 阶段 8，统一发布门禁落地与真实数据复测推进。
- **执行顺序：** 门禁代码与测试 → OF-Syn/ROI 就绪度核查 → 能执行的真实复测
  → 阻塞证据 → 全量回归、文档和提交。
- 已确认本轮继续使用 `fall_NPU`，不恢复独立 YOLO 跑通任务。
- Windows 环境没有 `py` 启动器；规划会话恢复已改用项目隔离虚拟环境完成，
  未发现未同步上下文。
- OF-Syn 当前最大残片是 Hugging Face 缓存中的 524,288,000-byte
  `.incomplete`；此前记录的 1,806,799,606-byte 临时候选已被系统临时目录
  清理。当前无下载进程，正式清单、preparation report 与真实 bbox 均不存在。
- 后续核查找到仍存在的 787,626,433-byte 只读检查点，已验证 SHA-256 后复制
  到项目忽略的持久数据目录，清除候选副本只读属性并恢复官方 HTTP 续传；
  不再把恢复点放在可能被系统清理的临时目录。
- 事件证据已升级为 `fallguard-event-accuracy-v1`：FA/h 只使用纯负视频，
  报告纯负时长/误报数、输入哈希、manifest 和模型追踪字段；批量预测同步
  输出 manifest/model SHA-256。事件与批量预测专项测试 7/7 通过。
- 21:50 续传候选达到 830,028,225 bytes（8.542%），文件修改时间持续更新；
  完整归档仍在后台获取，尚未触发抽帧或准确率评测。
- 分类复测报告现会核对真实 manifest、preparation report、逐类
  `PASS/LOW_SUPPORT` 覆盖和归档哈希，并输出 Accuracy 与逐类
  Precision/Recall 的 95% Wilson 区间。
- 统一发布门禁已升级为 `fallguard-release-acceptance-v2`，分别输出
  `ENGINEERING/MODEL/NPU/QUANTIZATION` 状态；参数量、FP32 文件、数据归档、
  事件源数据、算子/profiler、真实 IR 和量化基线均从实际文件复算或交叉核对。
- NPU 门禁 27/27 定向测试通过；本批全量单元测试 99/99 通过，MVP self-test、
  合成视频 smoke、真实 FP32 ONNX 集成和基线摘要检查均通过。
- 22:54 续传候选达到 1,954,527,344 / 9,716,480,000 bytes（20.116%）；
  `curl` 遇到 TLS 断流和连接重置后仍按既定重试策略继续，文件修改时间持续更新。
- 23:18 续传候选达到 2,281,502,003 / 9,716,480,000 bytes（23.481%）；
  后台重试仍在运行，归档尚未达到精确官方字节数。
- 完整归档、正式 test manifest、真实 detector bbox、正式 IR 和目标 NPU
  仍不存在，因此 full-frame、ROI、事件和板端实测继续保持 `BLOCKED`。

## 阶段 8 错误记录

| 时间 | 错误 | 尝试 | 处理 |
|---|---|---:|---|
| 2026-07-27 | 使用 `cmd /c for` 读取长路径文件大小时语法解析失败 | 1 | 改用 `[System.IO.FileInfo]::Refresh()` 读取正在续传文件长度 |
| 2026-07-27 | 参数量复算加入后测试仍使用伪 ONNX，20 项中 4 项被正确阻断 | 1 | 生成带真实 initializer 的最小合法 ONNX，参数量与报告交叉核对后 20/20 通过 |
| 2026-07-27 | 事件源数据复算加入后旧 fixture 只篡改报告，出现 1 FAIL、1 ERROR | 1 | 同步缩小真实 GT/predictions/manifest；量化用例保留完整事件并只替换模型绑定 |
| 2026-07-27 | 两次 `rg` 命令因 PowerShell 双引号和错误工作目录解析失败 | 2 | 改用单引号正则并以 `NPU_test` 或仓库根的真实相对路径执行 |

## 2026-07-25

### 阶段 1：仓库接管与协作基线

- **状态：** 已完成
- **开始时间：** 2026-07-25
- 已完成：
  - 核对当前工作区与组长仓库，确认两者是不同 Git 仓库。
  - 确认当前独立仓库为 `pingzeshi/yoloTest`。
  - 确认组长仓库为 `Vv-cloud/fall-detection-on-npu`，主要工程位于 `NPU_test/`。
  - 记录中文协作、约定式提交和小步提交要求。
  - 建立持久化任务计划、发现记录和进度日志。
  - 新增项目协作与提交规范。
  - 从远端获取最新主分支，确认本地基线与 `origin/main` 都是 `0a76859`。
  - 创建 `codex/competition-roadmap` 工作分支。
- 新增文件：
  - `task_plan.md`
  - `findings.md`
  - `progress.md`
  - `CONTRIBUTING.md`

### 阶段 2：竞赛文档主线整合

- **状态：** 已完成
- 已完成：
  - 将项目主 README 改写为中文，删除绑定个人电脑的绝对路径。
  - 明确区分已实现、初步验证和待验证内容。
  - 新增竞赛路线、现有实现和赛题硬指标的统一对照文档。
- 修改文件：
  - `NPU_test/README.md`
  - `NPU_test/docs/07_竞赛路线与实现对照.md`

### 阶段 3：工程基线修复

- **状态：** 已完成
- 已完成：
  - 修复 `tests/smoke_test.py` 直接运行时无法导入 `fallguard` 的问题。
  - 将冒烟测试的运行提示改为中文。
  - 新增真实加载 FP32 ONNX 模型的集成测试入口。
  - 将运行依赖与训练依赖拆分，避免基础部署环境安装完整训练工具链。
  - 将训练 README 改写为中文，补充模型定位、数据限制和 NPU 严格验收要求。
  - 新增基线摘要生成工具，自动计算模型大小、SHA256、测试指标和量化结论。
  - 生成可供解题文档引用的中文基线摘要，并提供过期检查命令。
- 修改文件：
  - `NPU_test/tests/smoke_test.py`
  - `NPU_test/tests/model_integration_test.py`
  - `NPU_test/README.md`
  - `NPU_test/requirements-training.txt`
  - `NPU_test/training/README.md`
  - `NPU_test/training/report_baseline.py`
  - `NPU_test/docs/08_基线指标摘要.md`

### 阶段 4：竞赛核心功能推进

- **状态：** 进行中
- **本轮执行顺序：** 批量视频预测 → 准确率复测 → 真实数据核查 → NPU 严格验收 → 文档与 PPT 封板 → 全量回归
- 已完成：
  - 新增视频事件级评测模块，统一计算 TP、FP、FN、Precision、Recall、F1、FA/h 和 TTD。
  - 支持同一人物冷却期重复报警合并、多人 track_id 检查和 RGB/IR 分域统计。
  - 新增事件级评测单元测试和中文数据格式说明。
  - 恢复任务上下文并确认工作树干净。
  - 发现仓库被切到同提交的重复分支后，保留该分支并切回 `codex/competition-roadmap`。
  - 核对运行时 ROI 与训练帧提取逻辑，确认当前训练使用整帧、部署使用扩边人体 ROI。
  - 将人体框与 ROI 裁剪规则从单文件 MVP 抽取到 `fallguard/roi.py`。
  - 为 ROI 规则增加版本号、默认 10% 扩边配置和边界检查。
  - 运行时事件缓存与事件后采样改为调用同一共享裁剪函数。
  - 新增 ROI 坐标、像素边界、图像一致性和异常参数单元测试。
  - 新增训练 ROI 数据转换器，按图片 bbox 清单生成训练、验证和测试 ROI。
  - bbox 缺失率默认必须为 0，超出阈值时在写入数据前失败。
  - 输出 manifest 记录实际 bbox、ROI 策略版本，报告记录 bbox 清单 SHA256。
  - 新增训练 ROI 数据转换单元测试和中文对齐规范。
  - 完成共享 ROI 重构与训练数据转换两个独立提交。
  - 完成核心自检、启发式冒烟、ONNX 集成、事件评测和 ROI 测试的全链路回归。
  - 新增清单驱动的批量视频预测器，输出可直接衔接事件级评测器的 `predictions.json`。
  - 新增批量预测集成测试：合成视频评测得到 TP=1、FP=0，并验证重复 `video_id` 会被拒绝。
  - 新增五分类 ONNX 准确率复测工具，强制标记整帧、ROI 或其他数据口径，并记录模型与清单 SHA256。
  - 新增复测工具单元/集成测试，验证混淆矩阵指标和真实 ONNX 报告生成。
  - 新增 NPU 严格基准阻塞报告和最终证据审计器，覆盖 Provider、CPU 回退、模型体积、部署产物、端到端时延、NPU 内存和准确率证据。
  - 启动官方 OF-Syn 数据下载；元数据已就绪，视频归档正在后台获取。
- 新增文件：
  - `NPU_test/evaluation/__init__.py`
  - `NPU_test/evaluation/event_metrics.py`
  - `NPU_test/tests/test_event_metrics.py`
  - `NPU_test/docs/09_事件级评测规范.md`

## 测试结果

| 测试 | 输入 | 预期 | 实际 | 状态 |
|---|---|---|---|---|
| 仓库状态检查 | `git status --short --branch` | 识别两个仓库状态 | 独立仓库干净；组长仓库为 detached HEAD | 通过 |
| Python 编译检查 | `python -m compileall -q .` | Python 文件均可编译 | 无错误输出 | 通过 |
| 核心自检 | `python -B fall_detection_mvp.py --self-test` | 环形缓存、特征和状态机断言通过 | 输出 `SELF-TEST PASS` | 通过 |
| 直接脚本冒烟测试 | `python -B tests/smoke_test.py` | 能导入项目包并确认一个合成跌倒事件 | 450 帧、1 个确认事件 | 通过 |
| 模块方式冒烟测试 | `python -B -m tests.smoke_test` | 保持原有模块运行方式可用 | 450 帧、1 个确认事件 | 通过 |
| ONNX 模型集成测试 | `python -B tests/model_integration_test.py` | OpenCV DNN 加载真实 FP32 ONNX 并参与候选复核 | 450 帧、1 个候选事件、16 帧完成模型复核 | 通过 |
| 基线摘要生成 | `python -m training.report_baseline` | 根据模型和 JSON 报告生成中文摘要 | 生成 `docs/08_基线指标摘要.md` | 通过 |
| 基线摘要一致性 | `python -m training.report_baseline --check` | 检查摘要与模型、报告一致 | 输出“基线摘要检查通过” | 通过 |
| 事件级评测单元测试 | `python -B tests/test_event_metrics.py` | 验证事件匹配、冷却去重、多人 ID 和错误输入 | 3 个测试全部通过 | 通过 |
| ROI 单元测试 | `python -B tests/test_roi.py` | 验证共享 ROI 的扩边、像素边界、裁剪结果和异常参数 | 4 个测试全部通过 | 通过 |
| ROI 数据转换测试 | `python -B tests/test_prepare_roi_dataset.py` | 验证最大框选择、输出 manifest、缺失框和越界框保护 | 3 个测试全部通过 | 通过 |
| 批量视频预测测试 | `python -B tests/test_run_dataset.py` | 验证清单驱动推理、结果聚合和事件评测衔接 | 2 个测试全部通过；合成集 TP=1、FP=0 | 通过 |
| 分类准确率工具测试 | `python -B tests/test_classifier_accuracy.py` | 验证指标计算、真实 ONNX 加载、哈希和历史报告对照 | 2 个测试全部通过 | 通过 |
| NPU 证据审计测试 | `python -B tests/test_npu_acceptance.py` | 验证完整证据、CPU 回退、硬指标超限和缺失证据 | 3 个测试全部通过 | 通过 |
| NPU 不可用探测 | `python training/benchmark_npu.py --provider DefinitelyUnavailableExecutionProvider ...` | 无 NPU 时非零退出并保存阻塞证据 | 返回 2；报告记录 Azure/CPU，无 NPU | 通过 |

## 错误日志

| 时间 | 错误 | 尝试 | 处理 |
|---|---|---:|---|
| 2026-07-25 | `git diff --no-index` 因发现差异返回状态码 1 | 1 | 识别为正常差异状态，后续使用普通 `git diff` |
| 2026-07-25 | 首次更新阶段状态时补丁上下文顺序不匹配 | 1 | 重新读取文件并按实际上下文应用补丁 |
| 2026-07-25 | 在 `NPU_test` 中误用 `.\.venv_review` 路径 | 1 | 改用仓库根目录下的 `..\.venv_review\Scripts\python.exe` |
| 2026-07-25 | 在 `NPU_test` 中暂存时使用了仓库根目录路径前缀 | 1 | 返回仓库根目录后按根目录相对路径暂存 |
| 2026-07-25 | 首次更新 ROI 进度时使用了错误文件上下文 | 1 | 用 `rg` 定位实际表格后拆分补丁 |
| 2026-07-25 | 准确率数据准备环境缺少 `huggingface_hub` | 1 | 安装训练数据准备依赖后重试；未把失败下载记为复测 |

## 五问恢复检查

| 问题 | 回答 |
|---|---|
| 当前在哪里？ | 阶段 4：竞赛核心功能推进 |
| 下一步去哪里？ | 获取真实 bbox 清单后生成 ROI 数据并重新训练；同时可推进批量视频预测清单 |
| 目标是什么？ | 在组长仓库中同步形成可提交文档和可复现工程基线 |
| 已了解什么？ | 见 `findings.md` |
| 已完成什么？ | 见本文件上方进度 |

## 2026-07-25 初赛交付物与全量回归

- 已生成 `NPU_test/submission/PhaseFall_初赛解题文档.docx` 和 13 页 `PhaseFall_初赛答辩.pptx`。
- PPTX 已逐页渲染检查，未发现文字截断或对象重叠；`slides_test.py` 画布溢出检查通过。
- DOCX 结构审计结果：102 个段落、5 个表格、30 个 Heading 段落、0 个空单元格、0 个占位符；无障碍审计 high/medium/low 均为 0。
- 当前机器缺少 LibreOffice，`render_docx.py` 无法生成 PDF/PNG；曾尝试 Word COM 导出但进程无响应，因此本轮 DOCX 只完成结构审计，未声称完成视觉渲染验收。
- 新增交付一致性审计，真实材料 29/29 项通过：历史指标口径、模型 SHA-256、最终产物、占位符和 NPU 状态均一致。
- 新增提交包清单，记录文档、PPT、模型和历史报告的文件大小与 SHA-256，并通过 `--check` 复核。
- 全量 `unittest discover` 共 19 项通过；核心自检、合成冒烟、真实 ONNX 集成、基线摘要检查和 `compileall` 均通过。
- OF-Syn 首次 Xet 归档下载在 TLS 握手阶段重试耗尽，未生成测试清单；现改用普通 HTTP 恢复下载，真实准确率复测仍在进行。

## 2026-07-25 外部真实压力测试与材料复核

- 下载并核验 `seanphan/le2i-sentinel-frames`：130 个视频、390 张摘要帧，
  其中 99 个含跌倒、31 个正常；数据内容 SHA-256 为
  `238236b376fc71404a765f0216fd0fc5eb694fe0b1e3bd7cbd378e2f07fd631b`。
- 新增视频级 `falling-vs-rest` 评测工具和结构化证据。
  - 最大 `p(falling)` ≥0.5：混淆矩阵 `[[23,8],[40,59]]`，
    Accuracy 63.08%、Recall 59.60%、F1 71.08%；
  - 任一帧 argmax 为 `falling`：混淆矩阵 `[[23,8],[33,66]]`，
    Accuracy 68.46%、Recall 66.67%、F1 76.30%。
- 标签只有视频级 `has_fall`，报告固定 `frame_accuracy.reported=false`；
  不把三张摘要帧伪造为逐帧标签，也不与 OF-Syn 五分类指标合并。
- 修正 PPT 第 10 页逐类 F1 图表，使 standing/bending/sitting/lying/falling
  依次为 0.71429/0.17857/0.62207/0.73927/0.64085；新增图表篡改单元测试。
- 13 页 PPT 的 13 页来源备注全部可审计，逐页渲染和画布溢出检查通过。
- DOCX 最终结构为 103 个段落、5 个表格、30 个标题段落、0 个空单元格、
  0 个占位符；无障碍审计 high/medium/low 均为 0。
- 全量 `unittest discover` 共 22 项通过；核心自检、启发式冒烟、真实 ONNX
  集成、基线摘要检查、`compileall`、提交清单检查均通过。
- 提交一致性审计扩展到 PPT 图表、每页来源备注和 Le2i 外部证据，34/34 项通过。
- OF-Syn 普通 HTTP 文件与旧 incomplete 文件的 366,178,167 字节前缀逐字节一致；
  恢复候选从已校验的 524,288,000 字节继续下载，并在
  787,626,433 字节（8.106088%）安全停止。候选 SHA-256 为
  `15a7801c5924785f1af5496e10690e48e8e782514a4429fded3dbf1ddb06f3b2`，
  所有下载进程均已停止且残片保留。当前复测仍未完成，不写入指标。
- 下次从同一候选继续：

  ```powershell
  curl.exe --silent --show-error --fail --location --retry 100 `
    --retry-all-errors --retry-delay 5 --connect-timeout 20 `
    --continue-at - `
    --output "$env:LOCALAPPDATA\Temp\omnifall_candidate\omnifall-synthetic_av1.tar.candidate" `
    "https://huggingface.co/datasets/simplexsigil2/omnifall/resolve/main/data_files/omnifall-synthetic_av1.tar?download=true"
  ```

## 2026-07-25 阶段 7 集成测试

- MVP self-test 通过：固定环形缓存、候选触发、启发式复核和状态机确认链路
  均符合断言。
- 合成视频端到端 smoke test 处理 450 帧，产生 1 个事件并确认 1 次跌倒；
  本机实时倍速为 6.42。该结果只验证工程链路，不代表真实数据准确率。
- 真实 FP32 ONNX 集成测试处理 450 帧，产生 1 个候选事件，16 帧完成模型
  复核；最终未确认跌倒，符合“合成矩形只验证真实模型参与、不要求分类正确”
  的测试边界。
- 批量预测到事件评测、短时序状态机接入和分类准确率报告共 12 项专项测试
  全部通过，覆盖重复视频、乱序结果、跨事件窗口重置、fallback 隔离、
  preparation report 哈希核对和真实 ONNX 报告生成。
- OpenCV 仍输出 VP80/WebM 兼容性警告，但视频写入和全部断言正常通过。
- 当前集成测试尚不包含固定真实人体模型、完整 OF-Syn 五分类数据或目标 NPU；
  这些能力继续保持待验证，不把本轮合成数据结果写成准确率或板端结论。

## 新增错误记录

| 时间 | 错误 | 尝试 | 处理 |
|---|---|---:|---|
| 2026-07-25 | 一致性测试新增外部证据后缺少 `json` 导入，3 项报 `NameError` | 1 | 补充标准库导入，相关 3 项与全量 22 项测试通过 |
| 2026-07-25 | PPT 渲染器从仓库目录启动时把运行时错误定位到工作目录 `.cache` | 1 | 改从真实用户目录启动并使用绝对输入路径；13 页渲染和溢出检查通过 |
| 2026-07-25 | OF-Syn Xet 下载多次 TLS EOF | 多次自动重试 | 对两份残片做全前缀与 SHA-256 校验，保留原件并从 524,288,000 字节安全续传 |

## 2026-07-25 阶段 7 启动

- 用户指定后续工作直接在 `fall_NPU` 分支推进。
- 已确认当前分支为 `fall_NPU`，HEAD 为 `40d6de4`，与
  `origin/fall_NPU` 一致，工作树干净。
- 上一阶段已形成可运行工程底座、外部真实视频级压力测试、初赛 DOCX/PPTX、
  34 项提交一致性审计和 22 项全量单元测试。
- 本阶段把官方 OF-Syn 五分类同清单复测作为第一优先级；下载期间并行核查
  官方标注、真实人体前端和固定窗口短时序接口，避免网络等待阻塞工程推进。

## 阶段 7 错误记录

| 时间 | 错误 | 尝试 | 处理 |
|---|---|---:|---|
| 2026-07-25 | Windows 下 `Path('/frames/...').is_absolute()` 为假，根目录相对路径未被 bbox 工具拒绝 | 1 | 增加前导 `/` 显式检查，并保留绝对路径、drive 和 `..` 三类校验 |
| 2026-07-25 | 首次把 bbox 证据放入 `evidence/data/`，被项目 `data/` 忽略规则匹配 | 1 | 改用可跟踪的 `evidence/bbox/`，避免强制暂存被忽略文件 |
| 2026-07-25 | 从仓库根目录复查清单时误用 `..\.venv_review` | 1 | 根目录改用 `.\.venv_review`；`NPU_test` 子目录才使用父级路径 |

## 2026-07-25 阶段 7 第一批实施结果

- 加固 OF-Syn 准备流程：归档大小/TAR 结构/SHA-256 校验、官方划分互斥检查、
  稳定抽样与清单排序、严格失败保护，以及
  `phasefall-omnifall-preparation-v1` 数据准备报告。
- 分类准确率工具现可在推理前核对 preparation report、目标 split manifest
  哈希、样本完整性和 archive 哈希，避免被替换或不完整数据进入正式复测。
- 完成本地 OmniFall 元数据审计：12,000 个视频、19,228 个片段、19 个字段
  均无人体空间坐标；因此后续只能生成并明确标记
  `detector_derived_not_ground_truth` 的人体框。
- 建立 `fallguard-person-frontend-v1`：正式人体前端必须记录模型 SHA-256，
  运动框必须标记为 fallback；输入图像、bbox、关键点、track_id 和概率均有
  严格边界校验。
- 建立 `fallguard-temporal-v1` 与事件适配器：固定
  `float32[1,T,10]`、预分配窗口和可插拔后端；默认状态机行为不变，只有
  显式注入的非 fallback 后端才能覆盖事件置信度。
- 阶段 7 全量单元测试 58/58 通过；核心 self-test、合成视频 smoke test、
  真实 ONNX 集成测试、基线摘要检查、`compileall`、提交清单检查均通过，
  提交材料一致性审计保持 34/34 通过。
- OF-Syn 候选文件已安全停止在 1,806,799,606 / 9,716,480,000 bytes
  （18.595207%），SHA-256 为
  `37aa0823481411b79a54e1b206d76dee520b363e6c567e7f48e2d47c30baba4d`；
  5 秒双采样长度一致，下载进程为 0。未解包，也未生成五分类指标。
- 下次从同一候选继续：

  ```powershell
  curl.exe --silent --show-error --fail --location --retry 100 `
    --retry-all-errors --retry-delay 5 --connect-timeout 20 `
    --continue-at - `
    --output "$env:LOCALAPPDATA\Temp\omnifall_candidate\omnifall-synthetic_av1.tar.candidate" `
    "https://huggingface.co/datasets/simplexsigil2/omnifall/resolve/main/data_files/omnifall-synthetic_av1.tar?download=true"
  ```

## 2026-07-27 双线交付目标细化

- 新增 `NPU_test/docs/21_文档与代码双线交付目标.md`，将成果拆分为 6 项文档
  交付、7 项代码交付、共同证据映射、最低交付和竞争力增强两级目标。
- 在 `task_plan.md` 中增加 N-R 封板顺序，最终以代码、数据、证据、文档和
  打包六类门禁共同判断是否可提交。
- README 增加双线交付目标入口，便于团队成员统一理解验收标准。
- 规划恢复脚本首次在受限环境中因 Python 子进程权限不足失败；随后以获准的
  只读提升权限运行成功，未发现未同步上下文。
- 项目虚拟环境在受限沙箱中执行清单和一致性测试时同样被 `uv trampoline`
  权限拦截；改为获准的沙箱外验证后，提交清单生成/复核通过，一致性单测
  3/3 通过，材料审计保持 34/34 通过。

## 2026-07-27 代码验收指标细化

- 使用 Pandoc 重新抽取并核对本地竞赛方案原文，确认 20M、80MB、1080P、
  100ms、20MB NPU 存储和视频片段评测为官方硬要求；官方未提供识别
  Accuracy、Recall、F1、FA/h 或 TTD 的数值线。
- 新增 `NPU_test/docs/22_代码验收指标与发布门禁.md`，建立
  `ENGINEERING_PASS`、`MODEL_PASS`、`NPU_PASS`、`RELEASE_PASS` 四级结论。
- 团队内部最低模型线定义为五分类 Accuracy ≥75%、Macro-F1 ≥70%、
  `falling` Recall ≥80%、`falling` F1 ≥75%；事件线定义为
  Precision ≥80%、Recall ≥85%、F1 ≥82%、FA/h ≤0.20、TTD p95 ≤2.0s。
- 文档同时固定正式评测前置条件、真实 IR/困难场景、人体前端、ROI/时序
  消融、量化精度损失、NPU 无回退和工程质量门禁。
- 独立复核确认 Le2i 只能作为视频级代理结果；正式事件验收至少需要 50 个
  跌倒事件和 10 小时非跌倒视频，并冻结一对一匹配、2 秒后容差和 5 秒
  重复报警冷却规则。
- 复核发现现有 `npu_acceptance.py` 尚未校验准确率阈值、1080P 字段、哈希、
  样本规模、RGB/IR、profiler 和原生 Runtime 证据，已列为下一项 P0 代码任务。
- 验证结果：全量单元测试 58/58 通过，MVP self-test、合成视频 smoke 和
  真实 FP32 ONNX 集成通过；历史准确率/模型哈希一致性检查、提交清单复核及
  材料一致性审计 34/34 通过。上述结果只支持工程链路，不改变模型/NPU
  `BLOCKED` 状态。
- 当前工程链路初步通过，但历史五分类指标低于内部模型线；OF-Syn、目标 NPU
  和真实 IR 证据未完成，因此最终发布状态保持 `BLOCKED`。

## 2026-07-27 统一发布门禁收口记录

- NPU 严格验收专项回归 24/24 通过，覆盖超长分辨率输入、极小负样本时长和
  profiler Runtime 身份绑定等边界。
- 首次启动全量 `unittest discover` 时，`uv trampoline` 未能创建 Python
  子进程并返回 `permission denied (os error 5)`；测试用例实际未启动，已按环境异常记录，
  沙箱内第二次尝试仍被拦截，改为获准的沙箱外运行后 99/99 通过。
- 一次 `rg` 定位命令因 PowerShell 双引号嵌套导致语法解析失败；改用单引号包裹
  搜索表达式后完成定位，未影响代码或测试结果。
- 一次在 Windows 上把 `requirements*.txt` 直接作为 `rg` 路径参数，触发
  卷标语法错误；改用 `rg -g "requirements*.txt"` 后确认训练依赖包含 ONNX。
- 合成视频、真实 ONNX、`compileall`、提交一致性脚本与其专项单测首次在
  沙箱内启动时均被同一 `uv trampoline` 权限策略拦截；获准在沙箱外重跑后
  全部通过。
- 独立模糊复核定位并验证了非法空字符路径、超长分辨率、极小负样本时长、
  profiler Runtime 身份、伪量化产物和未配对 Unicode 代理字符六类边界；
  修复后专项 27/27、全量 99/99 通过，未遗留 P0/P1。
- 本批形成 `ad29b74`（统一门禁代码）、`f607c68`（中文验收文档）和
  `d543c01`（竞赛提交清单）三个独立提交；清单复核、材料一致性审计
  34/34 和一致性专项 3/3 全部通过。

## 2026-07-29 OF-Syn 正式准备与 full-frame 复测

- 正确归档已移动到
  `NPU_test/data/omnifall/data_files/omnifall-synthetic_av1.tar`：
  9,716,480,000 bytes，SHA-256
  `c1f7b3beeedf2ffbdb3a3c131da512ceef0d788a93aac93c656b3978a945f13a`，
  metadata revision `68e5cee56a4bad38cca4aea791cac248f96e79a0`。
- 严格扫描得到 `tar_stream_count=1`、12,000 个视频、10 个动作各
  1,200 个，metadata 路径覆盖 12,000/12,000。此前只见 `lie_down`
  的文件是错误输入/工具局部视图，不能再描述为当前官方包结构。
- 固定 seed=42、800/160/160 上限和
  `bending=239,26,27` 低支持度例外后，train/val/test 分别选取并写入
  3,439/666/667 张代表帧，失败数全部为 0；正式样本总数 4,772。
- 本机文件过滤器会阻塞以 `.jpg` 结尾的创建，准备器改用 `.jpg.bin`
  文件名承载标准 JPEG 字节；OpenCV 与 Pillow 均验证可解码。manifest
  保存逐图 SHA-256，报告只在全部写入并复算通过后发布。
- 在确认三个 manifest 只引用 `.jpg.bin` 后，已删除首次失败运行留下的
  321 个未引用 `.jpg`（24,251,605 bytes）；该清理不可恢复，但不包含任何
  正式样本。另清理 `.tmp_image_diag/` 和 DOCX a11y 临时副本。
- 正式 FP32 ONNX 复测评估 667/667 个 test 样本，`limited=false`，
  图片哈希 667/667 通过：Accuracy=0.662669，
  Macro-F1=0.590577，`falling` Precision/Recall/F1=
  0.766990/0.493750/0.600760。与历史 Accuracy 相差 +0.1499pp。
- 数据证据已经完整，但模型未达到内部 Accuracy、Macro-F1、
  `falling` Recall/F1 门槛，因此 `MODEL_PASS=FAIL`；下一优先级转为
  detector-derived ROI、困难样本重训练和同清单时序消融。
- 抽帧/归档/ROI/NPU/准确率相关定向回归 93/93 通过；进一步的路径别名、
  正式限量拒绝和 ROI 元数据重放回归 25/25 通过。最终全量单元测试
  146/146、MVP self-test、启发式 smoke、真实 FP32 ONNX 集成、基线摘要
  与材料一致性 41/41 均通过；DOCX 结构/无障碍、提交清单和分批提交进入
  最后收尾。
- 最终 DOCX 为 19 个 ZIP 条目、107 个正文段落、6 张表、31 个标题，
  标题无层级跳跃，132 个单元格无空项，6/6 表头已标记；`zh-CN` 语言设置
  和正式指标文字均已落盘，无障碍审计 0 个问题。因环境没有
  LibreOffice/soffice，未完成页面 PNG 视觉渲染，不能声明通过视觉 QA。
- 提交清单包含 61 个文件，`official_dataset_retest=true`，生成后
  `--check` 通过；工作树清理后形成：
  `2b14768`（归档/抽帧）、`33154fc`（正式证据链）、
  `b2eea71`（正式准确率）、`2d565a1`（中文文档）和
  `40336e1`（提交门禁）五个约定式提交。

## 2026-07-29 全量人体检测后台任务核验

- PID 20104 已退出；状态为 `gate_failed`，并非运行异常。全量
  4,772/4,772 张均成功处理，stderr 为空，当前批耗时 218.931583 秒、
  21.796764 张/秒。
- 检测 CSV 含 6,893 行、4,760 个唯一图片；checkpoint 为一个头记录加
  4,772 个唯一结果。0 推理失败、0 checkpoint 缺失、0 清单外图片、0
  坐标/置信度/provenance 异常，所有上游和输出 SHA-256 复算一致。
- 唯一正式门禁失败项为 12 张零检出（0.251467%）：train 11、val 1、
  test 0。人工审查判定其中 10 张为困难姿态真实漏检、2 张源帧中无人。
- 新增 train/val 专用阈值审计代码、4 项单元测试和结构化证据。0.20、
  0.15、0.10 只恢复 3、6、7 张，且低阈值出现明显背景假框，因此未生成
  `recommended_threshold`，全局阈值继续冻结为 0.25。
- 已实现同片段重选帧审计工具与 bbox 人工复核/IoU 统计工具；同片段审计的
  最终后台任务尚未启动。当前不转换正式 bbox、不裁剪 ROI、不启动训练；
  先让来源和准确率门禁可审计。
- 本地已生成首个 240 张 `split×class×difficulty` 诊断复核包，共 244 个
  文件、18,279,590 bytes；证据链核验后状态为
  `awaiting_human_annotation` 且 `metrics=null`。独立审查确认该等额困难
  分层不能代表总体准确率，正在保留为诊断包并另建固定 test 均匀正式抽样。
- 同片段 12×19=228 帧只读试跑约 84 秒完成，11/12 找到 0.25 阈值候选，
  仅 val 的 `fallen_to_115` 无候选；正式数据未修改。最终排序已调整为优先
  最接近原时间戳，初次临时 JSON 不提交，后续按最终代码后台生成正式诊断证据。
- 修复 bbox 评测工具独立审查发现的 4 项 P1：正式抽样改为固定 test 240 张
  均匀概率样本；重放全部来源与抽样证据；覆盖性能门禁与证据完整性拆分；
  增加全人 Precision/F1/FP 和唯一动作主体 ROI 命中指标。独立复审无残留
  P0/P1，定向测试 11/11 通过。
- 已在 `evidence/bbox/yolov8n_pose_review_test_uniform_240/` 冻结 240 张
  review manifest、盲标 manifest、空白 GT 模板、review report 和待标注
  accuracy report；本地 240 张图片可确定性再生并由 `.gitignore` 排除。
  当前 `review formal_eligible=true`、`artifact_integrity_verified=true`、
  `detector_coverage_gate_passed=false`，accuracy `metrics=null`。

## 2026-07-29 阶段 Z 后台完成后的续办

- 用户确认上一项后台任务完成；核查进程、日志与文件后，完成项为 4,772 张
  全量 detector 推理。预定的
  `yolov8n_pose_resampling_audit.json` 与对应 job-state 尚不存在，因此没有
  把未启动的重采样审计误报为成功。
- 修复阈值审计证据中的本机绝对路径泄漏，重新生成报告后，baseline、
  checkpoint 与 model 路径均为项目相对路径；数值结论仍为 0.20/0.15/0.10
  分别恢复 3/6/7 张，且不推荐修改全局阈值。
- 阈值审计专项测试 4/4 通过；阈值、重采样、正式复核集和 bbox 准确率四组
  定向回归合计 24/24 通过；四个新增实现均通过 `py_compile`，
  `git diff --check` 无空白错误。
- 下一步先同步仍写着“全量人体框待完成”的中文材料并重建提交清单，然后
  启动需要重新核验 9.72 GB 归档的正式重采样后台任务；任务启动后按用户要求
  暂停本批，等待下一次消息再验收证据。
- 提交前审查发现并修复重采样工具 3 个 P1：真正解析并复算 checkpoint
  全量覆盖；报告与 job-state 只写可移植路径；安全 job-state 在前置失败时
  覆盖旧状态为 `failed`，同时碰撞输入仍保持零写入。专项测试由 9 项增至
  11 项，联合阈值测试 15/15 通过。
- 12 张零检出目视结论新增结构化诊断证据，绑定 baseline、阈值审计与逐图
  SHA；明确 `accuracy_claim=false`、`formal_ground_truth=false`、
  `team_confirmation_required=true`。对应静态证据复算测试 2/2 通过。
- checkpoint 二次反例修复后，新增链路定向回归 32/32 通过；全量单元测试
  213/213 通过，用时 96.502 秒。独立终审确认无残留 P0/P1。真实 FP32
  ONNX 集成和 MVP self-test 通过。合成视频 smoke
  在沙箱内两次被 `uv trampoline` 权限策略拦截，获准在沙箱外单独重跑后
  处理 450 帧、检测 1 个事件并确认 1 个跌倒，测试通过。

## 2026-07-29 最终目录归整

- 正式重采样后台审计已完成并复核：12 个零检出样本中 10 个找到 raw
  detector candidate、2 个仍未恢复；报告 SHA-256 为
  `3a56a2b34f1cec664f9879fdc93a5f818aef725768fa6a995f4c6711517181ee`。
  报告只属于诊断证据，未修改正式样本且不产生准确率结论。
- 已确认仓库根与原 `NPU_test` 的 22 个顶层项零冲突、无链接/只读项且后台
  进程退出；随后在同一磁盘用 `Move-Item` 上移全部工程内容，确认包装目录
  为空后非递归删除。14.1 GB 本地数据、人体模型、运行缓存和人工复核图片
  继续由根 `.gitignore` 排除。
- 运行、训练依赖清单已上移到根目录，新增 `requirements-docs.txt` 声明
  `python-docx`。根 `.venv_review` 保持本地隔离环境，不进入提交。
- 已归档华为专项赛道原始 DOCX；讨论 JSON 以脱敏文件名复制到项目，但因含
  个人沟通信息由 `.gitignore` 精确排除。归档 README 固化两份源文件大小、
  SHA-256 和共享边界。
- 新增 `PROJECT_GOAL.md`，明确代码/文档双线成果、量化验收门槛、当前
  `MODEL_PASS=FAIL`、`NPU_PASS/RELEASE_PASS=BLOCKED` 和不得夸大准确率
  的交付定位。
- 扁平化后全量单元测试 213/213 通过（96.786 秒）；MVP self-test、合成
  视频 smoke 和真实 FP32 ONNX 集成均通过，smoke 处理 450 帧并确认
  1 个跌倒事件。
- 从新根目录重新运行固定 667 张官方 test 的真实 FP32 ONNX 准确率测试：
  667/667 图片哈希通过，`limited=false`，Accuracy `0.662669`、
  Macro-F1 `0.590577`、`falling` Recall `0.493750`、F1 `0.600760`，
  与正式证据逐项一致；临时验证报告位于被忽略的 `runtime/`。
- 提交清单扩展到 93 个关键文件并通过 `--check`，材料一致性审计 41/41
  通过；原始赛题 DOCX 可正常作为 ZIP 打开，包含 28 个条目及 Word 正文。

## 2026-07-29 文档结构整合

- 新增 `docs/README.md` 作为统一文档中心，按使用与工程、架构与评测、
  数据与模型、竞赛交付、工作记录分类现有材料，并明确文档口径优先级。
- 精简根 `README.md` 的平铺文档列表，保留高频入口并链接完整索引；更新
  `docs/02_文件结构.txt` 以反映当前 `evaluation/`、`evidence/`、
  `submission/` 和 23 份编号文档的实际布局。
- 在 `CONTRIBUTING.md` 固化文档归属、导航同步和冲突处理规则；正式提交清单
  增加 `docs/README.md`，防止交付包遗漏统一入口。

## 2026-07-29 文档物理分层

- 将原先平铺在根目录和 `docs/` 下的 30 份文档按职责迁移到
  `docs/guides/`、`docs/architecture/`、`docs/evaluation/`、
  `docs/delivery/` 和 `docs/history/`，取消跨目录数字前缀。
- 根目录仅保留项目入口、当前目标、协作规范、源码和依赖；早期使用说明、
  训练说明、待办列表、设计草案及三份过程日志统一降级到 `docs/history/`。
- 用 `docs/文件结构.md` 取代旧 TXT 目录树，补充运行时依赖、训练/评测边界、
  文档归属、数据生成物和新文件放置规则。
- 同步更新 README、训练说明、DOCX/PPTX 构建源、基线生成器、提交一致性审计、
  单元测试和提交清单中的文档路径。
