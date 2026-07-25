# 竞赛项目进度日志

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
