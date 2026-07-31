# FallGuard 文档中心

根目录 [README](../README.md) 用于项目概览和快速运行，本页用于查找专题文档。
现行材料按职责归档，早期方案和过程日志不再与正式规范混放。

## 推荐阅读

1. [项目目标与当前边界](../PROJECT_GOAL.md)
2. [项目文件结构](文件结构.md)
3. [竞赛路线与实现对照](architecture/竞赛路线与实现对照.md)
4. [代码验收指标与发布门禁](delivery/代码验收指标与发布门禁.md)
5. [人体检测与 ROI 阶段记录](delivery/人体检测与ROI阶段记录.md)

## 目录

| 目录 | 内容 | 主要入口 |
|---|---|---|
| [guides/](guides/) | 安装、使用、构建和 NPU 操作 | [使用手册](guides/使用手册.md)、[项目构建](guides/项目构建.md) |
| [architecture/](architecture/) | 系统路线、视觉先验、时序特征和人体前端接口 | [竞赛路线](architecture/竞赛路线与实现对照.md)、[边缘先验分类器](architecture/边缘先验分类器.md) |
| [evaluation/](evaluation/) | 数据准备、复测、消融、事件指标、ROI、红外和 NPU 验收 | [事件评测](evaluation/事件级评测规范.md)、[红外候选评测](evaluation/红外与候选全链路评测.md)、[NPU 验收](evaluation/NPU严格验收规范.md) |
| [delivery/](delivery/) | 初赛源稿、交付目标、发布门禁和阶段记录 | [初赛解题文档](delivery/初赛解题文档.md) |
| [history/](history/) | 任务日志、发现记录和早期方案 | [历史说明](history/README.md) |
| [原始材料/](原始材料/) | 赛题原文及归档边界 | [归档说明](原始材料/README.md) |

训练命令集中在 [training/README.md](../training/README.md)，最终 DOCX/PPTX
及构建脚本集中在 [submission/README.md](../submission/README.md)，机器可读
实验结果集中在 [evidence/](../evidence/)。

## 文档口径

发生冲突时，按以下顺序核对：

1. 实际代码、测试结果和 evidence/ 中的结构化证据。
2. PROJECT_GOAL.md 与 delivery/代码验收指标与发布门禁.md。
3. architecture/、evaluation/ 和 guides/ 中的现行规范。
4. delivery/ 中的竞赛源稿与 submission/ 中的生成产物。
5. history/ 中的过程日志和早期方案。

新增文档时不要再放到 docs/ 根目录。先确定职责目录，再更新本页；正式交付
范围内的文件还需同步 submission/build_manifest.py。

最新的 bending 类别改进实验见
[bending 时序扩充与边界训练实验](evaluation/bending时序扩充实验.md)。该实验只使用
validation 选择候选，所有候选均在读取 test 前淘汰。
最新的人体检测级联、ROI v2 重训、偏置/策略可行性搜索和拒绝结论见
[ROI v2 级联与门禁实验](evaluation/ROI级联与门禁实验_20260730.md)。
