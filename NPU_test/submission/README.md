# PhaseFall 初赛提交包

本目录保存华为专项赛道初赛材料及其可复现生成脚本。

## 交付物

- `PhaseFall_初赛解题文档.docx`：初赛解题文档；
- `PhaseFall_初赛答辩.pptx`：13 页可编辑答辩演示；
- `manifest.json`：关键材料、模型、历史报告和外部实测证据的 SHA-256 清单。

## 证据边界

- 文档中的 66.12% Accuracy、57.90% Macro-F1 和 64.09% `falling` F1 均来自仓库既有 `test_report.json`，属于 full-frame 历史基线；
- 通用 INT8 比对应 FP32 低 37.75 个百分点，当前不作为部署方案；
- 当前没有真实 IR 独立报告；
- 当前没有目标 NPU 板卡、Provider、端到端 p95 或峰值内存证据，NPU 状态保持 `BLOCKED`；
- 合成视频测试只验证工程链路，不作为模型准确率；
- Le2i 外部真实数据压力测试使用 130 个视频的三帧摘要和视频级标签。任一帧 argmax 为 falling 时，Accuracy 为 68.46%、Recall 为 66.67%、F1 为 76.30%；该结果不等价于逐帧五分类准确率；
- 官方 OmniFall OF-Syn 五分类复测仍因 9.72 GB 数据归档尚未下载完成而保持未完成，不与 Le2i 二分类压力测试混合。

## 重新生成与检查

解题文档使用带有 `python-docx` 的项目文档运行时生成：

```powershell
python submission/build_docx.py
```

答辩演示使用 `@oai/artifact-tool` 生成：

```powershell
node submission/build_pptx.mjs submission/PhaseFall_初赛答辩.pptx <临时渲染目录>
```

正式提交前依次运行：

```powershell
python submission/check_consistency.py
python submission/build_manifest.py
python submission/build_manifest.py --check
```

外部真实视频级压力测试复现命令和标签边界见
`docs/16_外部真实数据压力测试.md`。

文档视觉渲染需要 LibreOffice；当前开发机未安装该程序，因此本轮只完成 DOCX 结构、标题、分节与无障碍审计。PPTX 已逐页渲染，并通过画布溢出检查。
