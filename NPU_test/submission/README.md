# PhaseFall 初赛提交包

本目录保存华为专项赛道初赛材料及其可复现生成脚本。

## 交付物

- `PhaseFall_初赛解题文档.docx`：初赛解题文档；
- `PhaseFall_初赛答辩.pptx`：13 页可编辑答辩演示；
- `manifest.json`：关键材料、模型和历史报告的 SHA-256 清单。

## 证据边界

- 文档中的 66.12% Accuracy、57.90% Macro-F1 和 64.09% `falling` F1 均来自仓库既有 `test_report.json`，属于 full-frame 历史基线；
- 通用 INT8 比对应 FP32 低 37.75 个百分点，当前不作为部署方案；
- 当前没有真实 IR 独立报告；
- 当前没有目标 NPU 板卡、Provider、端到端 p95 或峰值内存证据，NPU 状态保持 `BLOCKED`；
- 合成视频测试只验证工程链路，不作为模型准确率。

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

文档视觉渲染需要 LibreOffice；当前开发机未安装该程序，因此本轮只完成 DOCX 结构、标题、分节与无障碍审计。PPTX 已逐页渲染，并通过画布溢出检查。
