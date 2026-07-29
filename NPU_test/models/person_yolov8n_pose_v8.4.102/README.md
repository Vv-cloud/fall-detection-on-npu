# YOLOv8n Pose 人体前端资产说明

本目录在本机保存正式 ROI 数据准备使用的人体前端模型：

- 文件名：`yolov8n-pose.onnx`
- 文件大小：13,484,668 字节
- SHA-256：`6f462098d9222390ce170b567a9f2479da7ff3ae617a24df37c1802114ed2363`
- 固定输入：`1 × 3 × 640 × 640`
- 固定输出：`1 × 56 × 8400`
- 导出工具：Ultralytics `8.4.102`
- ONNX opset：17
- 类别：仅 `person`
- 许可证：模型内嵌元数据标记为 `AGPL-3.0`

原始 `yolov8n-pose.pt` 来自
[Ultralytics 官方 v8.4.0 资产](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n-pose.pt)。
官方模型页给出的 COCO Pose 指标只能说明上游模型能力，不能代替本项目在
OF-Syn 上的人体框覆盖率、人工 IoU 复核或跌倒分类准确率。

ONNX 二进制受 `.gitignore` 排除，不进入普通 Git 提交。准备模型后必须先核对
上述大小和 SHA-256；哈希不一致的文件不得沿用本目录版本号，也不得与当前
检测报告合并。正式交付或公开发布前还需由团队确认 AGPL-3.0 与比赛提交方式
的兼容性。

模型推理、letterbox、坐标还原和 NMS 由
`training/yolov8_pose_onnx.py` 实现，不依赖 PyTorch 或 Ultralytics Python
运行时。检测报告会记录模型真实 SHA-256、内嵌版本/许可证、ONNX Runtime
版本、实际 Provider 和全部阈值。
