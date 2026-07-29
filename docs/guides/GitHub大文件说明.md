FallGuard Edge GitHub 大文件说明
===============================

一、为什么部分文件不上传 GitHub
------------------------------

本项目的源码、配置、测试脚本和正式部署模型可以由 Git 管理，但训练数据、
下载的第三方工具和运行结果体积很大，或可由命令重新生成，不适合直接提交。

当前本地主要大文件如下：

1. data\
   约 12.56 GiB，包含 OmniFall 原始归档、视频、抽帧图片和数据划分结果。

2. tools\
   约 400 MiB，包含下载的 FFmpeg 压缩包和可执行文件。
   其中 ffmpeg-release-essentials.zip 约 104.6 MiB，超过 GitHub 单文件 100 MiB 限制。

3. runtime\ 和 events\
   包含上传视频、标注视频、任务状态和事件记录，均为程序运行时生成。

4. models\ 下的训练产物
   best.pt、last.pt、训练日志、NPU 缓存、中间 ONNX 和被拒绝的 INT8 模型不提交。

以下正式部署模型只有约 5.82 MiB，可以正常提交到 GitHub：

models\fall_mobilenetv3_small_v1\fall_classifier_fp32.onnx


二、.gitignore 中已忽略的内容
----------------------------

data\
tools\
runtime\
events\
__pycache__\
.venv\
models\ 下的 *.pt、训练日志、NPU 缓存和生成的中间模型

.gitignore 只阻止“尚未被 Git 跟踪”的文件进入新提交。已经进入 Git 索引或提交
历史的文件不会自动消失，必须执行 git rm --cached 或清理对应提交。


三、当前仓库首次推送前的处理
----------------------------

本项目的 tools\ 曾进入本地但尚未推送的提交。应在仓库根目录执行：

cd D:\learning\fall-detection-on-npu
git rm -r --cached tools
git add .gitignore docs\06_GitHub大文件说明.txt

确认本地 tools\ 文件仍存在，且 Git 已不再跟踪：

Test-Path tools\ffmpeg-release-essentials.zip
git ls-files tools
git check-ignore -v tools\ffmpeg-release-essentials.zip

第一条应输出 True，第二条应无输出，第三条应显示命中的 .gitignore 规则。

因为超大 ZIP 已经存在于尚未推送的本地提交中，普通地再创建一个删除提交仍会让
GitHub 检查到旧提交中的超大文件。推送前需要把当前改动合并回该本地提交：

git commit --amend --no-edit
git push origin main

只有确认该提交尚未被其他人使用时才执行 amend。本项目当前远端 main 不含 tools\，
所以不需要使用 git filter-repo，也不需要强制推送。


四、克隆后安装 FFmpeg
--------------------

tools\ 不会随 GitHub 仓库下载。建议从 FFmpeg 官方网站或可信发行源安装 FFmpeg，
并将 ffmpeg、ffprobe 加入系统 PATH。安装后检查：

ffmpeg -version
ffprobe -version

程序也可以使用本地 tools\ 目录，但该目录始终只保留在本机，不提交到 GitHub。


五、克隆后重建数据集
--------------------

进入项目目录并安装训练依赖后执行：

cd fall-detection-on-npu

先按 docs\18_OF-Syn可复现准备规范.md 下载并验证官方归档，再执行：

python -B -m training.prepare_omnifall --root data\omnifall --archive data\omnifall\data_files\omnifall-synthetic_av1.tar --workers 6

准备工具只有在官方大小和 SHA-256、串接 TAR 全段物理结构、12,000 条视频
路径全集均通过后，才会在 data\ 下生成训练集、验证集、测试集和清单文件。
请至少预留 20 GiB 可用磁盘空间。


六、克隆后重新训练模型
----------------------

如需 checkpoint 或其他训练产物，执行：

python -B -m training.train_classifier --output models\fall_mobilenetv3_small_v1 --batch-size 128 --workers 8

训练完成后可继续执行导出脚本生成 ONNX。正式 FP32 部署模型允许提交，其他中间
模型默认由 .gitignore 排除。


七、推送前检查
--------------

git status --short
git ls-files tools
git ls-files data
git ls-files models\fall_mobilenetv3_small_v1\fall_classifier_fp32.onnx

tools\ 和 data\ 两条查询应无输出；最后一条应显示正式 FP32 ONNX 模型路径。

如果 GitHub 已经拒绝过推送，但远端分支从未接收这些大文件，按第三节 amend 即可。
只有大文件已经进入更早的共享提交时，才需要另行使用 git filter-repo 清理历史；
历史改写会影响其他协作者，不应在未确认的情况下执行。
