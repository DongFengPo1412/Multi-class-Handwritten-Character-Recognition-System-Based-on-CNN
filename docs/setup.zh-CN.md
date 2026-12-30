# Handwritten Character Recognition and Correction — 部署与操作

**简体中文** · [English](setup.en.md) · [日本語](setup.ja.md) · [项目首页](../README_ZH.md)

<a id="structure"></a>

## 目录与必要资源

```text
.
├── desktop_app.py
├── camera_detect.py
├── train.py / predict.py / ablation_benchmark.py
├── src/   # CNN、分割、纠错、词表、百度客户端与检查
├── checkpoints/ablation_benchmark_results.json
├── baiduocr/   # 独立历史例程
├── requirements.txt
└── docs/       # 三语言指南与既有图片
```

`data/`、`checkpoints/*.pth` 与 `baiduocr/key.txt` 仍被忽略。可按[权重发布指南](checkpoint.zh-CN.md)从 Release 下载并校验历史检查点；清单纳入 Git，模型不纳入 Git。

<a id="environment"></a>

## 环境与安装

本轮离线检查使用Windows/Python3.10.20、Torch2.5.1+cu121、torchvision0.20.1+cu121、OpenCV4.11.0、NumPy1.26.4。它是检查环境，不是锁定依赖或CUDA性能评测。

```powershell
python -m pip install -r requirements.txt
```

需要Tkinter图形环境、可用摄像头；训练和预测还需EMNIST下载空间及网络。requirements不固定版本，请核对 PyTorch、torchvision 版本及 CUDA 混合精度接口。

<a id="operation"></a>

## 工作台与可选云参考

在仓库根目录启动`python desktop_app.py`，确认控制台显示CNN权重成功加载。摄像头扫描0–3，回退0，请核对实际设备。将内容放入中心方形ROI后按Space；可用Enter/Esc恢复，C换相机，B切换云参考，Q退出。设备恢复连接后，按 C 打开列表中的下一台相机。列表只有一个索引时，按 C 会重试该设备。按钮获得焦点时，空格只触发该按钮。

云端可通过`BAIDU_OCR_API_KEY`和`BAIDU_OCR_SECRET_KEY`环境变量，或忽略跟踪的`baiduocr/key.txt`配置；参照[key.example.txt](../baiduocr/key.example.txt)。有凭证时初始化会请求token；启用后ROI经JPEG/Base64发送百度服务。无凭证则本地路径仍可用。不要把密钥写入文档或提交。

恢复预览、切换摄像头、退出或关闭云参考会取消当前帧尚未发送的上传请求。已发出的请求无法撤回。云端报错省略 URL、凭证及完整响应。

历史入口`camera_detect.py`有不同界面与处理细节，不用它的截图或时序证明主入口所有行为。 该入口使用居中方框，边长不超过 350 像素。相机重连时可按 `c` 切换设备、按 `q` 退出。关闭云识别、切换相机、退出或重新识别时，取消旧帧尚未发送的上传，丢弃迟到结果。开始新识别时清除上一次的分割标注，空白输入也不会保留旧框。

<a id="training"></a>

## 训练与历史实验

```powershell
python train.py
python predict.py
python ablation_benchmark.py --samples 5000 --device cuda
```

[CPU 流程测试](../tests/test_training_smoke.py)用合成批次验证训练、检查点读写及损失溢出时对原权重的保护。训练会先备份已有权重，再写入新权重并生成曲线。备份失败时训练停止。predict下载数据并弹图。先保留自己的权重与结果，查看[评测问题](technical-notes.zh-CN.md#evaluation)，不能把再次运行旧方法称为解决了偏差。

仅在需要恢复时运行 `python revert_model.py`。保存、备份和恢复都会在目标目录中写入临时文件，按 62 类网络严格加载并检查参数是否有限，再原子替换目标。主权重损坏时训练停止，原备份不变。备份缺失、校验或替换失败时，恢复命令返回非零退出码并保留主权重。

`--samples` 须为正整数。若样本缺少合成词表所需的字符，脚本列出缺失类别并仅保存单字结果。评测成功后才更新 `checkpoints/ablation_benchmark_latest.json`。权重缺失、损坏或不兼容时返回退出码 1。读取报告前请先核对退出码。历史 JSON 保持不变。

<a id="checks"></a>

## 离线检查与故障排查

```powershell
python src/test_segmentation.py
python src/test_new_patterns.py
python -B -m unittest discover -s tests -v
```

两个脚本分别覆盖 18 项分割检查和 7 组构造概率用例。最后一条命令使用合成数据和本地测试样本运行 68 项测试。检查无需相机、发布权重或云凭证，不用于估算识别准确率。

| 现象 | 核对 |
| :--- | :--- |
| 初始化失败 | 提供匹配HandwrittenCNN的权重；缺失/损坏会停止本地初始化，不会随机预测。 |
| 字符串被错误纠正 | 分割顺序、全局高度、触发格式、词典外专名。 |
| 二值图预览黑白反转 | 桌面程序将分割用的黑底白字掩膜反色显示。请对照同一帧的定格区域。 |
| 结果显示很慢 | 单工作线程中的CNN及云请求、80 ms轮询、实际硬件；无固定时延保证。 |
| 新环境训练报错 | Torch/torchvision版本、scheduler接口、数据下载和Windows多进程。 |

以下命令包含 12 项[可靠性测试](../tests/test_reliability.py)和 6 项[下载器测试](../tests/test_checkpoint_download.py)。下载器使用内存中的模拟响应检查文件大小、哈希值及已有权重的保护逻辑，无需访问 GitHub。

```powershell
python -B -m unittest discover -s tests -v
```
