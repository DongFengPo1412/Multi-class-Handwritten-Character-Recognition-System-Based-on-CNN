# Handwritten Character Recognition and Correction

面向数字及大小写英文字母的相机 OCR、字符分割与词典／几何纠错实验系统。

**简体中文** · [English](README.md) · [日本語](README_JA.md)

**深入阅读：** [技术说明](docs/technical-notes.zh-CN.md) · [部署与操作](docs/setup.zh-CN.md)

项目以 PyTorch 的 62 类 CNN 为单字分类器，将 OpenCV 图像预处理、行带分割、字符归一化、测试时增强和规则纠错接入 Tkinter 工作台。重点是把单字分类扩展为可观察、可交互的文字序列处理流程；百度手写 OCR 是可选的云端参考，不参与本地 CNN 训练。

## 处理流程

```mermaid
flowchart LR
    Camera[相机 ROI] --> Pre[背景与二值化处理]
    Pre --> Boxes[行带与字符框]
    Boxes --> CNN[28x28 CNN 与 TTA]
    CNN --> Decode[几何与词典纠错]
    Decode --> UI[Tkinter 结果与调试]
    Camera --> Cloud[可选百度云 OCR]
    Cloud --> UI
```

主入口是 `desktop_app.py`。相机预览在 GUI 线程更新，按空格定格后把 ROI 交给一个后台工作线程；本地处理完成后才请求可选云端 OCR，二者不是并行返回。

## 核心功能与工程设计

| 模块 | 实际实现 |
| :--- | :--- |
| 图像适应 | 边缘灰度判断背景；亮底走背景除法、CLAHE、自适应阈值，暗底走滤波与 Otsu。 |
| 字符分割 | 水平投影行带、行内轮廓、迭代框合并、按投影谷值减少粘连字符的过度切分、横／竖阅读顺序启发式。 |
| 分类推理 | 三卷积块、SiLU、BatchNorm、Dropout；单字28×28，62类；9平移+2旋转的平均概率。 |
| 规则纠错 | 长宽比、全局相对高度、形近数字折叠、同长度英文词典对数似然和格式概率掩码。 |
| 工作台 | 原始／修正／云端结果、低置信度Top-3、二值图、编号字符框、定格／恢复与相机切换。 |

[源码、网络结构与公式](docs/technical-notes.zh-CN.md)。词典方法不是生成式语言模型；格式掩码也不是完整证件校验或汉字车牌识别。

## 展示与验证范围

![历史桌面工作台截图](docs/images/demo_multiline_letters.png)

仓库保留数字、多行字母、手机号及混合序列截图，以及训练曲线和混淆矩阵图片。它们展示历史界面与结果，不单独证明准确率或当前版本的性能。

离线检查通过 5 项分割检查、7 组纠错用例和 29 项测试。使用一个合成批次在 CPU 上验证了训练更新、验证集计算、权重保存与读回。云端初始化失败时，开关保持不可用。保留纯数字原始读数。`A0` 等短编号未命中词典时，只有字形和分类概率同时支持才会将 0 改成字母。对 `STM32` 等以字母为主的混合编号，只有词典命中且原始字符概率支持时才按单词纠正。恢复预览时取消待发送的云请求并丢弃旧结果。[历史消融实验](docs/technical-notes.zh-CN.md#evaluation)使用合成序列和由真值推导的几何特征，真实相机端到端准确率仍待评测。

## 快速开始

1. 在支持 Tkinter 的 Python 3.10+ 环境安装 `requirements.txt`，按实际 GPU 选择兼容的 PyTorch／torchvision。
2. 通过[历史权重发布与校验](docs/checkpoint.zh-CN.md)获取匹配检查点；权重作为 Release 资产提供，仍不纳入 Git。已有本机权重不会被自动覆盖。
3. 在仓库根目录运行：

```powershell
python desktop_app.py
```

Space 识别／恢复，Enter/Esc 恢复，C 切换相机，B 切换云端参考，Q 退出。[完整操作、凭证和训练说明](docs/setup.zh-CN.md)。

## 实现边界与后续

仅识别 `0–9/A–Z/a–z`，没有中文、标点或连续手写端到端序列模型。分割、排版和纠错依赖启发式，可能切错、合错或误改专名。

当前训练代码以种子 42 将互不重叠的训练集和验证集按 90/10 划分，并为数据加载进程设置种子。验证阶段关闭随机增强。发布的历史权重早于这次修订，旧曲线无法反映修订后的效果。权重缺失或不兼容时，桌面程序会提示错误并停止初始化。

## 归属与许可

仓库由 **刘超然 / Chaoran Liu** 维护。源码展示 CNN、图像处理、解码和界面的整合；个人与团队的细分贡献尚无独立记录，不据此扩张为全部原创算法。

应用代码见 [MIT 许可证](LICENSE)；PyTorch、torchvision、OpenCV、EMNIST 数据及百度服务分别遵循各自条件。[技术说明](docs/technical-notes.zh-CN.md) · [部署指南](docs/setup.zh-CN.md)
