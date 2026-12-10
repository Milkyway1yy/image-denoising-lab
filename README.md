# Image Denoising Lab

**从噪声到结构 · A reproducible residual-learning experiment**

基于 D2L 中文 v2 知识的灰度图像去噪学习项目。比较原始噪声、3×3 均值滤波和小型 DnCNN 风格残差网络。

![Comparison](results/comparison.png)

每行一张测试图，四列依次为：干净图 / 带噪图 / 均值滤波 / 神经网络。显示值裁剪到 [0,1]。

## 运行

本机已经用 Python 3.9.6 / PyTorch 1.12.0 验证。已有 D2L 环境可直接使用；独立安装时执行：

```sh
python3.9 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v
```

这是匹配旧版 D2L 的参考环境，不宣称支持任意新版 Python。数据在本地生成，无需联网下载；模型权重不提交 Git，运行训练命令即可生成。

```sh
python experiment.py --epochs 15
python experiment.py --predict your_image.png --checkpoint results/model.pt --output prediction
```

预测支持灰度或彩色输入（统一转灰度），输出 denoised.png。演示网络在合成图形上训练，对真实照片效果没有保证。

## 实测结果

| Noise σ | Method | PSNR ↑ | SSIM ↑ |
|---|---|---:|---:|
| 15 | noisy | 24.74 | 0.742 |
| 15 | mean_filter | 21.34 | 0.755 |
| 15 | dncnn_small | 28.62 | 0.892 |
| 25 | noisy | 20.47 | 0.630 |
| 25 | mean_filter | 20.89 | 0.698 |
| 25 | dncnn_small | 26.28 | 0.843 |
| 50 | noisy | 15.00 | 0.446 |
| 50 | mean_filter | 19.30 | 0.586 |
| 50 | dncnn_small | 19.34 | 0.601 |

## 实验设计与局限

- 训练/验证/测试分别为 256/32/64 张独立随机生成的 32×32 几何图形，随机种子 1/2/3。
- 模型是 5 层、24 通道、无 BatchNorm 的简化残差网络，预测噪声后从输入中减去；不是论文原版 DnCNN 的完整复现。
- 训练噪声 σ=25/255，15 epochs，Adam，按验证集 MSE 选择权重；测试集只在训练后评估。
- 所有方法使用相同的测试噪声。PSNR 先逐图计算后取平均；SSIM 使用 7×7 均匀窗口，不等同于所有库的默认实现。
- σ=50 时优势明显缩小，展示噪声分布变化带来的泛化问题。没有多随机种子重复实验或真实图片基准。

原始记录：[metrics.json](results/metrics.json)。学习路线：[LEARNING.md](LEARNING.md)。

## 参考

- [D2L 中文 v2](https://zh-v2.d2l.ai/)
- [DnCNN paper](https://arxiv.org/abs/1608.03981)

代码为 AI 辅助实现的教学版本，MIT 许可；所有示例图形由本项目生成。
