# DnCNN: noise generalization and BatchNorm calibration

固定噪声训练、混合噪声训练与 BatchNorm 统计重估的对照实验。

## 实验设置

17 层 DnCNN，64 个特征通道，残差噪声预测。Train400 按原图固定划分为 360 张训练图和 40 张验证图；BSD68 用于最终评测。训练使用 40×40 patch、随机旋转和翻转。

固定组使用 σ=25，混合组每张 patch 的 σ 从 [0,50) 均匀采样。两组共享初始化、干净 patch 和标准高斯噪声，每个模型训练 9000 步。BN 重估仅使用训练图，共200个批次；不更新可学习参数。

## 结果

三个训练种子上的 BSD68 平均 PSNR，单位 dB。± 为数据集均值在种子间的样本标准差。

| σ | 固定训练 | 混合训练 | 混合训练 + BN重估 |
|---|---:|---:|---:|
| 15 | 29.01 ± 0.18 | 30.44 ± 0.27 | 30.69 ± 0.09 |
| 25 | 28.52 ± 0.19 | 28.16 ± 0.16 | 28.29 ± 0.11 |
| 50 | 17.11 ± 0.51 | 24.73 ± 0.21 | 24.87 ± 0.20 |
| 75 | 12.60 ± 0.55 | 20.53 ± 0.67 | 20.68 ± 0.71 |

![Noise generalization](results/replication/replication_curves.png)

混合训练扩大了可用噪声范围，但在 σ=25 上略低于专用模型。BN 重估的收益依赖训练种子：σ=5 时，两个新增种子的增益分别约为 -0.03 和 +2.70 dB，不能认为它总能改善结果。

σ=75 超出混合训练范围。PSNR/SSIM 在原始浮点输出上计算，不截断、不量化、不裁边，不能与采用其他协议的论文数字直接比较。

## 代码

| 文件 | 功能 |
|---|---|
| `model.py` | DnCNN与残差恢复 |
| `data.py` | patch采样、增强与固定评价噪声 |
| `train.py` | 固定/混合噪声配对训练与断点恢复 |
| `calibrate.py` | 训练数据上的BN统计重估 |
| `evaluate.py` | BSD68逐图评测 |
| `metrics.py` | PSNR与SSIM协议 |
| `verify_results.py` | 已发布CSV与汇总统计核验 |

## 运行

```sh
pip install -r requirements.txt
python verify_results.py
python prepare_natural_data.py
python prepare_bsd68.py
python train.py --seed 2027 --out runs/seed-2027
python calibrate.py --checkpoint runs/seed-2027/final_pair.pt --out runs/seed-2027/calibrated.pt
python evaluate.py --raw runs/seed-2027/final_pair.pt --calibrated runs/seed-2027/calibrated.pt --out runs/seed-2027/evaluation
```

训练使用最终9000步模型，不根据BSD68选择检查点。恢复训练追加 `--resume`。默认单数据加载进程，以保存并恢复采样器随机状态。

## 记录与限制

数值来自既有完整实验，本次对公开逐图记录重新核验。2026为发现组，2027和2028为后续复验；三组汇总只作描述，不作为显著性检验。

本仓库将原课程结构整理为实验结构。模型和指标另有等价性检查；历史结果保持原样，不声称新入口已重新跑完全部历史实验。详情见 [实验记录](EXPERIMENTS.md)。

只研究灰度加性高斯噪声，每图一个噪声场，不能外推到真实相机噪声。部分图像仍会退步，平均收益不等于逐图改善。

参考：[DnCNN](https://arxiv.org/abs/1608.03981) · [作者代码与数据来源](https://github.com/cszn/DnCNN)
