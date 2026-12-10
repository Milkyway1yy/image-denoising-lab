"""汇总两个已完成的改进实验，不修改模型或重跑评价。"""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def main():
    long=json.loads((ROOT/"outputs/lesson_09_long_training/metrics.json").read_text())
    cal=json.loads((ROOT/"outputs/lesson_10_bn_calibration/metrics.json").read_text())
    l={r["sigma"]:r for r in long["summary"]}
    c={r["sigma"]:r for r in cal["summary"]}
    lines=["| σ | 输入 | 高斯滤波 | 旧混合900步 | 混合9000步 | 混合9000步＋BN重估 |",
           "| --- | --- | --- | --- | --- | --- |"]
    fixed_lines=["| σ | 旧固定900步 | 固定9000步 | 固定9000步＋BN重估 |",
                 "| --- | --- | --- | --- |"]
    ssim_lines=["| σ | 混合9000步 | 混合9000步＋BN重估 | 重估后超过输入的图片数（按PSNR） |",
                "| --- | --- | --- | --- |"]
    for s in c:
        inp='∞' if l[s]['input']['psnr_db'] is None else f"{l[s]['input']['psnr_db']:.2f}"
        lines.append(f"| {s} | {inp} | {l[s]['gaussian']['psnr_db']:.2f} | {l[s]['old_mixed']['psnr_db']:.2f} | {l[s]['mixed']['psnr_db']:.2f} | {c[s]['cal_mixed']['psnr_db']:.2f} |")
        fixed_lines.append(f"| {s} | {l[s]['old_fixed']['psnr_db']:.2f} | {l[s]['fixed']['psnr_db']:.2f} | {c[s]['cal_fixed']['psnr_db']:.2f} |")
        ssim_lines.append(f"| {s} | {c[s]['raw_mixed']['ssim']:.4f} | {c[s]['cal_mixed']['ssim']:.4f} | {c[s]['mixed_better_than_input_images']}/40 |")
    weak=c[5]
    gain25=c[25]['cal_mixed']['psnr_db']-l[25]['old_mixed']['psnr_db']
    gain50=c[50]['cal_mixed']['psnr_db']-l[50]['old_mixed']['psnr_db']
    note=f"""# DnCNN 改进结果：延长训练与 BatchNorm 统计量重估

本轮完成两项实验：先将固定与混合噪声模型从900步扩展到9000步，再针对混合组弱噪声退步，做一次仅用训练数据重估BatchNorm统计量的对照。以下全部是同一40张验证图的结果，尚无新版独立测试或多训练种子复验。

## 结果概览

混合模型在σ=25的平均PSNR由旧版 **{l[25]['old_mixed']['psnr_db']:.2f}** 变化为训练9000步并重估BN后的 **{c[25]['cal_mixed']['psnr_db']:.2f} dB**（{gain25:+.2f}）；σ=50由 **{l[50]['old_mixed']['psnr_db']:.2f}** 变化为 **{c[50]['cal_mixed']['psnr_db']:.2f} dB**（{gain50:+.2f}）。弱噪声σ=5的训练后退步及重估后结果均列在下表，避免只报告改善项。

σ=5的混合模型在重估后为34.54dB，超过旧版32.95dB，也超过输入平均34.15dB；但只有20/40张图片比输入更好，弱噪声损害仍未消除。固定模型σ=25则是重估前28.04dB、重估后27.98dB，小幅下降。因此保留所有版本；实际针对固定σ=25使用时，当前验证结果支持保留未经重估的9000步固定模型作为候选。跨强度使用时，重估后的混合模型更值得进入后续复验。

上述候选选择基于验证结果；严格比较训练噪声分布时，应在相同统计量处理方式下比较两组，不把“固定组不重估、混合组重估”的差异全部归因于训练噪声分布。

### 混合噪声模型：平均PSNR / dB

{chr(10).join(lines)}

### 固定σ=25模型：平均PSNR / dB

{chr(10).join(fixed_lines)}

### 混合噪声模型：平均SSIM与逐图检查

{chr(10).join(ssim_lines)}

![统计量重估前后](outputs/lesson_10_bn_calibration/calibration_curves.png)

## 第一项改进：更长的训练计划

保持360张训练图、40张验证图、网络、初始化和配对数据流；两组重新从相同初始化训练200轮，各9000步。学习率为0.001，在5400、7200步之后各乘0.5。旧版的下降点是540、720步，因此与旧版的比较同时改变了预算和学习率时间安排。

相同清晰图块与标准噪声直接供两组使用，每组共72000个图块样本。第一批固定噪声损失复现旧版，第900步时数据随机状态也与旧版匹配。所有权重均以固定最终步数比较，没有根据验证指标各自挑最优checkpoint。

仅延长训练，σ=25分数提高到固定28.04、混合27.67dB。但混合模型在σ=5的PSNR从32.95降到27.88dB，说明延长训练并未全面改善泛化。固定模型在σ=35、50、75的分数也有所下降，属于本轮必须保留的负面结果。

混合模型在5400步出现σ=25验证骤降到23.18dB，6300步恢复到27.37dB。异常检查点的参数和统计量全部有限；原始检查点另存，尚未确定这次瞬时下降的具体原因。不能因为后续BN重估有效，就断言已经解释了训练中所有波动。

训练曾在7200步后停止，确认原进程已退出后，从保存的模型、优化器、调度器和随机数状态继续至9000步。没有改变实验设置；未额外做连续运行与恢复运行的逐位等价试验。详见[恢复记录](outputs/lesson_09_long_training/resume_note.json)。

## 第二项改进：只重估BatchNorm统计量

BatchNorm含有可训练的缩放/偏移参数，也保存中间特征的运行均值与方差；评价模式会使用这些统计量。[PyTorch官方说明](https://docs.pytorch.org/docs/2.14/generated/torch.nn.BatchNorm2d.html)

本次对照固定所有可训练参数，仅重新估计15层BN的运行均值、方差和批次数。设置在运行前固定：训练集随机40×40图块，每批32个，共200批、6400个图块；固定组仍加σ=25噪声，混合组仍逐图块采样Uniform[0,50)。两组共享清晰图块和标准噪声。重置统计量后使用`momentum=None`累计各等大小批次的统计量。

运行时不计算训练损失、不反向传播、不调用优化器。校验确认全部可训练参数的哈希前后完全一致，改变的状态只包含`running_mean`、`running_var`和`num_batches_tracked`。校准完成后再切回评价模式，使用同一验证输入比较。统计量计算没有使用验证图或测试图。

只尝试这一组预先写下的校准设置，没有按验证结果搜索批大小、批次数或动量。不过，这个实验的提出是受验证集弱噪声退步启发，仍属于验证集驱动的改进，不能描述成独立盲测。

## 亮度偏移的诊断

对每张图计算`误差 = 输出 − 原图`，再取这张图的平均误差。它描述整图平均亮度偏移。误差的均方可以分解为“平均误差的平方＋去均值后的误差方差”。这里只用该分解诊断，没有利用原图去修正输出或计算作弊分数。

σ=5时，混合模型逐图平均误差的绝对值，再在40张图上平均，重估前为 **{weak['raw_mixed']['absolute_mean_error']:.5f}**，重估后为 **{weak['cal_mixed']['absolute_mean_error']:.5f}**（0～1像素尺度）。逐图计算的“平均误差平方占MSE比例”平均值由 **{100*weak['raw_mixed']['squared_bias_fraction_of_mse']:.1f}%** 变化为 **{100*weak['cal_mixed']['squared_bias_fraction_of_mse']:.1f}%**。

重估前后只有BN统计量发生变化，因此输出和指标差异可归因于这次统计量替换。它能检验这些统计量是否影响当前模型的弱噪声表现；不能单凭这一组实验断言所有DnCNN的泛化问题都来自BN，或所有重新校准都会改善效果。

## 视觉对照

沿用前几课预先指定的同一张验证图和同一局部坐标。列依次为原图、输入、固定模型重估前/后、混合模型重估前/后；行σ依次为5、25、50、75。显示图才截断和量化，所有指标仍按原始浮点数组计算。

![局部对照](outputs/lesson_10_bn_calibration/detail_comparison.png)

## 已核对与尚未完成

已核对：新训练初始化与数据配对；旧900步分数重新复现；9000步最终权重重载；BN重估前后可训练参数完全相同；重估前模型分数复现；评价期间模型状态保持不变。两个实验均保存逐图PSNR、SSIM、协议、权重与图像数组。

本轮没有完成多训练种子实验、训练噪声方差匹配组或新版独立测试。两组训练噪声的平均方差仍不同。即使弱噪声平均分改善，也需检查具体图片数；σ=0输入就是原图，有误差的模型输出仍然构成损害。

下一项最有价值的检查是：在多个配对训练种子下，重复长训练和同一BN重估流程，确认改进不是单次偶然，然后在未参与调整的测试集上评价。第一版Set12结果保留为旧版历史记录，不代表这里的新模型。

## 文件与运行

- [长训练完整报告](IMPROVEMENT_REPORT.md)、[第一版报告](PROJECT_REPORT.md)
- [长训练代码](lesson_09_long_training.py)、[长训练评价](evaluate_long_training.py)
- [BN重估与诊断代码](lesson_10_bn_calibration.py)、[本汇总生成代码](build_improvement_summary.py)
- [BN实验协议](outputs/lesson_10_bn_calibration/protocol.json)、[参数核对记录](outputs/lesson_10_bn_calibration/audit.json)
- [最终双模型权重](outputs/lesson_10_bn_calibration/calibrated_pair.pt)、[完整指标](outputs/lesson_10_bn_calibration/metrics.json)、[逐图数据](outputs/lesson_10_bn_calibration/per_image.csv)

运行BN实验：`.venv/bin/python lesson_10_bn_calibration.py`。已有完整结果会保留；已有校准权重但尚无评价时会从该权重继续评价。运行汇总：`.venv/bin/python build_improvement_summary.py`，只读取已有记录，不改模型。
"""
    (ROOT/"IMPROVEMENT_SUMMARY.md").write_text(note)
    print(ROOT/"IMPROVEMENT_SUMMARY.md")


if __name__=="__main__":
    main()
