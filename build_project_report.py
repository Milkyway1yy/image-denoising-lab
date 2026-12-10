"""用已保存的最终测试记录生成报告；不重新评测或修改模型。"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/lesson_08_final_test"


def main():
    results = json.loads((OUT / "metrics.json").read_text())
    cases = json.loads((OUT / "cases.json").read_text())
    rows = list(csv.DictReader((OUT / "per_image.csv").open()))
    summary = {r["sigma"]: r for r in results["summary"]}
    def table(metric, digits):
        lines = ["| 噪声 σ | 带噪输入 | 高斯滤波 | 固定25 | 混合0～50 |", "| --- | --- | --- | --- | --- |"]
        for r in results["summary"]:
            values = ["∞" if r[k][metric] is None else f"{r[k][metric]:.{digits}f}" for k in ("input", "gaussian", "fixed", "mixed")]
            lines.append(f"| {r['sigma']} | " + " | ".join(values) + " |")
        return "\n".join(lines)
    case_text = []
    titles = ["预先指定的第一张测试图", "弱噪声下，相比输入损失最大的图", "σ=25 时，相比固定模型退步最大的图", "σ=75 时，混合模型 PSNR 最低的图"]
    for case, title in zip(cases, titles):
        scores = {r["method"]: float(r["psnr_db"]) for r in rows if int(r["sigma"]) == case["sigma"] and r["path"] == case["path"]}
        case_text.append(f"### {title}\n\n{Path(case['path']).name}，σ={case['sigma']}。输入、高斯滤波、固定模型、混合模型的 PSNR 分别为 " + "、".join(f"{scores[k]:.2f}" for k in ("input", "gaussian", "fixed", "mixed")) + f" dB。\n\n![{title}](outputs/lesson_08_final_test/{case['name']}.png)")
    ref = results["official_sigma25_reference"]
    report = f"""# DnCNN 灰度图像去噪：固定与混合噪声训练对照

实验版本：2026-10-16；Mac CPU；短预算教学研究项目。

## 研究问题与主要结论

固定 σ=25 训练的去噪网络，在测试噪声强度变化后表现如何？将训练强度改为每个图块独立采样 Uniform[0,50)，能否改善其他强度的表现，代价是什么？

两组都从随机初始化训练900步。在独立 Set12 测试集上，混合组在除 σ=25 外的7个已测强度上，平均 PSNR 和 SSIM 都高于固定组；σ=25 时，固定组领先 {abs(summary[25]['mixed_minus_fixed_psnr_db']):.2f} dB。这个结果支持本次短预算实验中的跨强度改善与目标强度性能取舍，不能推广为所有训练预算和数据上的规律。

σ=5 时混合组平均 PSNR 比输入高 {summary[5]['mixed']['psnr_db']-summary[5]['input']['psnr_db']:.2f} dB，但仅 {summary[5]['mixed_better_than_input_psnr_images']}/12 张图改善，仍有3张图受损。验证集该条件的混合组平均 PSNR 曾低于输入，说明不同图片集合上的均值可以不同，不能只凭一次均值声称消除了弱噪声损害。

## 方法和数据

带噪图 y=x+n。DnCNN 预测噪声 Rθ(y)，恢复图为 y−Rθ(y)，训练目标为预测噪声与真实添加噪声的均方误差。

网络为17层灰度 DnCNN：第一层卷积和 ReLU，中间15层卷积、BatchNorm、ReLU，最后一层卷积；隐藏通道64，共556,097个可训练参数。这里的实现复现了核心网络与残差学习方法，未复现论文完整训练流程和指标。

数据来自作者公开仓库的 Train400 与 Set12。Train400 以固定种子划分360张训练图和40张验证图，Set12 的12张图作为最终测试集。训练图180×180，训练时抽取40×40图块并旋转、翻转；验证和测试使用完整图。文件来源、划分和校验值保存在 [manifest](data/manifest.json)。跨划分的完全相同灰度像素检查通过；未进行近重复内容审核。

训练设置：每批8张，20轮，每轮45步，Adam 初始学习率0.001，在第12、16轮后乘0.5；CPU使用2线程。模型种子2026，数据种子1234，数据顺序种子2026；混合强度使用独立种子707。两组采用相同初始化、图片顺序、增强后图块、标准高斯噪声、网络和优化设置。

程序核对了全部900个配对批次，训练结束的数据随机数状态也与固定组匹配。混合组的7200个强度样本实际均值24.8296、均方826.2026，详见 [配对核对记录](outputs/lesson_07_mixed_noise/training_audit.json)。

**平均噪声方差并未保持一致。** 固定组 σ²=625，混合分布 E[σ²]=2500/3≈833.33。本实验改变的是完整训练噪声分布，不能把收益全部归因于强度种类增加。混合组没有将损失按噪声强度归一化；同等相对预测误差下，高强度样本可能贡献更大的绝对均方误差。

## 从验证到最终测试

验证集用于观察训练以及探索噪声变化。最终对照统一取两组第900步，不根据最终测试选择 checkpoint。固定组第900步恰好也是此前 σ=25 验证最优版本；混合组的过程验证仅作记录。

打开最终测试前，已保存 [测试协议](outputs/lesson_08_final_test/protocol.json)：8个强度、两组权重校验值、指标参数、简单滤波参数和案例选择规则。Set12 不参与训练或模型选择；此次测试后没有改参数、重训或挑选其他权重。测试前后模型状态与权重文件校验一致。

每张图使用一个由路径和种子确定的标准高斯噪声场；不同 σ 仅缩放同一个噪声场，各方法接收完全相同的输入。噪声强度以0～255尺度表示，实际加到0～1图像上时除以255。σ=0 表示原图输入；σ=75 超出混合训练强度范围，但噪声类型仍然是加性高斯噪声。

简单参照采用固定空间标准差1、半径2、reflect边界的5×5高斯滤波，未针对测试数据调参。这里的滤波空间标准差与添加噪声的 σ 是不同概念。它只是一种简单参照，不代表最强传统去噪方法。

## 评价方式

PSNR 使用 float64 均方误差、参考峰值1，完整图片不裁边。每张图独立计算 PSNR，再取算术平均；不是把所有图片像素合并后计算。SSIM 使用 scikit-image，data_range=1、11×11高斯窗口、窗口标准差1.5、总体协方差、K1=0.01、K2=0.03。SSIM 对有效窗口中心取平均，即边缘5像素不作为窗口中心。

指标输入均为未截断、未量化的原始浮点数组。PNG显示时才截断到0～1并量化；不能读取展示图重新算分来代替这里的协议。该协议与部分官方 uint8 测试流程不同，因此不把下表当成论文分数复现。

PSNR关注逐像素误差；SSIM比较局部亮度、对比度和结构。二者都需要干净参考图，通常越高越好，但排序可能不同。SSIM最高为1，也可能为负，不能简单理解成“正确像素百分比”。σ=0 输入与参考相同，PSNR为∞、SSIM为1；JSON中的对应 PSNR 用 null 表示，含义不是0。

## Set12 最终结果

下表均为12张测试图的逐图指标算术平均。

### PSNR / dB

{table('psnr_db', 2)}

### SSIM

{table('ssim', 4)}

![最终测试曲线](outputs/lesson_08_final_test/test_curves.png)

σ=25 时，混合组 PSNR {summary[25]['mixed']['psnr_db']:.2f} 高于高斯滤波 {summary[25]['gaussian']['psnr_db']:.2f}，但 SSIM {summary[25]['mixed']['ssim']:.4f} 低于滤波 {summary[25]['gaussian']['ssim']:.4f}。报告同时保留两项结果，不能仅用 PSNR 宣称其在所有意义下都更好。

σ=50、75 时，高斯滤波的平均 PSNR 和 SSIM 都超过混合模型。尤其 σ=75 时，混合组12/12张图的 PSNR 都低于高斯滤波。混合训练虽改善了相对于固定组的结果，但当前模型在强噪声下尚未超过这个简单参照。

### 作者预训练模型的额外参考

只在 σ=25 额外运行作者发布的 KAIR dncnn_25 权重，使用本报告相同浮点评价协议：PSNR **{ref['psnr_db']:.2f} dB**，SSIM **{ref['ssim']:.4f}**。这明显高于本次短训练模型，说明当前实现还有较大提升空间。

该权重由作者训练，训练预算和完整数据过程未在本项目中控制。它不是本项目从头训练的成果，也不是用来单独判断哪一个训练因素有效的等预算对照。已合并 BatchNorm 的部署结构与本项目含 BatchNorm 的训练结构分开加载。

## 局部案例与失败分析

第一张图在测试前指定。后三张图按测试前写下的最差分数规则，在测试完成后选出，用于诊断而非代表平均质量。所有局部统一取图像中心96×96，没有根据视觉效果改变位置；局部不一定恰好是整幅图误差最大的区域。每图上排为全图，下排为同位置放大，列依次为原图、带噪图、高斯滤波、固定模型、混合模型。

{chr(10).join(chr(10)+s+chr(10) for s in case_text)}

弱噪声失败说明“比固定模型更好”不等于“比输入更好”；σ=25 的失败呈现两种训练目标的取舍；σ=75 的最低分样例展示范围外条件下的剩余误差。是否存在平滑、伪影或纹理损失还需结合对应图像观察，不仅依据分数命名原因。

在所示09.png的肩部局部，高斯滤波和固定模型抹去了更多细微纹理，混合输出更接近输入，但整图PSNR仍低于输入。06.png飞机在σ=75时，固定模型保留大量颗粒，混合模型减轻了颗粒但仍有明显残留，高斯滤波更平滑，同时模糊了机身文字。这些视觉观察只针对展示的样例与局部。

## 结论边界与下一项实验

本项目完成了核心网络实现、作者权重推理、从头训练、受控噪声分布对照和独立测试报告。它是短预算教学复现与实验，不是论文完整复现，也没有提出新网络。

当前只有一对训练随机种子、每张测试图一个噪声实现、12张最终测试图；没有重复训练方差或统计显著性证据。900步训练可能尚未充分收敛，不能断言固定强度与混合强度模型在充分训练后仍保持相同差距。验证集和测试集均为合成灰度高斯噪声，不覆盖真实相机噪声、彩色图或JPEG退化。

后续优先设计多个配对训练种子、延长相同训练预算，并预先规定模型选择方式；如果要研究“强度多样性”的独立作用，还需匹配平均噪声方差。Set12 的结果已经看过，后续改进应标记为受既有测试结果启发，并尽可能保留另一个独立测试集，不能将反复调试后的 Set12 结果继续描述为首次盲测。

## 文件与运行说明

- [课程入口与逐课说明](README.md)
- [固定模型训练](lesson_05_baseline.py)、[混合模型训练](lesson_07_mixed_noise.py)、[最终测试代码](lesson_08_final_test.py)
- [固定模型权重](outputs/lesson_05_sigma25/latest.pt)、[混合模型权重](outputs/lesson_07_mixed_noise/final.pt)
- [测试汇总](outputs/lesson_08_final_test/metrics.json)、[逐图数据](outputs/lesson_08_final_test/per_image.csv)、[案例索引](outputs/lesson_08_final_test/cases.json)
- [曲线PDF](outputs/lesson_08_final_test/test_curves.pdf)、[依赖版本](requirements.txt)

现有环境中，在本项目目录运行 `.venv/bin/python lesson_08_final_test.py` 会检查协议，已有最终结果则保留。运行 `.venv/bin/python build_project_report.py` 仅从记录重新生成本文。前面的数据准备、训练命令见 README；训练脚本保护已有结果，不提供完整断点续训入口。重新做独立训练应使用新的实验输出目录，并相应指定权重引用，不覆盖本次记录。

依赖文件记录本机已安装版本；跨平台可安装性和逐位复现未验证。协议包含权重、清单和评测脚本 SHA256，可用于核对本次输入与实现版本。原始逐图 CSV 共有396条记录：4个主方法×8个强度×12张图，以及12条作者模型参考。

## 参考资料

- [作者 DnCNN 仓库与论文入口](https://github.com/cszn/DnCNN)
- [KAIR 官方实现](https://github.com/cszn/KAIR)、[本次使用的作者权重](https://github.com/cszn/KAIR/releases/download/v1.0/dncnn_25.pth)
- [scikit-image SSIM 参数说明](https://scikit-image.org/docs/stable/api/skimage.metrics.html#skimage.metrics.structural_similarity)

本项目代码、运行和报告由助手协助完成，用于逐步理解与复现实验。
"""
    (ROOT / "PROJECT_REPORT.md").write_text(report)
    print(ROOT / "PROJECT_REPORT.md")


if __name__ == "__main__":
    main()
