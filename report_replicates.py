"""汇总三次独立训练的均值、样本标准差及配对差；不把图片当训练重复。"""
import csv
import json
import os
from pathlib import Path

import numpy as np

from lesson_11_replicates import ROOT,OUT

SEEDS=[2026,2027,2028]
KINDS=["fixed_raw","fixed_cal","mixed_raw","mixed_cal"]
SIGMAS=[0,5,10,15,25,35,50,75]


def stats(values):
    a=np.asarray(values,dtype=np.float64)
    assert len(a)==3 and np.isfinite(a).all()
    return {"mean":float(a.mean()),"sd":float(a.std(ddof=1)),"values":a.tolist()}


def main():
    reports={seed:json.loads((OUT/f"seed_{seed}/evaluation/metrics.json").read_text()) for seed in SEEDS}
    lookup={(seed,r["split"],r["sigma"]):r for seed,rep in reports.items() for r in rep["summary"]}
    assert all(rep["weights_and_states_unchanged"] for rep in reports.values())
    summary=[]
    for split in ["val","bsd68"]:
        for sigma in SIGMAS:
            row={"split":split,"sigma":sigma}
            for method in ["input","gaussian"]+KINDS:
                row[method]={}
                for metric in ["psnr_db","ssim"]:
                    values=[lookup[seed,split,sigma][method][metric] for seed in SEEDS]
                    row[method][metric]=None if values[0] is None else stats(values)
                    if method in ["input","gaussian"] and values[0] is not None:
                        assert max(values)-min(values)<1e-10
            for kind in ["fixed","mixed"]:
                deltas=[lookup[seed,split,sigma][f"{kind}_cal_gain_db"] for seed in SEEDS]
                row[f"{kind}_calibration_delta_db"]={**stats(deltas),"positive_seeds":sum(d>0 for d in deltas),
                                                    "positive_new_seeds":sum(d>0 for d in deltas[1:])}
                row[f"{kind}_better_input_counts"]=[lookup[s,split,sigma][f"{kind}_cal_better_than_input_images"] for s in SEEDS]
            row["mixed_minus_fixed_raw_db"]=stats([lookup[s,split,sigma]["mixed_raw"]["psnr_db"]-lookup[s,split,sigma]["fixed_raw"]["psnr_db"] for s in SEEDS])
            row["mixed_minus_fixed_cal_db"]=stats([lookup[s,split,sigma]["mixed_cal"]["psnr_db"]-lookup[s,split,sigma]["fixed_cal"]["psnr_db"] for s in SEEDS])
            summary.append(row)
    aggregate={"summary":summary,"seeds":SEEDS,"discovery_seed":2026,"new_seeds":[2027,2028],
               "sd_definition":"sample SD across three dataset means, ddof=1; descriptive, not confidence interval",
               "no_significance_claim":True,"noise_realizations_per_image":1,
               "new_test_dataset":"BSD68,68 images; no test-driven model or protocol changes",
               "rows_per_seed":{str(s):reports[s]["rows"] for s in SEEDS}}
    (OUT/"aggregate_metrics.json").write_text(json.dumps(aggregate,indent=2,allow_nan=False))
    flat=[]
    for row in summary:
        for method in KINDS:
            flat.append({"split":row["split"],"sigma":row["sigma"],"method":method,
                         **{f"{metric}_{k}":row[method][metric][k] for metric in ["psnr_db","ssim"] for k in ["mean","sd"]}})
    with (OUT/"aggregate_metrics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    plot(summary,lookup)
    plot_training()
    write_report(summary,lookup)
    from verify_replication_outputs import main as verify_outputs
    verify_outputs()
    marker='<!-- lesson-11-completed -->'
    readme=ROOT/'README.md'
    content=readme.read_text().split(marker)[0].rstrip()
    content+=f'''\n\n{marker}
本轮已完成新增两组9000步配对训练、BN重估，以及三组模型在40张验证图和68张BSD68测试图上的完整评价。共15552条逐图评价记录（包含各组重复计算的相同输入与高斯滤波参照），并非15552张独立图片。逐图均值、跨训练标准差、保存示例和文件校验均通过核对。

完整结果见 [多种子复验与BSD68测试报告](REPLICATION_REPORT.md)，代码说明见 [第十一课讲解](LESSON_11_EXPLAINED.md)。σ=5时，两个新种子的BN重估测试增益分别为{lookup[2027,'bsd68',5]['mixed_cal_gain_db']:+.2f}、{lookup[2028,'bsd68',5]['mixed_cal_gain_db']:+.2f} dB。结论应结合各噪声强度和逐图改善数量，不能将第一次发现的增益当成每次训练的保证。

作为合成灰度高斯去噪的进组准备项目，本阶段已完成训练、对照、改进、复验、新测试及报告的完整流程。论文完整训练预算、真实相机噪声和更多独立重复仍不在本阶段完成范围内。
'''
    if '<!-- latest-results -->' not in content:
        content=content.replace('# DnCNN 学习项目\n\n',
            '# DnCNN 学习项目\n\n<!-- latest-results -->\n最新成果：[多种子复验与BSD68测试报告](REPLICATION_REPORT.md)；[本轮代码讲解](LESSON_11_EXPLAINED.md)。前八课保留短预算教学版本，第九至十一课记录长训练、BN重估与独立复验。\n\n',1)
    readme.write_text(content)
    print(ROOT/"REPLICATION_REPORT.md")


def fmt(value,digits=2):
    if value is None:return "∞"
    return f"{value['mean']:.{digits}f} ± {value['sd']:.{digits}f}"


def table(summary,split,metric):
    rows=["| σ | 固定原始 | 固定重估BN | 混合原始 | 混合重估BN |","| --- | --- | --- | --- | --- |"]
    for r in summary:
        if r["split"]==split:
            rows.append(f"| {r['sigma']} | "+" | ".join(fmt(r[k][metric],2 if metric=="psnr_db" else 4) for k in KINDS)+" |")
    return "\n".join(rows)


def write_report(summary,lookup):
    by={(r["split"],r["sigma"]):r for r in summary}
    weak=by['bsd68',5]
    new_deltas=weak['mixed_calibration_delta_db']['values'][1:]
    weak_interpretation=(
        '两个新增种子在σ=5测试上都出现了正增益，但两次复验仍不足以证明普遍有效。'
        if all(x>0 for x in new_deltas) else
        '“σ=5时BN重估一定提高PSNR”没有在两个新增种子上同时得到支持。应将其理解为需要验证效果的统计量修复步骤，不能承诺每次训练都会获益。')
    weak_results='；'.join(
        f"{s}组 {lookup[s,'bsd68',5]['mixed_raw']['psnr_db']:.2f}→{lookup[s,'bsd68',5]['mixed_cal']['psnr_db']:.2f} dB（{lookup[s,'bsd68',5]['mixed_cal_gain_db']:+.2f}）"
        for s in [2027,2028])
    extreme_wins=[lookup[s,'bsd68',75]['mixed_cal']['psnr_db']>lookup[s,'bsd68',75]['gaussian']['psnr_db'] for s in SEEDS]
    deltas=["| 数据 | σ | 2026：发现组 | 2027：新复验 | 2028：新复验 | 三组平均 ± SD | 新复验改善组数 |",
            "| --- | --- | --- | --- | --- | --- | --- |"]
    for split in ["val","bsd68"]:
        for sigma in [0,5,10,15,25,35,50,75]:
            r=by[split,sigma]["mixed_calibration_delta_db"]
            deltas.append(f"| {split} | {sigma} | "+" | ".join(f"{v:+.2f}" for v in r["values"])+f" | {r['mean']:+.2f} ± {r['sd']:.2f} | {r['positive_new_seeds']}/2 |")
    individual=["| 数据 | σ | seed | 混合原始PSNR | 混合重估PSNR | 重估后优于输入的图片数 |",
                "| --- | --- | --- | --- | --- | --- |"]
    for split in ["val","bsd68"]:
        for sigma in [5,25,50,75]:
            for seed in SEEDS:
                r=lookup[seed,split,sigma]
                individual.append(f"| {split} | {sigma} | {seed} | {r['mixed_raw']['psnr_db']:.2f} | {r['mixed_cal']['psnr_db']:.2f} | {r['mixed_cal_better_than_input_images']}/{r['images']} |")
    highlights=[]
    for sigma in [5,25,50,75]:
        r=by['bsd68',sigma];d=r['mixed_calibration_delta_db']
        highlights.append(f"- σ={sigma}：混合模型重估后测试PSNR为 {fmt(r['mixed_cal']['psnr_db'])} dB；相对同一模型重估前的配对变化为 {d['mean']:+.2f} ± {d['sd']:.2f} dB；两个新训练种子中 {d['positive_new_seeds']}/2 个改善。高斯滤波参照为 {r['gaussian']['psnr_db']['mean']:.2f} dB。")
    baseline=["| σ | BSD68输入PSNR | BSD68高斯滤波PSNR | BSD68输入SSIM | BSD68高斯滤波SSIM |",
              "| --- | --- | --- | --- | --- |"]
    for sigma in SIGMAS:
        r=by['bsd68',sigma]
        v='∞' if r['input']['psnr_db'] is None else f"{r['input']['psnr_db']['mean']:.2f}"
        baseline.append(f"| {sigma} | {v} | {r['gaussian']['psnr_db']['mean']:.2f} | {r['input']['ssim']['mean']:.4f} | {r['gaussian']['ssim']['mean']:.4f} |")
    histories={2026:json.loads((ROOT/"outputs/lesson_09_long_training/history.json").read_text())}
    for s in [2027,2028]:histories[s]=json.loads((OUT/f"seed_{s}/history.json").read_text())
    train_table=["| seed | 固定900步 | 固定9000步 | 混合900步 | 混合9000步 |","| --- | --- | --- | --- | --- |"]
    for seed,h in histories.items():
        early=next(r for r in h if r['step']==900);late=next(r for r in h if r['step']==9000)
        train_table.append(f"| {seed} | {early['fixed_val25']:.2f} | {late['fixed_val25']:.2f} | {early['mixed_val25']:.2f} | {late['mixed_val25']:.2f} |")
    report=f"""# DnCNN 多随机种子复验与 BSD68 独立测试

已完成三组配对训练的评价：2026为此前发现性实验，2027、2028为本轮按固定规则新增的前瞻复验。每组包含固定σ=25和混合Uniform[0,50)两个9000步模型，并分别保留BN统计量重估前后版本。新两组训练过程中没有根据验证分数修改学习率、预算或校准规则。

本报告的测试结果来自此前未参与本项目模型调整的BSD68，共68张图。所有模型训练、校准完成并锁定权重校验值后才开始评价。原有40张验证图用于核对旧结果和描述稳定性，不与BSD68混合统计。

## 主要测试结果

轻噪声σ=5的两次新增复验：{weak_results}。{weak_interpretation}

包括发现组的三组σ=5分数，重估前跨训练标准差为{weak['mixed_raw']['psnr_db']['sd']:.2f} dB，重估后为{weak['mixed_cal']['psnr_db']['sd']:.2f} dB。这个变化只描述本轮三组结果的离散程度，不是对所有未来训练的保证；发现组此前参与过方法选择。

{chr(10).join(highlights)}

在专门的σ=25条件下，固定原始模型为{fmt(by['bsd68',25]['fixed_raw']['psnr_db'])} dB，混合原始模型为{fmt(by['bsd68',25]['mixed_raw']['psnr_db'])} dB。这是相同预算下的原始版本比较，噪声分布的平均方差未匹配。

σ=75超出混合训练范围。重估后的混合模型在该条件下有{sum(extreme_wins)}/3组测试平均PSNR超过高斯滤波，其中新增复验为{sum(extreme_wins[1:])}/2组。这个参照比较与“BN重估前后是否改善”是两个不同问题。

“平均±SD”中的SD是三个独立训练所得数据集平均分之间的样本标准差（ddof=1），不是置信区间，也不是68张图片分数的标准差。三次训练不足以得出统计显著性结论。由于2026曾用于发现问题，两个新种子的结果另外列出，避免把发现组当成三个全新验证中的一个。

![验证与独立测试曲线](outputs/lesson_11_replicates/replication_curves.png)

## 固定实验设置

网络、数据划分和预算沿用上轮：17层灰度DnCNN、64隐藏通道、360张训练图、40×40图块、batch8、200轮×45步=9000步。Adam初始学习率0.001，第120、160轮结束后减半。均取最终9000步，不挑选各自最好的一轮。

| 组别 | 初始化种子 | 训练图块/噪声种子 | 顺序种子 | 混合σ种子 |
| --- | --- | --- | --- | --- |
| 发现组2026 | 2026 | 1234 | 2026 | 707 |
| 新复验2027 | 2027 | 1235 | 2027 | 708 |
| 新复验2028 | 2028 | 1236 | 2028 | 709 |

每一组内部，两种模型共享完全相同的初始化、清晰图块和标准高斯噪声，优化器独立；组与组之间改变上述训练随机序列。固定组的σ²=625，混合分布E[σ²]=833.33，平均噪声能量不匹配的限制仍然存在。

BN重估沿用相同实现和设置：每批32个训练图块，共200批，使用固定公共校准随机序列（数据8926、顺序8927、强度8928）。不反向传播，不改变任何可训练参数，只重估运行均值、方差和批次数。校准输入仅来自训练集；验证图和BSD68均未用于更新统计量。这轮只检验训练随机性的影响，没有重复不同校准随机序列。

## 新测试数据与评价

BSD68下载自[DnCNN作者仓库](https://github.com/cszn/DnCNN/tree/master/testsets/BSD68)，保存原始清单、Git blob校验、文件SHA256和解码灰度像素SHA256。68张完整灰度图与现有训练、验证、Set12无完全相同的解码图；尚未做近重复、裁剪同源或场景身份审核。

噪声由每图路径与固定种子1234产生。所有训练种子、所有模型使用同一带噪输入，各σ共享同一标准噪声场并缩放。每张图每个强度只有一个噪声实现，不能据此衡量噪声抽样的全部波动。

PSNR：原始浮点数组，float64均方误差，峰值1，整幅图计算后逐图平均。SSIM：data_range=1、11×11高斯窗口、sigma1.5、总体协方差，按有效窗口中心平均。计算指标前没有截断或量化，PNG仅用于显示。高斯滤波参数仍为固定空间sigma1、radius2、reflect边界，未按测试结果调参。

## BSD68：PSNR / dB，三组均值 ± 样本SD

{table(summary,'bsd68','psnr_db')}

## BSD68：SSIM，三组均值 ± 样本SD

{table(summary,'bsd68','ssim')}

### 同一输入的简单参照

{chr(10).join(baseline)}

## BN重估的配对效应

每个数都是“同一训练模型重估后减去重估前”的PSNR，正值为改善，负值为退步。应先检查两个新增种子是否同方向，再看包括发现组在内的描述性均值。不能把跨种子的不同模型任意相减来代表校准效果。

{chr(10).join(deltas)}

### 各组关键条件与逐图改善数量

{chr(10).join(individual)}

## 验证集结果与训练过程

下表与第一版Set12分数不是同一个数据集，不应直接比较大小。发现组2026的全部验证分数已重新计算，并要求复现第十课记录。

{table(summary,'val','psnr_db')}

同一长训练计划下，σ=25验证分数从第900步到第9000步的变化如下；这是继续优化的过程记录，不是只改变步数且其他历史完全一致的独立因果试验。

{chr(10).join(train_table)}

![训练过程中的验证分数](outputs/lesson_11_replicates/training_validation_curves.png)

曲线展示第900步起的全部验证记录，保留中途下降和恢复。验证波动本身不能证明具体成因，也未触发本轮预算或模型选择规则变化。训练期间发生过进程中断；恢复时加载模型、优化器、学习率与随机数状态。未单独验证与完全不中断运行的逐位等价性，已记录的恢复位置见[恢复日志](outputs/lesson_11_replicates/resume_log.json)。

## 预设测试案例

预先固定新种子2027、BSD68按文件名排序第一张图，统一中心96×96区域；不按好坏挑图。列依次为原图、输入、高斯滤波、固定原始模型、混合原始模型、混合重估模型。

在σ=5的这个预设案例中，固定25模型明显抹平了木雕纹理；混合模型保留得更多，重估前后的视觉差别较小。这个观察只针对展示案例，整体结论依据上面的全部68张图记录。

![sigma5](outputs/lesson_11_replicates/seed_2027/evaluation/bsd68_example_sigma5.png)

![sigma25](outputs/lesson_11_replicates/seed_2027/evaluation/bsd68_example_sigma25.png)

![sigma75](outputs/lesson_11_replicates/seed_2027/evaluation/bsd68_example_sigma75.png)

## 完成范围与限制

已完成：新增两对9000步训练、相同BN重估流程、三组原始/校准权重封存、40张验证图与68张新测试图评价、逐图记录、配对效应及跨训练种子波动。评价期间所有模型状态与文件校验值保持不变。

仍有限制：只有两个新增种子；发现组参与了此前方法选择；训练预算有限；每图一个噪声场；只研究合成灰度高斯噪声；没有噪声方差匹配组或真实相机噪声。σ=75超出混合训练强度范围。性能改善、图片级损害、原始与重估版本都完整保留，不能以平均分改善代替每张图都改善。

这轮新测试完成后，不根据BSD68结果继续修改本次模型再宣称首次独立测试。若后续产生新方法，应记录受该结果启发的开发过程，并再考虑新的独立验证。

## 文件

- [固定研究计划](outputs/lesson_11_replicates/study_plan.json)、[评价实现计划](outputs/lesson_11_replicates/evaluation_plan.json)、[测试前封存权重](outputs/lesson_11_replicates/sealed_weights.json)
- [训练入口](lesson_11_replicates.py)、[评价入口](evaluate_replicates.py)、[汇总入口](report_replicates.py)
- [BSD68数据清单](data/bsd68_manifest.json)、[汇总JSON](outputs/lesson_11_replicates/aggregate_metrics.json)、[汇总CSV](outputs/lesson_11_replicates/aggregate_metrics.csv)
- [2026逐图记录](outputs/lesson_11_replicates/seed_2026/evaluation/per_image.csv)、[2027逐图记录](outputs/lesson_11_replicates/seed_2027/evaluation/per_image.csv)、[2028逐图记录](outputs/lesson_11_replicates/seed_2028/evaluation/per_image.csv)
- [上一轮改进报告](IMPROVEMENT_SUMMARY.md)
- [本轮代码解释](LESSON_11_EXPLAINED.md)
- [结果完整性核对](outputs/lesson_11_replicates/completion_audit.json)：逐图记录、分组均值、跨种子标准差、示例数值与文件校验。

重新生成本报告：`.venv/bin/python report_replicates.py`。训练与评价保留已有结果，并可从已保存的完整轮末或评价块继续；同一个输出目录有进程锁，避免同时重复写入。
"""
    (ROOT/"REPLICATION_REPORT.md").write_text(report)


def plot(summary,lookup):
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.mplconfig'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for row,split in enumerate(['val','bsd68']):
        values=[r for r in summary if r['split']==split]
        for key,label,color,style in [('fixed_raw','Fixed raw','#376eb9','--'),('fixed_cal','Fixed BN recal.','#376eb9','-'),
                                       ('mixed_raw','Mixed raw','#148565','--'),('mixed_cal','Mixed BN recal.','#148565','-')]:
            axes[row,0].errorbar(SIGMAS,[r[key]['psnr_db']['mean'] for r in values],
                                yerr=[r[key]['psnr_db']['sd'] for r in values],label=label,color=color,linestyle=style,capsize=2)
        for seed,color in [(2026,'#888888'),(2027,'#a25bb4'),(2028,'#c68129')]:
            axes[row,1].plot(SIGMAS,[lookup[seed,split,s]['mixed_cal_gain_db'] for s in SIGMAS],
                             '--' if seed==2026 else 'o-',color=color,label=f'{seed} '+('discovery' if seed==2026 else 'new'),markersize=3)
        axes[row,0].set(title=f'{split}: mean +/- sample SD across 3 runs',ylabel='PSNR (dB)')
        axes[row,1].set(title=f'{split}: mixed-model BN recalibration effect',ylabel='Calibrated minus raw PSNR (dB)')
        axes[row,1].axhline(0,color='#555555',linewidth=0.8)
    for ax in axes.flat:
        ax.set_xlabel('Noise sigma');ax.grid(alpha=0.2);ax.legend(fontsize=7);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('9000-step paired DnCNN replications | 2 new training seeds | BSD68 held-out test',fontsize=12)
    fig.savefig(OUT/'replication_curves.png',dpi=160);fig.savefig(OUT/'replication_curves.pdf');plt.close(fig)


def plot_training():
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for seed,color in [(2026,'#888888'),(2027,'#a25bb4'),(2028,'#c68129')]:
        source=ROOT/'outputs/lesson_09_long_training/history.json' if seed==2026 else OUT/f'seed_{seed}/history.json'
        rows=[r for r in json.loads(source.read_text()) if r['step']>0 and 'fixed_val25' in r]
        for ax,kind in zip(axes,['fixed','mixed']):
            ax.plot([r['step'] for r in rows],[r[f'{kind}_val25'] for r in rows],
                    '--' if seed==2026 else 'o-',color=color,label=f'{seed} '+('discovery' if seed==2026 else 'new'),markersize=3)
            ax.set(title=f'{kind}: original BN statistics',xlabel='Training steps',ylabel='Validation PSNR at sigma25 (dB)')
    for ax in axes:
        for step in [5400,7200]:ax.axvline(step,color='#999999',linewidth=0.7,alpha=0.5)
        ax.grid(alpha=0.2);ax.legend(fontsize=8);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Validation checkpoints from step900 | final step9000 selected in advance',fontsize=11)
    fig.savefig(OUT/'training_validation_curves.png',dpi=160)
    fig.savefig(OUT/'training_validation_curves.pdf');plt.close(fig)


if __name__=='__main__':main()
