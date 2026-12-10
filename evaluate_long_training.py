"""预先固定的长训练验证：复算旧模型，比较相同40张图与相同噪声。

运行 --prepare 先锁定评价计划；训练结束再不带参数运行。
不读取测试集；结果写入独立目录，不改第一版报告。
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from lesson_01_noise import to_display_image
from lesson_03_train import TrainDnCNN
from lesson_04_data import NaturalDenoisingDataset
from lesson_06_noise_sweep import SIGMAS, CROP, EXAMPLE_INDEX
from lesson_07_mixed_noise import model_hash
from lesson_08_final_test import scores, SSIM_OPTIONS

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"outputs/lesson_09_long_training"
METHODS = ["input", "gaussian", "old_fixed", "old_mixed", "fixed", "mixed"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(prepare=False):
    OUT.mkdir(parents=True, exist_ok=True)
    plan = {"split":"val", "images":40, "seed":1234, "sigmas":SIGMAS,
            "checkpoint":"final step9000; no checkpoint selection", "methods":METHODS,
            "psnr":"raw floats, peak1, float64 MSE, full-image per-image PSNR then arithmetic mean",
            "ssim":SSIM_OPTIONS, "gaussian":{"sigma":1.0,"radius":2,"mode":"reflect"},
            "qualitative":{"index":EXAMPLE_INDEX,"crop":list(CROP),"sigmas":[5,25,50,75]},
            "source_sha256":{p:sha(ROOT/p) for p in ["evaluate_long_training.py","lesson_08_final_test.py"]},
            "old_metrics_sha256":sha(ROOT/"outputs/lesson_07_mixed_noise/metrics.json"),
            "test_images_read":0}
    plan_path = OUT/"evaluation_plan.json"
    if plan_path.exists():
        assert json.loads(plan_path.read_text()) == plan, "Evaluation plan changed"
    else:
        plan_path.write_text(json.dumps(plan,indent=2))
    if prepare:
        print("Evaluation plan frozen before training completion.")
        return
    if (OUT/"metrics.json").exists():
        print("Saved evaluation exists; regenerate figures/report from those records.")
        finish(json.loads((OUT/"metrics.json").read_text()))
        return
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    checkpoint_path = OUT/"final_pair.pt"
    checkpoint_hash = sha(checkpoint_path)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert state["step"] == 9000
    assert state["protocol"]["manifest_sha256"] == sha(ROOT/"data/manifest.json")
    models = {k:TrainDnCNN().eval() for k in METHODS[2:]}
    models["fixed"].load_state_dict(state["models"]["fixed"])
    models["mixed"].load_state_dict(state["models"]["mixed"])
    for key,path in [("old_fixed","outputs/lesson_05_sigma25/latest.pt"),
                     ("old_mixed","outputs/lesson_07_mixed_noise/final.pt")]:
        old = torch.load(ROOT/path,map_location="cpu",weights_only=True)
        assert old["step"] == 900
        models[key].load_state_dict(old["model_state_dict"])
    before = {k:model_hash(m) for k,m in models.items()}
    data = NaturalDenoisingDataset("val",sigma=255,seed=1234)
    samples = [data[i] for i in range(len(data))]
    assert len(samples) == 40
    previous = json.loads((ROOT/"outputs/lesson_07_mixed_noise/metrics.json").read_text())
    rows, summary, examples = [], [], {}
    with torch.inference_mode():
        for sigma in SIGMAS:
            group = []
            for index,sample in enumerate(samples):
                clean = sample["clean"][0].numpy()
                noisy_tensor = sample["clean"]+sample["noise"]*(sigma/255.0)
                arrays = {"clean":clean,"input":noisy_tensor[0].numpy()}
                arrays["gaussian"] = gaussian_filter(arrays["input"].astype(np.float64),sigma=1.0,radius=2,mode="reflect")
                for key,model in models.items():
                    arrays[key] = model(noisy_tensor.unsqueeze(0))[0,0].numpy()
                for key in METHODS:
                    assert np.isfinite(arrays[key]).all()
                    r = {"sigma":sigma,"path":sample["path"],"method":key,**scores(clean,arrays[key])}
                    group.append(r)
                    rows.append(r)
                if index == EXAMPLE_INDEX and sigma in [5,25,50,75]:
                    examples[sigma] = {k:a.copy() for k,a in arrays.items()}
            item = {"sigma":sigma}
            for method in METHODS:
                g = [r for r in group if r["method"] == method]
                mean = float(np.mean([r["psnr_db"] for r in g]))
                item[method] = {"psnr_db":mean if math.isfinite(mean) else None,
                                "ssim":float(np.mean([r["ssim"] for r in g]))}
            prior = next(r for r in previous["summary"] if r["sigma"] == sigma)
            for method,old_key in [("old_fixed","fixed_mean_psnr_db"),("old_mixed","mixed_mean_psnr_db")]:
                assert abs(item[method]["psnr_db"]-prior[old_key]) < 1e-7
            if sigma:
                assert abs(item["input"]["psnr_db"]-prior["input_mean_psnr_db"]) < 1e-7
            for method in ["fixed","mixed"]:
                item[f"{method}_gain_vs_old"] = item[method]["psnr_db"]-item[f"old_{method}"]["psnr_db"]
                left = {r["path"]:r["psnr_db"] for r in group if r["method"] == method}
                for reference in [f"old_{method}","input","gaussian"]:
                    right = {r["path"]:r["psnr_db"] for r in group if r["method"] == reference}
                    item[f"{method}_better_than_{reference}_images"] = sum(left[p] > right[p] for p in left)
            summary.append(item)
            print(json.dumps(item),flush=True)
    assert before == {k:model_hash(m) for k,m in models.items()}
    assert checkpoint_hash == sha(checkpoint_path)
    with (OUT/"validation_per_image.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    sigma25 = next(r for r in summary if r["sigma"] == 25)
    for k in ["fixed","mixed"]:
        assert abs(sigma25[k]["psnr_db"]-state["history"][-1][f"{k}_val25"]) < 1e-7
    report = {"summary":summary,"checkpoint_sha256":checkpoint_hash,"checkpoint_step":9000,
              "old_results_reproduced":True,"states_unchanged_during_eval":True,"test_images_read":0,
              "scope":"validation, one paired training seed; extended budget and scaled LR schedule",
              "image_count":40,"rows":len(rows),"null_note":"sigma0 input PSNR is infinity"}
    save_examples(examples,samples[EXAMPLE_INDEX]["path"])
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    finish(report)


def save_examples(examples,path):
    keys = ["clean","input","old_fixed","fixed","old_mixed","mixed"]
    labels = ["Clean","Input","Fixed 900 (old)","Fixed 9000","Mixed 900 (old)","Mixed 9000"]
    canvas = Image.new("RGB",(1090,850),"white")
    draw = ImageDraw.Draw(canvas)
    for i,label in enumerate(labels):
        draw.text((10+i*180,10),label,fill="black")
    for row,(sigma,arrays) in enumerate(examples.items()):
        y = 40+row*200
        for col,key in enumerate(keys):
            image = to_display_image(arrays[key]).crop(CROP).resize((170,170),Image.Resampling.NEAREST)
            canvas.paste(image,(10+col*180,y))
            draw.text((10+col*180,y+174),f"sigma={sigma}",fill="black")
    canvas.save(OUT/"detail_comparison.png")
    (OUT/"example.json").write_text(json.dumps({"path":path,"crop_xyxy":list(CROP),"selection":"same preset example as lessons06/07"},indent=2))
    np.savez_compressed(OUT/"example_arrays.npz",**{f"s{s}_{k}":v for s,a in examples.items() for k,v in a.items()})


def finish(report):
    os.environ.setdefault("MPLCONFIGDIR",str(ROOT/".mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    history = json.loads((OUT/"history.json").read_text())
    fig,axes = plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    colors = {"fixed":"#376eb9","mixed":"#148565"}
    for key in ["fixed","mixed"]:
        points = [r for r in history if f"{key}_val25" in r]
        axes[0].plot([r["step"] for r in points],[r[f"{key}_val25"] for r in points],"o-",color=colors[key],label=key)
        for old,style in [(False,"-"),(True,"--")]:
            method = f"old_{key}" if old else key
            axes[1].plot(SIGMAS,[r[method]["psnr_db"] for r in report["summary"]],style,
                         color=colors[key],label=f"{key}: {'old 900' if old else '9000'}")
    axes[1].plot(SIGMAS,[r["gaussian"]["psnr_db"] for r in report["summary"]],":",color="#ad7c31",label="Gaussian filter")
    axes[0].set(xlabel="Training steps",ylabel="Mean PSNR (dB)",title="Validation sigma25; new LR schedule")
    axes[1].set(xlabel="Evaluation sigma",ylabel="Mean PSNR (dB)",title="Same 40 validation images and noise")
    for ax in axes:
        ax.legend(fontsize=8); ax.grid(alpha=0.2); ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Longer paired training | one seed | validation only",fontsize=12)
    fig.savefig(OUT/"improvement_curves.png",dpi=180)
    fig.savefig(OUT/"improvement_curves.pdf")
    plt.close(fig)
    make_report(report,history)


def make_report(report,history):
    table = ["| σ | 固定900步（旧） | 固定9000步 | 变化 | 混合900步（旧） | 混合9000步 | 变化 |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    ssim_table = ["| σ | 输入 | 高斯滤波 | 固定9000步 | 混合9000步 |", "| --- | --- | --- | --- | --- |"]
    for r in report["summary"]:
        table.append(f"| {r['sigma']} | {r['old_fixed']['psnr_db']:.2f} | {r['fixed']['psnr_db']:.2f} | {r['fixed_gain_vs_old']:+.2f} | {r['old_mixed']['psnr_db']:.2f} | {r['mixed']['psnr_db']:.2f} | {r['mixed_gain_vs_old']:+.2f} |")
        ssim_table.append(f"| {r['sigma']} | "+" | ".join(f"{r[k]['ssim']:.4f}" for k in ["input","gaussian","fixed","mixed"])+" |")
    s25 = next(r for r in report["summary"] if r["sigma"] == 25)
    early = next(r for r in history if r["step"] == 900)
    audit = json.loads((OUT/"training_audit.json").read_text())
    findings = []
    for s in [5,25,50,75]:
        r = next(r for r in report["summary"] if r["sigma"] == s)
        delta = r["mixed"]["psnr_db"]-r["gaussian"]["psnr_db"]
        findings.append(f"- σ={s}：混合模型 PSNR {r['mixed']['psnr_db']:.2f} dB；相对高斯滤波 {delta:+.2f} dB；比输入更好的图为 {r['mixed_better_than_input_images']}/40；比旧混合模型更好的图为 {r['mixed_better_than_old_mixed_images']}/40。")
    text = f"""# 第二版实验：延长 DnCNN 配对训练

本轮从相同随机初始化重新训练固定σ=25与混合Uniform[0,50)两组模型，各9000步。全部结果来自同一40张验证图；没有读取Set12或新测试图。第一版独立测试和报告保留不变。

## 主要结果

σ=25时固定模型从旧版26.83提高/变化为 **{s25['fixed']['psnr_db']:.2f} dB**（{s25['fixed_gain_vs_old']:+.2f}）；混合模型从26.12变化为 **{s25['mixed']['psnr_db']:.2f} dB**（{s25['mixed_gain_vs_old']:+.2f}）。正值代表改善，负值代表下降。最终状态统一取9000步，没有根据验证结果另选最佳权重。

{chr(10).join(table)}

![训练曲线和噪声强度对照](outputs/lesson_09_long_training/improvement_curves.png)

{chr(10).join(findings)}

不同σ必须逐项解读，不能由σ=25的提升推出所有噪声条件都改善。σ=0输入本身就是原图，任何有误差的输出都劣于直接保留原图。

## 实验控制与解释范围

- 360张训练图、40张验证图、17层64通道DnCNN、40×40图块、batch8、Adam、初始学习率0.001保持不变。
- 200轮×45步=9000步；学习率在第120、160轮结束后乘0.5。旧版是20轮，第12、16轮后下降，因此旧版与新版比较同时改变了训练预算和学习率时间安排。
- 初始化种子2026、数据种子1234、顺序种子2026、混合强度种子707与旧版相同。每个批次的同一清晰图块和同一标准噪声直接供两组共用，共配对9000批。
- 初始模型哈希和第一批固定噪声损失复现旧版；第900步时，数据、顺序、强度抽样随机状态与旧版对应状态一致。72000个混合强度样本均值{audit['sigma_mean']:.4f}、均方{audit['sigma_mean_square']:.4f}。
- 两组平均噪声方差仍不相同；本轮没有增加方差匹配组，也没有做多训练种子复验。

同一新版训练过程中，第900步的σ=25验证分数为固定 **{early['fixed_val25']:.2f}**、混合 **{early['mixed_val25']:.2f}**；第9000步为固定 **{s25['fixed']['psnr_db']:.2f}**、混合 **{s25['mixed']['psnr_db']:.2f}**。这组记录展示按预设学习率计划继续训练后的变化，不能称为只改变步数且其他训练过程不变的独立因果试验。

训练及过程验证实测用时约{audit['elapsed_seconds']/60:.1f}分钟。CPU2线程，未使用云端服务。每10轮原子保存模型、优化器、学习率调度器和全部相关随机数状态；重新运行训练脚本可以从已保存的完整轮末恢复。

## 评价与核对

每张验证图使用固定标准噪声，不同强度只缩放；新旧模型接收完全相同输入。本轮重新运行了旧模型，8个强度的平均PSNR均复现旧版记录。最终权重重载后的σ=25分数与训练日志一致，评估前后模型状态不变。

PSNR按原始浮点数组、float64误差、峰值1、整幅图计算后逐图平均。SSIM参数与第一版一致：data_range=1、11×11高斯窗口、sigma1.5、总体协方差，有效窗口中心平均。计算指标前不截断、不量化；PNG仅作展示。高斯滤波仍用空间sigma1、radius2、reflect边界，未因结果调参。

### SSIM

{chr(10).join(ssim_table)}

逐图CSV包括全部6种方法×8个强度×40张图，共1920行，可核对平均分以及改善图片数。

## 预设局部对比

沿用第六、七课验证集第二张图片和同一裁剪区域，不根据本轮效果换图。列为原图、输入、旧固定、新固定、旧混合、新混合；行的σ依次为5、25、50、75。

![局部对比](outputs/lesson_09_long_training/detail_comparison.png)

## 本轮完成状态与下一步

已完成：两组9000步训练、过程验证、旧结果复算、相同噪声下的PSNR/SSIM对照、权重与记录保存。结果是验证集上的改进研究，不能表述为新的独立测试结论；也没有多随机种子稳定性证据。

下一步应先判断训练后段是否趋稳，再预先确定重复实验设置，进行多种子配对复验；最终再用未参与调整的测试数据评价。已有Set12测试分数不能冒充新版模型的分数。

## 文件

- [训练代码](lesson_09_long_training.py)、[评价与报告代码](evaluate_long_training.py)
- [冻结训练协议](outputs/lesson_09_long_training/protocol.json)、[冻结评价计划](outputs/lesson_09_long_training/evaluation_plan.json)
- [训练核对](outputs/lesson_09_long_training/training_audit.json)、[训练历史](outputs/lesson_09_long_training/history.json)
- [最终双模型权重](outputs/lesson_09_long_training/final_pair.pt)、[第900步双模型权重](outputs/lesson_09_long_training/step900_pair.pt)
- [指标汇总](outputs/lesson_09_long_training/metrics.json)、[逐图结果](outputs/lesson_09_long_training/validation_per_image.csv)
- [第一版项目报告](PROJECT_REPORT.md)

运行顺序：`.venv/bin/python lesson_09_long_training.py`，完成后运行 `.venv/bin/python evaluate_long_training.py`。训练完成时重跑会保留结果；评价已有记录时只重建图表与本报告。
"""
    (ROOT/"IMPROVEMENT_REPORT.md").write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare",action="store_true")
    main(parser.parse_args().prepare)
