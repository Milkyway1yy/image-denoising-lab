"""训练数据上的一次 BN 统计量重估对照；不更新可训练参数。

因第九课弱噪声退步而提出，属于验证集驱动的后续实验。
预先固定32张/批、200批、累积均值；不搜索设置，不读取测试集。
"""
import copy
import csv
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from lesson_01_noise import to_display_image
from lesson_03_train import TrainDnCNN
from lesson_04_data import NaturalDenoisingDataset
from lesson_06_noise_sweep import SIGMAS, CROP, EXAMPLE_INDEX
from lesson_07_mixed_noise import model_hash
from lesson_08_final_test import scores, SSIM_OPTIONS

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT/"outputs/lesson_09_long_training"
OUT = ROOT/"outputs/lesson_10_bn_calibration"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parameter_hash(model):
    h=hashlib.sha256()
    for name,tensor in model.named_parameters():
        h.update(name.encode()); h.update(tensor.detach().numpy().tobytes())
    return h.hexdigest()


def calibrate(models,protocol):
    path=OUT/"calibrated_pair.pt"
    if path.exists():
        saved=torch.load(path,map_location="cpu",weights_only=True)
        assert saved["protocol"]==protocol
        for k,m in models.items():
            m.load_state_dict(saved["models"][k]); m.eval()
        return saved["audit"]
    before={k:parameter_hash(m) for k,m in models.items()}
    original_states={k:copy.deepcopy(m.state_dict()) for k,m in models.items()}
    for m in models.values():
        m.train()
        layers=[x for x in m.modules() if isinstance(x,torch.nn.BatchNorm2d)]
        assert len(layers)==15
        for bn in layers:
            bn.reset_running_stats()
            bn.momentum=None  # 等大小批次的累积平均；不采用最近批次的指数滑动平均。
    data=NaturalDenoisingDataset("train",sigma=255,patch_size=40,seed=8926)
    loader=DataLoader(data,batch_size=32,shuffle=True,drop_last=True,num_workers=0,
                      generator=torch.Generator().manual_seed(8927))
    sigma_generator=torch.Generator().manual_seed(8928)
    batches=0
    start=time.perf_counter()
    with torch.no_grad():
        while batches<200:
            for batch in loader:
                clean,epsilon=batch["clean"],batch["noise"]
                sigmas=torch.rand((32,1,1,1),generator=sigma_generator)*50
                for key,noise in [("fixed",epsilon*(25/255.0)),("mixed",epsilon*(sigmas/255.0))]:
                    output=models[key].predict_noise(clean+noise)
                    assert torch.isfinite(output).all()
                batches+=1
                if batches%50==0:
                    print(f"BN calibration: {batches}/200 paired batches",flush=True)
                if batches==200:
                    break
    changed={}
    for key,m in models.items():
        assert parameter_hash(m)==before[key]
        changed[key]=[n for n,v in m.state_dict().items() if not torch.equal(v,original_states[key][n])]
        assert changed[key]
        assert all(n.endswith(("running_mean","running_var","num_batches_tracked")) for n in changed[key])
        for bn in m.modules():
            if isinstance(bn,torch.nn.BatchNorm2d):
                assert bn.num_batches_tracked.item()==200
                bn.momentum=0.1
        m.eval()
    audit={"parameter_hashes_unchanged":before,"changed_buffers":changed,"batches":batches,
           "patches_per_model":batches*32,"gradient_updates":0,"validation_images_used_for_statistics":0,
           "test_images_read":0,"calibration_seconds":time.perf_counter()-start}
    state={"models":{k:m.state_dict() for k,m in models.items()},"protocol":protocol,"audit":audit}
    tmp=path.with_suffix(".tmp"); torch.save(state,tmp); tmp.replace(path)
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2))
    return audit


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    protocol={"source_sha256":sha(SOURCE/"final_pair.pt"),"script_sha256":sha(Path(__file__)),
              "dependency_sha256":{p:sha(ROOT/p) for p in ["lesson_03_train.py","lesson_04_data.py","lesson_08_final_test.py"]},
              "manifest_sha256":sha(ROOT/"data/manifest.json"),
              "calibration_split":"train only", "batch_size":32,"batches":200,
              "data_seed":8926,"loader_seed":8927,"sigma_seed":8928,
              "bn_statistics":"reset; cumulative average with momentum=None; no parameter updates",
              "noise_distributions":{"fixed":25,"mixed":"Uniform[0,50) per patch"},
              "evaluation":{"split":"val","seed":1234,"sigmas":SIGMAS,"ssim":SSIM_OPTIONS,
                            "psnr":"same raw-float full-image per-image protocol as lesson09"},
              "diagnosis":"per-image mean error and squared-bias/MSE fraction; never correct output using ground truth",
              "scope":"single calibration setting; validation-driven follow-up to weak-noise regression; no new test",
              "display":{"index":EXAMPLE_INDEX,"crop":list(CROP),"sigmas":[5,25,50,75]}}
    p=OUT/"protocol.json"
    if p.exists():
        assert json.loads(p.read_text())==protocol
    else:
        p.write_text(json.dumps(protocol,indent=2))
    if (OUT/"metrics.json").exists():
        print("Completed calibration and evaluation preserved.")
        return
    source=torch.load(SOURCE/"final_pair.pt",map_location="cpu",weights_only=True)
    assert source["step"]==9000
    assert source["protocol"]["manifest_sha256"]==protocol["manifest_sha256"]
    raw={k:TrainDnCNN().eval() for k in ["fixed","mixed"]}
    for k,m in raw.items():
        m.load_state_dict(source["models"][k])
    calibrated=copy.deepcopy(raw)
    audit=calibrate(calibrated,protocol)
    for k in raw:
        assert parameter_hash(raw[k])==parameter_hash(calibrated[k])
    models={**{f"raw_{k}":m for k,m in raw.items()},**{f"cal_{k}":m for k,m in calibrated.items()}}
    before={k:model_hash(m) for k,m in models.items()}
    data=NaturalDenoisingDataset("val",sigma=255,seed=1234)
    samples=[data[i] for i in range(len(data))]
    prior=json.loads((SOURCE/"metrics.json").read_text())
    rows,summary,examples=[],[],{}
    with torch.inference_mode():
        for sigma in SIGMAS:
            group=[]
            for index,sample in enumerate(samples):
                clean=sample["clean"][0].numpy()
                noisy=sample["clean"]+sample["noise"]*(sigma/255.0)
                arrays={"clean":clean,"input":noisy[0].numpy()}
                for key,model in models.items():
                    estimate=model(noisy.unsqueeze(0))[0,0].numpy()
                    assert np.isfinite(estimate).all()
                    metric=scores(clean,estimate)
                    error=estimate.astype(np.float64)-clean.astype(np.float64)
                    bias=float(error.mean())
                    r={"sigma":sigma,"path":sample["path"],"method":key,**metric,
                       "mean_error":bias,"absolute_mean_error":abs(bias),
                       "squared_bias_fraction_of_mse":bias*bias/metric["mse"] if metric["mse"] else 0.0}
                    group.append(r); rows.append(r); arrays[key]=estimate
                if index==EXAMPLE_INDEX and sigma in [5,25,50,75]:
                    examples[sigma]={k:v.copy() for k,v in arrays.items()}
            previous=next(r for r in prior["summary"] if r["sigma"]==sigma)
            item={"sigma":sigma,"input":previous["input"],"gaussian":previous["gaussian"]}
            for method in models:
                g=[r for r in group if r["method"]==method]
                item[method]={key:float(np.mean([r[key] for r in g])) for key in
                              ["psnr_db","ssim","absolute_mean_error","squared_bias_fraction_of_mse"]}
            for key in ["fixed","mixed"]:
                assert abs(item[f"raw_{key}"]["psnr_db"]-previous[key]["psnr_db"])<1e-7
                item[f"{key}_calibration_gain_db"]=item[f"cal_{key}"]["psnr_db"]-item[f"raw_{key}"]["psnr_db"]
                left={r["path"]:r["psnr_db"] for r in group if r["method"]==f"cal_{key}"}
                right={r["path"]:r["psnr_db"] for r in group if r["method"]==f"raw_{key}"}
                item[f"{key}_improved_images"]=sum(left[p]>right[p] for p in left)
                better=0
                for sample in samples:
                    inp=scores(sample["clean"][0].numpy(),(sample["clean"]+sample["noise"]*(sigma/255.0))[0].numpy())["psnr_db"]
                    better+=left[sample["path"]]>inp
                item[f"{key}_better_than_input_images"]=better
            summary.append(item)
            print(json.dumps(item),flush=True)
    assert before=={k:model_hash(m) for k,m in models.items()}
    assert sha(SOURCE/"final_pair.pt")==protocol["source_sha256"]
    with (OUT/"per_image.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    report={"summary":summary,"raw_results_reproduced":True,"model_states_unchanged_during_eval":True,
            "source_weights_unchanged":True,"parameters_identical_before_after_calibration":True,
            "test_images_read":0,"gradient_updates":0,"rows":len(rows),"audit":audit}
    save_examples(examples,samples[EXAMPLE_INDEX]["path"])
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    plot(report)


def save_examples(examples,path):
    keys=["clean","input","raw_fixed","cal_fixed","raw_mixed","cal_mixed"]
    labels=["Clean","Input","Fixed raw","Fixed BN recal.","Mixed raw","Mixed BN recal."]
    canvas=Image.new("RGB",(1090,850),"white"); draw=ImageDraw.Draw(canvas)
    for i,label in enumerate(labels):
        draw.text((10+180*i,10),label,fill="black")
    for row,(sigma,arrays) in enumerate(examples.items()):
        y=40+200*row
        for col,key in enumerate(keys):
            panel=to_display_image(arrays[key]).crop(CROP).resize((170,170),Image.Resampling.NEAREST)
            canvas.paste(panel,(10+180*col,y))
            draw.text((10+180*col,y+174),f"sigma={sigma}",fill="black")
    canvas.save(OUT/"detail_comparison.png")
    (OUT/"example.json").write_text(json.dumps({"path":path,"crop":list(CROP)},indent=2))
    np.savez_compressed(OUT/"example_arrays.npz",**{f"s{s}_{k}":v for s,a in examples.items() for k,v in a.items()})


def plot(report):
    os.environ.setdefault("MPLCONFIGDIR",str(ROOT/".mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    old=json.loads((ROOT/"outputs/lesson_07_mixed_noise/metrics.json").read_text())
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    styles=[("raw_fixed","Fixed 9000 raw","#376eb9","--"),("cal_fixed","Fixed 9000 BN recal.","#376eb9","-"),
            ("raw_mixed","Mixed 9000 raw","#148565","--"),("cal_mixed","Mixed 9000 BN recal.","#148565","-")]
    for key,label,color,style in styles:
        for ax,metric in zip(axes,["psnr_db","ssim"]):
            ax.plot(SIGMAS,[r[key][metric] for r in report["summary"]],style,color=color,label=label)
    axes[0].plot(SIGMAS,[r["mixed_mean_psnr_db"] for r in old["summary"]],":",color="#888888",label="Mixed 900 old")
    axes[0].set(ylabel="Mean per-image PSNR (dB)",title="Pixel error")
    axes[1].set(ylabel="Mean per-image SSIM",title="Structural similarity")
    for ax in axes:
        ax.set_xlabel("Evaluation sigma"); ax.grid(alpha=0.2); ax.spines[["top","right"]].set_visible(False)
    axes[0].legend(fontsize=7)
    fig.suptitle("BN statistics recalibration | training data only | validation evaluation",fontsize=11)
    fig.savefig(OUT/"calibration_curves.png",dpi=180); fig.savefig(OUT/"calibration_curves.pdf")
    plt.close(fig)


if __name__=="__main__":
    main()
