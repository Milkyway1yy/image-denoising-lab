"""固定实现后，评估三个种子的四种模型；BSD68只在所有训练完成后开启。

prepare锁定评价代码和数据；seal锁定所有权重；run --seed N可独立并行。
按split/sigma保存完整块，重新运行保留已有块并继续。
"""
import argparse
import csv
import fcntl
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter

from lesson_01_noise import to_display_image
from lesson_03_train import TrainDnCNN
from lesson_04_data import NaturalDenoisingDataset
from lesson_07_mixed_noise import model_hash
from lesson_08_final_test import scores,SSIM_OPTIONS
from lesson_10_bn_calibration import parameter_hash
from lesson_11_replicates import OUT,ROOT,sha

SIGMAS=[0,5,10,15,25,35,50,75]
METHODS=["input","gaussian","fixed_raw","fixed_cal","mixed_raw","mixed_cal"]


def paths(seed):
    if seed==2026:
        return {"raw":ROOT/"outputs/lesson_09_long_training/final_pair.pt",
                "cal":ROOT/"outputs/lesson_10_bn_calibration/calibrated_pair.pt"}
    return {"raw":OUT/f"seed_{seed}/final_pair.pt","cal":OUT/f"seed_{seed}/bn_calibration/calibrated_pair.pt"}


def prepare():
    plan={"study_sha256":sha(OUT/"study_plan.json"),"script_sha256":sha(Path(__file__)),
          "data_sha256":{"train_val":sha(ROOT/"data/manifest.json"),"bsd68":sha(ROOT/"data/bsd68_manifest.json")},
          "ssim":SSIM_OPTIONS,"sigmas":SIGMAS,"methods":METHODS,
          "shared_noise_seed":1234,"checkpoint_rule":"final9000, before/after same prescribed train-only BN recalibration",
          "split_order":["val","bsd68"],"test_gate":"all3 final raw and calibrated model pairs must exist and be sealed",
          "version":"raw floats; no clipping, quantization or GT correction; per-image scores then mean",
          "display":"only seed2027; first BSD68 filename; fixed center96; sigma5,25,75"}
    p=OUT/"evaluation_plan.json"
    if p.exists():assert json.loads(p.read_text())==plan,"Evaluation plan changed"
    else:p.write_text(json.dumps(plan,indent=2))
    print("Evaluation implementation frozen.",flush=True)
    return plan


def seal():
    prepare()
    weights={str(seed):{k:sha(v) for k,v in paths(seed).items()} for seed in [2026,2027,2028]}
    for seed in [2026,2027,2028]:
        raw=torch.load(paths(seed)["raw"],map_location="cpu",weights_only=True)
        cal=torch.load(paths(seed)["cal"],map_location="cpu",weights_only=True)
        assert raw["step"]==9000
        for kind in ["fixed","mixed"]:
            a=TrainDnCNN();b=TrainDnCNN()
            a.load_state_dict(raw["models"][kind]);b.load_state_dict(cal["models"][kind])
            assert parameter_hash(a)==parameter_hash(b)
    frozen={"evaluation_plan_sha256":sha(OUT/"evaluation_plan.json"),"weights":weights,
            "all_models_complete_before_test":True,"raw_cal_parameters_equal":True}
    p=OUT/"sealed_weights.json"
    if p.exists():assert json.loads(p.read_text())==frozen
    else:p.write_text(json.dumps(frozen,indent=2))
    print("All six paired checkpoints sealed before evaluation.",flush=True)


def get_samples(split):
    if split=="val":
        data=NaturalDenoisingDataset("val",sigma=255,seed=1234)
        return [data[i] for i in range(len(data))]
    manifest=json.loads((ROOT/"data/bsd68_manifest.json").read_text())
    result=[]
    for row in manifest["records"]:
        p=ROOT/row["path"];assert sha(p)==row["sha256"]
        with Image.open(p) as image:
            a=np.asarray(image.convert("L"),dtype=np.float32)/255.0
        clean=torch.from_numpy(a.copy()).unsqueeze(0)
        key=f"1234:bsd68:{row['path']}".encode()
        seed=int.from_bytes(hashlib.sha256(key).digest()[:8],"little")%(2**63)
        epsilon=torch.randn(clean.shape,generator=torch.Generator().manual_seed(seed))
        result.append({"clean":clean,"noise":epsilon,"path":row["path"]})
    assert len(result)==68
    return result


def run(seed):
    assert seed in [2026,2027,2028]
    prepare()
    sealed=json.loads((OUT/"sealed_weights.json").read_text())
    assert sealed["evaluation_plan_sha256"]==sha(OUT/"evaluation_plan.json")
    for s in [2026,2027,2028]:
        assert {k:sha(v) for k,v in paths(s).items()}==sealed["weights"][str(s)]
    destination=OUT/f"seed_{seed}/evaluation";destination.mkdir(parents=True,exist_ok=True)
    lock=(destination/"run.lock").open("w");fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    models={}
    for version,p in paths(seed).items():
        state=torch.load(p,map_location="cpu",weights_only=True)
        for kind in ["fixed","mixed"]:
            m=TrainDnCNN().eval();m.load_state_dict(state["models"][kind]);models[f"{kind}_{version}"]=m
    before={k:model_hash(m) for k,m in models.items()}
    chunks=[]
    for split in ["val","bsd68"]:
        samples=get_samples(split)
        for sigma in SIGMAS:
            output=destination/f"{split}_sigma{sigma}.json"
            if output.exists():
                chunk=json.loads(output.read_text());assert chunk["seal_sha256"]==sha(OUT/"sealed_weights.json")
                chunks.append(chunk)
                continue
            rows=[]
            with torch.inference_mode():
                for index,sample in enumerate(samples):
                    clean=sample["clean"][0].numpy()
                    noisy=sample["clean"]+sample["noise"]*(sigma/255.0)
                    arrays={"clean":clean,"input":noisy[0].numpy()}
                    arrays["gaussian"]=gaussian_filter(arrays["input"].astype(np.float64),sigma=1.0,radius=2,mode="reflect")
                    for method,model in models.items():arrays[method]=model(noisy.unsqueeze(0))[0,0].numpy()
                    for method in METHODS:
                        value=arrays[method];assert np.isfinite(value).all()
                        metric=scores(clean,value)
                        if not math.isfinite(metric["psnr_db"]):metric["psnr_db"]=None
                        error=value.astype(np.float64)-clean.astype(np.float64)
                        bias=float(error.mean())
                        rows.append({"split":split,"seed":seed,"sigma":sigma,"path":sample["path"],"method":method,
                                     **metric,"absolute_mean_error":abs(bias),
                                     "squared_bias_fraction_of_mse":bias*bias/metric["mse"] if metric["mse"] else 0.0})
                    if split=="bsd68" and seed==2027 and index==0 and sigma in [5,25,75]:
                        save_example(arrays,sigma,sample["path"],destination)
            summary={"split":split,"seed":seed,"sigma":sigma,"images":len(samples)}
            for method in METHODS:
                g=[r for r in rows if r["method"]==method]
                summary[method]={k:None if any(r[k] is None for r in g) else float(np.mean([r[k] for r in g]))
                                 for k in ["psnr_db","ssim","absolute_mean_error","squared_bias_fraction_of_mse"]}
            for kind in ["fixed","mixed"]:
                raw={r["path"]:r for r in rows if r["method"]==kind+"_raw"}
                cal={r["path"]:r for r in rows if r["method"]==kind+"_cal"}
                inp={r["path"]:r for r in rows if r["method"]=="input"}
                summary[kind+"_cal_gain_db"]=summary[kind+"_cal"]["psnr_db"]-summary[kind+"_raw"]["psnr_db"]
                summary[kind+"_cal_improved_images"]=sum(cal[p]["mse"]<raw[p]["mse"] for p in raw)
                summary[kind+"_cal_better_than_input_images"]=sum(cal[p]["mse"]<inp[p]["mse"] for p in raw)
            if seed==2026 and split=="val":
                prev=json.loads((ROOT/"outputs/lesson_10_bn_calibration/metrics.json").read_text())
                prior=next(r for r in prev["summary"] if r["sigma"]==sigma)
                for kind in ["fixed","mixed"]:
                    for version in ["raw","cal"]:
                        assert abs(summary[f"{kind}_{version}"]["psnr_db"]-prior[f"{version}_{kind}"]["psnr_db"])<1e-7
            chunk={"summary":summary,"rows":rows,"seal_sha256":sha(OUT/"sealed_weights.json")}
            tmp=output.with_suffix(".tmp");tmp.write_text(json.dumps(chunk,indent=2,allow_nan=False));tmp.replace(output)
            chunks.append(chunk)
            print(json.dumps(summary),flush=True)
    assert before=={k:model_hash(m) for k,m in models.items()}
    assert {k:sha(v) for k,v in paths(seed).items()}==sealed["weights"][str(seed)]
    rows=[r for chunk in chunks for r in chunk["rows"]]
    with (destination/"per_image.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    report={"summary":[x["summary"] for x in chunks],"seed":seed,"rows":len(rows),
            "weights_and_states_unchanged":True,"seal_sha256":sha(OUT/"sealed_weights.json"),
            "null_note":"sigma0 input PSNR infinity is null"}
    (destination/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(f"seed={seed}: validation and BSD68 complete",flush=True)


def save_example(arrays,sigma,path,out):
    keys=["clean","input","gaussian","fixed_raw","mixed_raw","mixed_cal"]
    labels=["Clean","Noisy","Gaussian","Fixed raw","Mixed raw","Mixed BN recal."]
    h,w=arrays["clean"].shape;x,y=(w-96)//2,(h-96)//2;box=(x,y,x+96,y+96)
    canvas=Image.new("RGB",(1200,440),"white");draw=ImageDraw.Draw(canvas)
    draw.text((8,6),f"BSD68 first image {Path(path).name}; seed2027; sigma={sigma}",fill="black")
    for i,(k,label) in enumerate(zip(keys,labels)):
        left=8+200*i;draw.text((left,24),label,fill="black")
        image=to_display_image(arrays[k]);thumb=image.copy().convert("RGB")
        ImageDraw.Draw(thumb).rectangle(box,outline="red",width=2);thumb.thumbnail((184,180));canvas.paste(thumb,(left,44))
        canvas.paste(image.crop(box).resize((184,184),Image.Resampling.NEAREST),(left,242))
    canvas.save(out/f"bsd68_example_sigma{sigma}.png")
    np.savez_compressed(out/f"bsd68_example_sigma{sigma}.npz",**arrays)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["prepare","seal","run"]);p.add_argument("--seed",type=int)
    a=p.parse_args()
    if a.action=="prepare":prepare()
    elif a.action=="seal":seal()
    else:run(a.seed)
