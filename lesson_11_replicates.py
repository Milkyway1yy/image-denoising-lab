"""两组预注册的独立随机种子复验。复用原网络、数据与BN重估实现。

prepare 创建计划；train --seed 2027/2028 可分别运行并从完整轮末恢复。
原2026为发现性实验，新两组为前瞻复验，不将三次训练当大量独立样本。
"""
import argparse
import copy
import fcntl
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from lesson_03_train import TrainDnCNN
from lesson_04_data import NaturalDenoisingDataset
from lesson_05_baseline import evaluate
from lesson_07_mixed_noise import model_hash
from lesson_09_long_training import atomic_save
import lesson_10_bn_calibration as bncal

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs/lesson_11_replicates"
BUNDLES={2026:dict(model=2026,data=1234,loader=2026,sigma=707),
         2027:dict(model=2027,data=1235,loader=2027,sigma=708),
         2028:dict(model=2028,data=1236,loader=2028,sigma=709)}
CONFIG=dict(epochs=200,batch_size=8,patch_size=40,lr=0.001,milestones=[120,160],gamma=0.5,
            threads_per_process=2,steps=9000,save_every=5,validate_every=20)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_plan():
    return {"config":CONFIG,"seed_bundles":{str(k):v for k,v in BUNDLES.items()},
            "discovery_seed":2026,"prospective_replication_seeds":[2027,2028],
            "checkpoint_selection":"final step9000 for every model; no test-driven selection",
            "training_pairing":"one shared clean patch and Gaussian epsilon per batch; independent optimizers",
            "bn_calibration":"same lesson10 implementation; train only; 200 batches of32; data8926 loader8927 sigma8928",
            "validation":{"split":"same40", "noise_seed":1234,"sigmas":[0,5,10,15,25,35,50,75]},
            "held_out_test":{"source":"https://github.com/cszn/DnCNN/tree/master/testsets/BSD68",
                             "expected_images":68,"noise_seed":1234,"sigmas":[0,5,10,15,25,35,50,75],
                             "noise_key":"SHA256(f'1234:bsd68:{relative_path}') first8 little modulo2**63",
                             "no_test_tuning":True},
            "evaluation_methods":["input","gaussian_spatial_sigma1_radius2_reflect","fixed_raw","fixed_cal","mixed_raw","mixed_cal"],
            "metrics":"raw float64 full-image per-image PSNR peak1; SSIM same lesson08; no clip or quantization",
            "aggregation":"mean and sample SD(ddof=1) across three per-seed dataset means; paired deltas; two new seeds shown separately; no significance claim",
            "noise_repeats":1,"shared_noise_across_seeds_methods_and_scaled_across_sigmas":True,
            "qualitative":"first BSD68 image in lexical filename order; center96 crop; sigmas5,25,75; seed2027 fixed before evaluation",
            "manifest_sha256":sha(ROOT/"data/manifest.json"),
            "source_sha256":{p:sha(ROOT/p) for p in ["lesson_03_train.py","lesson_04_data.py","lesson_05_baseline.py",
                                                     "lesson_08_final_test.py","lesson_09_long_training.py","lesson_10_bn_calibration.py","lesson_11_replicates.py"]},
            "discovery_weights_sha256":{"raw":sha(ROOT/"outputs/lesson_09_long_training/final_pair.pt"),
                                         "cal":sha(ROOT/"outputs/lesson_10_bn_calibration/calibrated_pair.pt")},
            "torch_version":str(torch.__version__)}


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    plan=make_plan(); path=OUT/"study_plan.json"
    if path.exists():
        assert json.loads(path.read_text())==plan,"Study plan changed"
    else:
        path.write_text(json.dumps(plan,indent=2))
    print("Study plan frozen.",flush=True)
    return plan


def train(seed):
    plan=json.loads((OUT/"study_plan.json").read_text())
    assert plan==make_plan()
    assert seed in [2027,2028]
    run=OUT/f"seed_{seed}"; run.mkdir(parents=True,exist_ok=True)
    lock=(run/"run.lock").open("w")
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    s=BUNDLES[seed]
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True); torch.manual_seed(s["model"])
    data=NaturalDenoisingDataset("train",sigma=255,patch_size=40,seed=s["data"])
    loader_rng=torch.Generator().manual_seed(s["loader"])
    sigma_rng=torch.Generator().manual_seed(s["sigma"])
    loader=DataLoader(data,batch_size=8,shuffle=True,num_workers=0,generator=loader_rng)
    assert len(loader)==45
    val=NaturalDenoisingDataset("val",sigma=25,seed=1234)
    samples=[val[i] for i in range(len(val))]
    models={"fixed":TrainDnCNN()}; models["mixed"]=copy.deepcopy(models["fixed"])
    init_hash=model_hash(models["fixed"])
    assert init_hash==model_hash(models["mixed"])
    optimizers={k:torch.optim.Adam(m.parameters(),lr=0.001) for k,m in models.items()}
    schedulers={k:torch.optim.lr_scheduler.MultiStepLR(o,milestones=[120,160],gamma=0.5) for k,o in optimizers.items()}
    epoch0,step,elapsed,history=1,0,0.,[]
    sigma_sum,sigma_sq,sigma_n=0.,0.,0
    latest=run/"latest_pair.pt"; final=run/"final_pair.pt"
    if final.exists() or latest.exists():
        state=torch.load(final if final.exists() else latest,map_location="cpu",weights_only=True)
        assert state["study_plan"]==plan and state["seed"]==seed
        for k in models:
            models[k].load_state_dict(state["models"][k])
            optimizers[k].load_state_dict(state["optimizers"][k])
            schedulers[k].load_state_dict(state["schedulers"][k])
        data.generator.set_state(state["data_rng"]); loader_rng.set_state(state["loader_rng"])
        sigma_rng.set_state(state["sigma_rng"]); torch.set_rng_state(state["torch_rng"])
        epoch0,step,elapsed,history=state["epoch"]+1,state["step"],state["elapsed_seconds"],state["history"]
        sigma_sum,sigma_sq,sigma_n=state["sigma_statistics"]
        assert state["initial_hash"]==init_hash
        print(f"seed={seed} resume after step={step}",flush=True)
    else:
        initial,_,_=evaluate(models["fixed"],samples)
        history=[{"epoch":0,"step":0,"fixed_val25":initial,"mixed_val25":initial}]
    start=time.perf_counter()
    for epoch in range(epoch0,201):
        for m in models.values():m.train()
        losses={k:[] for k in models}
        lr=optimizers["fixed"].param_groups[0]["lr"]
        assert lr==optimizers["mixed"].param_groups[0]["lr"]
        for batch in loader:
            clean,epsilon=batch["clean"],batch["noise"]
            sigmas=torch.rand((8,1,1,1),generator=sigma_rng)*50
            sigma_sum+=sigmas.double().sum().item(); sigma_sq+=sigmas.double().square().sum().item(); sigma_n+=8
            for k,noise in [("fixed",epsilon*(25/255.0)),("mixed",epsilon*(sigmas/255.0))]:
                optimizers[k].zero_grad(set_to_none=True)
                loss=torch.nn.functional.mse_loss(models[k].predict_noise(clean+noise),noise)
                assert torch.isfinite(loss),(seed,step,k)
                loss.backward(); optimizers[k].step(); losses[k].append(loss.item())
            step+=1
        for scheduler in schedulers.values():scheduler.step()
        row={"epoch":epoch,"step":step,"learning_rate":lr,**{f"{k}_train_mse":float(np.mean(v)) for k,v in losses.items()}}
        if epoch%20==0:
            for k,m in models.items():
                score,_,_=evaluate(m,samples);row[f"{k}_val25"]=score
        history.append(row)
        if epoch%5==0:
            state={"seed":seed,"epoch":epoch,"step":step,"study_plan":plan,"initial_hash":init_hash,
                   "models":{k:m.state_dict() for k,m in models.items()},
                   "optimizers":{k:o.state_dict() for k,o in optimizers.items()},
                   "schedulers":{k:x.state_dict() for k,x in schedulers.items()},
                   "data_rng":data.generator.get_state(),"loader_rng":loader_rng.get_state(),"sigma_rng":sigma_rng.get_state(),
                   "torch_rng":torch.get_rng_state(),"history":history,"sigma_statistics":(sigma_sum,sigma_sq,sigma_n),
                   "elapsed_seconds":elapsed+time.perf_counter()-start}
            atomic_save(state,latest)
            if step==9000:atomic_save(state,final)
            (run/"history.json").write_text(json.dumps(history,indent=2))
            print(json.dumps({"seed":seed,**row,"elapsed_seconds":state["elapsed_seconds"]}),flush=True)
    assert step==9000
    saved=torch.load(final,map_location="cpu",weights_only=True)
    for k,m in models.items():
        check=TrainDnCNN();check.load_state_dict(saved["models"][k]);assert model_hash(check)==model_hash(m)
    audit={"seed":seed,"initial_hash":init_hash,"paired_batches":step,"patches_per_model":sigma_n,
           "sampled_sigma_mean":sigma_sum/sigma_n,"sampled_sigma_mean_square":sigma_sq/sigma_n,
           "final_reloaded_verified":True,"elapsed_seconds":saved["elapsed_seconds"],"final_sha256":sha(final),"test_images_read":0}
    (run/"training_audit.json").write_text(json.dumps(audit,indent=2))
    bncal.OUT=run/"bn_calibration";bncal.OUT.mkdir(exist_ok=True)
    calibration_plan={"study_plan_sha256":sha(OUT/"study_plan.json"),"seed":seed,"source_sha256":sha(final),
                      "implementation_sha256":sha(ROOT/"lesson_10_bn_calibration.py"),"common_calibration_random_streams":True}
    (bncal.OUT/"protocol.json").write_text(json.dumps(calibration_plan,indent=2))
    bncal.calibrate(models,calibration_plan)
    print(f"seed={seed}: training and calibration complete",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["prepare","train"]);p.add_argument("--seed",type=int)
    a=p.parse_args()
    prepare() if a.action=="prepare" else train(a.seed)
