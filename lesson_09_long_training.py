"""200轮配对训练：相同初始化与数据，只改变每图块的噪声强度。

不读测试图。固定最终9000步比较，不根据验证挑权重。
每10轮原子保存完整状态，重新运行可从已保存轮末继续。
"""
import copy
import csv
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

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/lesson_09_long_training"
CONFIG = dict(epochs=200, batch_size=8, patch_size=40, learning_rate=0.001,
              lr_milestones=[120, 160], lr_gamma=0.5, model_seed=2026,
              data_seed=1234, loader_seed=2026, sigma_seed=707, threads=2,
              validate_every_epochs=20, save_every_epochs=10,
              fixed_sigma=25, mixed_sigma_upper=50, final_step=9000)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_save(state, path):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(CONFIG["threads"])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(CONFIG["model_seed"])
    source_names = ["lesson_03_train.py", "lesson_04_data.py", "lesson_05_baseline.py",
                    "lesson_07_mixed_noise.py", "lesson_09_long_training.py"]
    protocol = {**CONFIG, "torch_version": str(torch.__version__),
                "manifest_sha256": sha(ROOT/"data/manifest.json"),
                "source_sha256": {n: sha(ROOT/n) for n in source_names},
                "checkpoint_rule": "final step 9000 for both; step900 saved as within-run reference",
                "pairing": "one shared batch of clean patches and standard noise for both models",
                "comparison_limit": "budget AND LR milestones differ from lesson05/07; one paired seed",
                "validation": "40 full images, fixed noise seed1234; sigma25 monitoring every20 epochs",
                "final_validation": "sigmas 0,5,10,15,25,35,50,75; raw floats PSNR and SSIM",
                "test_use": "no test images read in this experiment",
                "old_checkpoints": {"fixed": sha(ROOT/"outputs/lesson_05_sigma25/latest.pt"),
                                    "mixed": sha(ROOT/"outputs/lesson_07_mixed_noise/final.pt")}}
    protocol_path = OUTPUT/"protocol.json"
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text()) == protocol, "Frozen protocol changed"
    else:
        protocol_path.write_text(json.dumps(protocol, indent=2))
    if (OUTPUT/"final_pair.pt").exists():
        print("Training already complete; preserving results.", flush=True)
        return
    manifest = json.loads((ROOT/"data/manifest.json").read_text())
    for split in ("train", "val"):
        for row in manifest["splits"][split]:
            assert sha(ROOT/row["path"]) == row["sha256"]
    data = NaturalDenoisingDataset("train", sigma=255, patch_size=40, seed=1234)
    loader_generator = torch.Generator().manual_seed(2026)
    sigma_generator = torch.Generator().manual_seed(707)
    loader = DataLoader(data, batch_size=8, shuffle=True, num_workers=0, generator=loader_generator)
    assert len(loader) == 45 and len(data) == 360
    val = NaturalDenoisingDataset("val", sigma=25, seed=1234)
    samples = [val[i] for i in range(len(val))]
    models = {"fixed": TrainDnCNN()}
    models["mixed"] = copy.deepcopy(models["fixed"])
    initial_hash = model_hash(models["fixed"])
    old_audit = json.loads((ROOT/"outputs/lesson_07_mixed_noise/training_audit.json").read_text())
    assert initial_hash == model_hash(models["mixed"]) == old_audit["initial_model_sha256"]
    optimizers = {k: torch.optim.Adam(m.parameters(), lr=CONFIG["learning_rate"]) for k,m in models.items()}
    schedulers = {k: torch.optim.lr_scheduler.MultiStepLR(o, milestones=CONFIG["lr_milestones"], gamma=0.5)
                  for k,o in optimizers.items()}
    criterion = torch.nn.MSELoss()
    start_epoch, step, history, elapsed = 1, 0, [], 0.0
    sigma_sum, sigma_square_sum, sigma_count = 0.0, 0.0, 0
    prefix_audit = False
    latest = OUTPUT/"latest_pair.pt"
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        assert state["protocol"] == protocol
        for k in models:
            models[k].load_state_dict(state["models"][k])
            optimizers[k].load_state_dict(state["optimizers"][k])
            schedulers[k].load_state_dict(state["schedulers"][k])
        data.generator.set_state(state["data_rng"])
        loader_generator.set_state(state["loader_rng"])
        sigma_generator.set_state(state["sigma_rng"])
        torch.set_rng_state(state["torch_rng"])
        start_epoch, step = state["epoch"]+1, state["step"]
        history, elapsed = state["history"], state["elapsed_seconds"]
        sigma_sum, sigma_square_sum, sigma_count = state["sigma_statistics"]
        prefix_audit = state["prefix_900_rng_verified"]
        print(f"Resuming after epoch {start_epoch-1}, step {step}", flush=True)
    else:
        initial_score, _, _ = evaluate(models["fixed"], samples)
        old = json.loads((ROOT/"outputs/lesson_05_sigma25/history.json").read_text())
        assert abs(initial_score-old[0]["val_psnr_db"]) < 1e-7
        history.append({"epoch":0, "step":0, "fixed_val25":initial_score, "mixed_val25":initial_score})
    start = time.perf_counter()
    first_loss = float(next(csv.DictReader((ROOT/"outputs/lesson_05_sigma25/training_steps.csv").open()))["train_mse"])
    for epoch in range(start_epoch, CONFIG["epochs"]+1):
        for model in models.values():
            model.train()
        losses = {k: [] for k in models}
        learning_rate = optimizers["fixed"].param_groups[0]["lr"]
        assert learning_rate == optimizers["mixed"].param_groups[0]["lr"]
        for batch in loader:
            clean, epsilon = batch["clean"], batch["noise"]
            sigmas = torch.rand((clean.shape[0],1,1,1), generator=sigma_generator)*50
            sigma_sum += sigmas.double().sum().item()
            sigma_square_sum += sigmas.double().square().sum().item()
            sigma_count += sigmas.numel()
            # 同一 clean 与 epsilon 供两组使用，配对关系由代码直接保证。
            for key, noise in (("fixed", epsilon*(25/255.0)), ("mixed", epsilon*(sigmas/255.0))):
                optimizers[key].zero_grad(set_to_none=True)
                loss = criterion(models[key].predict_noise(clean+noise), noise)
                assert torch.isfinite(loss), (epoch, step, key)
                if step == 0 and key == "fixed":
                    assert abs(loss.item()-first_loss) < 1e-8
                loss.backward()
                optimizers[key].step()
                losses[key].append(loss.item())
            step += 1
        for scheduler in schedulers.values():
            scheduler.step()
        row = {"epoch": epoch, "step":step, "learning_rate":learning_rate,
               **{f"{k}_train_mse":float(np.mean(v)) for k,v in losses.items()}}
        if epoch % CONFIG["validate_every_epochs"] == 0:
            for k,model in models.items():
                score, _, _ = evaluate(model, samples)
                row[f"{k}_val25"] = score
        history.append(row)
        if step == 900:
            fixed_old = torch.load(ROOT/"outputs/lesson_05_sigma25/latest.pt", map_location="cpu", weights_only=True)
            mixed_old = torch.load(ROOT/"outputs/lesson_07_mixed_noise/final.pt", map_location="cpu", weights_only=True)
            assert torch.equal(data.generator.get_state(), fixed_old["data_rng_state"])
            assert torch.equal(loader_generator.get_state(), fixed_old["loader_rng_state"])
            assert torch.equal(sigma_generator.get_state(), mixed_old["sigma_rng_state"])
            prefix_audit = True
            del fixed_old, mixed_old
        if epoch % CONFIG["save_every_epochs"] == 0:
            state = {"epoch":epoch, "step":step, "protocol":protocol, "history":history,
                     "models":{k:m.state_dict() for k,m in models.items()},
                     "optimizers":{k:o.state_dict() for k,o in optimizers.items()},
                     "schedulers":{k:s.state_dict() for k,s in schedulers.items()},
                     "data_rng":data.generator.get_state(), "loader_rng":loader_generator.get_state(),
                     "sigma_rng":sigma_generator.get_state(), "torch_rng":torch.get_rng_state(),
                     "sigma_statistics":(sigma_sum,sigma_square_sum,sigma_count),
                     "prefix_900_rng_verified":prefix_audit,
                     "elapsed_seconds":elapsed+time.perf_counter()-start}
            atomic_save(state, latest)
            if step == 900:
                atomic_save(state, OUTPUT/"step900_pair.pt")
            if step == CONFIG["final_step"]:
                atomic_save(state, OUTPUT/"final_pair.pt")
            (OUTPUT/"history.json").write_text(json.dumps(history, indent=2))
            print(json.dumps({**row,"elapsed_seconds":state["elapsed_seconds"]}), flush=True)
    assert step == 9000 and prefix_audit
    reloaded = torch.load(OUTPUT/"final_pair.pt", map_location="cpu", weights_only=True)
    for key,model in models.items():
        probe = TrainDnCNN()
        probe.load_state_dict(reloaded["models"][key])
        assert model_hash(probe) == model_hash(model)
    assert {k:sha(ROOT/p) for k,p in {"fixed":"outputs/lesson_05_sigma25/latest.pt", "mixed":"outputs/lesson_07_mixed_noise/final.pt"}.items()} == protocol["old_checkpoints"]
    audit = {"initial_sha256":initial_hash, "shared_batches":step,
             "first_fixed_loss_reproduced":True, "prefix900_rng_matches_old_runs":prefix_audit,
             "sigma_count":sigma_count, "sigma_mean":sigma_sum/sigma_count,
             "sigma_mean_square":sigma_square_sum/sigma_count,
             "checkpoint_reload_verified":True, "old_weights_unchanged":True,
             "test_images_read":0, "elapsed_seconds":state["elapsed_seconds"],
             "final_sha256":sha(OUTPUT/"final_pair.pt")}
    (OUTPUT/"training_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
