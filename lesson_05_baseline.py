"""第五课：自然图像 sigma=25 基线，按验证集挑选 checkpoint。

20 epochs × 45 steps；不加载预训练权重；不读取测试集图片。
运行：.venv/bin/python -u lesson_05_baseline.py
"""

import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn
from torch.utils.data import DataLoader

from lesson_01_noise import to_display_image
from lesson_03_train import TrainDnCNN
from lesson_04_data import NaturalDenoisingDataset

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/lesson_05_sigma25"
CONFIG = {"epochs": 20, "batch_size": 8, "patch_size": 40, "sigma": 25,
          "learning_rate": 0.001, "lr_milestones": [12, 16], "lr_gamma": 0.5,
          "validate_every_epochs": 2, "model_seed": 2026, "data_seed": 1234,
          "loader_seed": 2026, "device": "cpu", "threads": 2,
          "metric_protocol": "mean of per-image PSNR; raw float64 errors; peak=1; no clipping, quantization or border crop"}


def psnr(estimate, clean):
    mse = torch.mean((estimate.double() - clean.double()) ** 2).item()
    return -10 * math.log10(mse) if mse else float("inf")


@torch.inference_mode()
def evaluate(model, samples):
    model.eval()
    rows, images = [], []
    for sample in samples:
        restored = model(sample["noisy"].unsqueeze(0))[0]
        assert torch.isfinite(restored).all()
        score = psnr(restored, sample["clean"])
        rows.append({"path": sample["path"], "psnr_db": score})
        images.append(restored.clone())
    return sum(row["psnr_db"] for row in rows) / len(rows), rows, images


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT / "latest.pt").exists() or (OUTPUT / "training_steps.csv").exists():
        raise RuntimeError("This run already exists; preserve it and use a new output directory for another run")
    torch.set_num_threads(CONFIG["threads"])
    torch.manual_seed(CONFIG["model_seed"])
    torch.use_deterministic_algorithms(True)
    train_data = NaturalDenoisingDataset("train", sigma=CONFIG["sigma"],
                                         patch_size=CONFIG["patch_size"], seed=CONFIG["data_seed"])
    val_data = NaturalDenoisingDataset("val", sigma=CONFIG["sigma"], seed=CONFIG["data_seed"])
    # 验证数据只准备一次：完整图片和固定噪声，所有 checkpoint 共用相同输入。
    val_samples = [val_data[i] for i in range(len(val_data))]
    loader_generator = torch.Generator().manual_seed(CONFIG["loader_seed"])
    loader = DataLoader(train_data, batch_size=CONFIG["batch_size"], shuffle=True,
                        num_workers=0, generator=loader_generator)
    config = {**CONFIG, "train_images": len(train_data), "val_images": len(val_data),
              "steps_per_epoch": len(loader), "torch_version": str(torch.__version__),
              "manifest_sha256": hashlib.sha256((ROOT / "data/manifest.json").read_bytes()).hexdigest(),
              "code_sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
                              for p in ["lesson_05_baseline.py", "lesson_04_data.py", "lesson_03_train.py"]}}
    (OUTPUT / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    model = TrainDnCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=CONFIG["lr_milestones"], gamma=CONFIG["lr_gamma"])
    criterion = nn.MSELoss()
    noisy_psnr = sum(psnr(s["noisy"], s["clean"]) for s in val_samples) / len(val_samples)
    initial_psnr, _, _ = evaluate(model, val_samples)
    history = [{"epoch": 0, "step": 0, "train_mse": None,
                "val_psnr_db": initial_psnr, "learning_rate": CONFIG["learning_rate"]}]
    best_score, best_epoch, step = float("-inf"), None, 0
    started = time.perf_counter()

    with (OUTPUT / "training_steps.csv").open("w", newline="") as step_file, \
         (OUTPUT / "validation_per_image.csv").open("w", newline="") as val_file:
        step_writer = csv.DictWriter(step_file, fieldnames=["epoch", "step", "train_mse", "learning_rate"])
        val_writer = csv.DictWriter(val_file, fieldnames=["epoch", "path", "psnr_db"])
        step_writer.writeheader()
        val_writer.writeheader()
        for epoch in range(1, CONFIG["epochs"] + 1):
            model.train()  # 验证后必须切回训练行为，让 BN 使用训练批次统计量。
            epoch_losses = []
            learning_rate = optimizer.param_groups[0]["lr"]
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                predicted_noise = model.predict_noise(batch["noisy"])
                loss = criterion(predicted_noise, batch["noise"])
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite loss")
                loss.backward()
                optimizer.step()
                step += 1
                epoch_losses.append(loss.item())
                step_writer.writerow({"epoch": epoch, "step": step, "train_mse": loss.item(), "learning_rate": learning_rate})
            scheduler.step()
            mean_loss = sum(epoch_losses) / len(epoch_losses)
            val_score = None
            improved = False
            if epoch % CONFIG["validate_every_epochs"] == 0 or epoch == CONFIG["epochs"]:
                val_score, rows, _ = evaluate(model, val_samples)
                val_writer.writerows({"epoch": epoch, **row} for row in rows)
                if val_score > best_score:
                    best_score, best_epoch, improved = val_score, epoch, True
            history.append({"epoch": epoch, "step": step, "train_mse": mean_loss,
                            "val_psnr_db": val_score, "learning_rate": learning_rate})
            checkpoint = {"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                          "scheduler_state_dict": scheduler.state_dict(), "epoch": epoch, "step": step,
                          "best_val_psnr_db": best_score, "best_epoch": best_epoch, "config": config,
                          "torch_rng_state": torch.get_rng_state(), "data_rng_state": train_data.generator.get_state(),
                          "loader_rng_state": loader_generator.get_state()}
            torch.save(checkpoint, OUTPUT / "latest.pt")
            if improved:
                torch.save(checkpoint, OUTPUT / "best.pt")
            (OUTPUT / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            step_file.flush()
            val_file.flush()
            val_label = f"{val_score:.3f} dB" if val_score is not None else "not evaluated"
            print(f"epoch={epoch:02d}, steps={step}, train MSE={mean_loss:.6f}, val={val_label}, best epoch={best_epoch}", flush=True)

    # 对保存的最佳模型重新加载并重新评价，确认 checkpoint 与日志一致。
    best_model = TrainDnCNN()
    best_checkpoint = torch.load(OUTPUT / "best.pt", map_location="cpu", weights_only=True)
    best_model.load_state_dict(best_checkpoint["model_state_dict"])
    loaded_score, per_image, restored = evaluate(best_model, val_samples)
    assert abs(loaded_score - best_score) < 1e-7
    latest_checkpoint = torch.load(OUTPUT / "latest.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(latest_checkpoint["model_state_dict"])
    latest_score, _, _ = evaluate(model, val_samples)
    assert abs(latest_score - history[-1]["val_psnr_db"]) < 1e-7
    report = {"scope": "short natural-image baseline, not full paper reproduction",
              "noisy_val_mean_psnr_db": noisy_psnr, "initial_model_val_mean_psnr_db": initial_psnr,
              "best_val_mean_psnr_db": loaded_score, "best_epoch": best_epoch,
              "latest_val_mean_psnr_db": latest_score, "latest_epoch": CONFIG["epochs"],
              "training_steps": step, "elapsed_seconds": time.perf_counter() - started,
              "checkpoint_reload_verified": True, "test_images_evaluated": 0,
              "metric_protocol": CONFIG["metric_protocol"], "best_model_per_image": per_image}
    (OUTPUT / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # 固定展示验证清单中的前三张，避免按结果好坏选择示例。
    canvas = Image.new("RGB", (640, 680), "white")
    draw = ImageDraw.Draw(canvas)
    for col, label in enumerate(["Clean", "Noisy: sigma=25", f"Our DnCNN: epoch {best_epoch}"]):
        draw.text((10 + col * 210, 8), label, fill="black")
    for row in range(3):
        sample = val_samples[row]
        for col, tensor in enumerate([sample["clean"], sample["noisy"], restored[row]]):
            image = to_display_image(tensor[0].numpy())
            image.thumbnail((200, 200))
            canvas.paste(image, (10 + col * 210, 30 + row * 215))
        draw.text((10, 215 + row * 215), Path(sample["path"]).name, fill="black")
        draw.text((430, 215 + row * 215), f"PSNR: {per_image[row]['psnr_db']:.2f} dB", fill="black")
    canvas.save(OUTPUT / "comparison.png")
    np.savez_compressed(OUTPUT / "preview_arrays.npz",
                        clean=np.stack([s["clean"].numpy() for s in val_samples[:3]]),
                        noisy=np.stack([s["noisy"].numpy() for s in val_samples[:3]]),
                        restored=np.stack([s.numpy() for s in restored[:3]]))
    print(json.dumps({k: v for k, v in report.items() if k != "best_model_per_image"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
