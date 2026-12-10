"""第三课：从随机参数训练一个含 BatchNorm 的 17 层 DnCNN。

小规模合成数据实验，只演示训练流程，不复现论文指标。
运行：.venv/bin/python -u lesson_03_train.py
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

from lesson_01_noise import to_display_image

ROOT = Path(__file__).resolve().parent
STEPS, BATCH_SIZE, LR, SIGMA = 200, 8, 0.001, 25


class TrainDnCNN(nn.Module):
    """与第二课接口一致：predict_noise 返回噪声，forward 返回恢复图。"""

    def __init__(self):
        super().__init__()
        layers = [nn.Conv2d(1, 64, 3, padding=1), nn.ReLU()]
        for _ in range(15):
            layers.extend([
                nn.Conv2d(64, 64, 3, padding=1, bias=False),
                nn.BatchNorm2d(64), nn.ReLU(),
            ])
        layers.append(nn.Conv2d(64, 1, 3, padding=1))
        self.layers = nn.Sequential(*layers)

    def predict_noise(self, noisy):
        return self.layers(noisy)

    def forward(self, noisy):
        return noisy - self.predict_noise(noisy)


def make_dataset(seed, count):
    """独立生成灰度图块，包含渐变、曲线纹理和矩形边缘。"""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:40, 0:40].astype(np.float32) / 39
    images = []
    for _ in range(count):
        array = rng.uniform(0.25, 0.65) + rng.uniform(-0.15, 0.15) * xx
        angle = rng.uniform(0, np.pi)
        wave = np.sin(2 * np.pi * rng.uniform(1, 5) *
                      (np.cos(angle) * xx + np.sin(angle) * yy) + rng.uniform(0, 6))
        array = array + rng.uniform(0.02, 0.15) * wave
        for _ in range(2):
            x, y = rng.integers(2, 25, size=2)
            w, h = rng.integers(5, 16, size=2)
            array[y:y+h, x:x+w] = rng.uniform(0.15, 0.85)
        images.append(np.clip(array, 0, 1).astype(np.float32))
    return torch.from_numpy(np.stack(images)[:, None])


@torch.inference_mode()
def evaluate(model, noisy, clean):
    model.eval()
    restored = torch.cat([model(chunk) for chunk in noisy.split(4)])
    mse = ((restored - clean) ** 2).mean().item()
    return {"mse": mse, "psnr_db": -10 * math.log10(mse)}, restored


def main():
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    output = ROOT / "outputs" / "lesson_03"
    output.mkdir(parents=True, exist_ok=True)
    train_clean = make_dataset(seed=100, count=64)
    val_clean = make_dataset(seed=200, count=12)
    # 先分开生成图像，再加噪；检查验证图不与训练图完全相同。
    train_hashes = {hashlib.sha256(x.numpy().tobytes()).hexdigest() for x in train_clean}
    val_hashes = {hashlib.sha256(x.numpy().tobytes()).hexdigest() for x in val_clean}
    assert train_hashes.isdisjoint(val_hashes)
    val_generator = torch.Generator().manual_seed(300)
    val_noisy = val_clean + torch.randn(val_clean.shape, generator=val_generator) * (SIGMA / 255)
    # 验证噪声固定，训练每一步都会重新生成噪声。
    train_generator = torch.Generator().manual_seed(400)
    model = TrainDnCNN()  # 不加载第二课的官方预训练权重。
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()
    before, before_images = evaluate(model, val_noisy, val_clean)
    noisy_mse = ((val_noisy - val_clean) ** 2).mean().item()
    baseline = {"mse": noisy_mse, "psnr_db": -10 * math.log10(noisy_mse)}
    evaluations = [{"step": 0, **before}]
    first_weight_before = model.layers[0].weight.detach().clone()
    started = time.perf_counter()

    with (output / "training_log.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["step", "batch_train_mse", "validation_mse", "validation_psnr_db"])
        writer.writeheader()
        for step in range(1, STEPS + 1):
            model.train()
            indices = torch.randint(len(train_clean), (BATCH_SIZE,), generator=train_generator)
            clean = train_clean[indices]
            noise = torch.randn(clean.shape, generator=train_generator) * (SIGMA / 255)
            noisy = clean + noise

            # 一次训练更新的核心五步：清梯度、预测、算损失、求梯度、更新参数。
            optimizer.zero_grad(set_to_none=True)
            predicted_noise = model.predict_noise(noisy)
            loss = criterion(predicted_noise, noise)
            loss.backward()
            if step == 1:
                first_gradient_norm = model.layers[0].weight.grad.norm().item()
            optimizer.step()
            if step == 1:
                first_weight_change = (model.layers[0].weight.detach() - first_weight_before).norm().item()

            assert torch.isfinite(loss), "训练出现非有限损失"
            row = {"step": step, "batch_train_mse": loss.item()}
            if step % 50 == 0:
                score, _ = evaluate(model, val_noisy, val_clean)
                evaluations.append({"step": step, **score})
                row.update(validation_mse=score["mse"], validation_psnr_db=score["psnr_db"])
                print(f"step={step}, train MSE={loss.item():.6f}, val PSNR={score['psnr_db']:.2f} dB", flush=True)
            writer.writerow(row)
            file.flush()

    after, restored = evaluate(model, val_noisy, val_clean)
    checkpoint = {"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                  "step": STEPS, "sigma": SIGMA, "learning_rate": LR}
    torch.save(checkpoint, output / "checkpoint.pt")
    # 保存后重载，检查结果一致，避免只留下无法复用的结果图。
    reloaded = TrainDnCNN()
    reloaded.load_state_dict(torch.load(output / "checkpoint.pt", weights_only=True)["model_state_dict"])
    _, restored_again = evaluate(reloaded, val_noisy, val_clean)
    torch.testing.assert_close(restored_again, restored)

    report = {"scope": "synthetic teaching experiment, not paper reproduction",
              "train_images": 64, "validation_images": 12, "image_size": [40, 40],
              "steps": STEPS, "batch_size": BATCH_SIZE, "learning_rate": LR, "sigma": SIGMA,
              "device": "cpu", "torch_version": torch.__version__,
              "metric_protocol": "pooled MSE over 12 fixed validation images, raw floats, peak 1, no crop or clipping; PSNR derived from pooled MSE",
              "parameter_count": sum(p.numel() for p in model.parameters()),
              "noisy_baseline": baseline, "random_model": before, "trained_model": after,
              "validation_history": evaluations, "first_layer_gradient_norm_at_step_1": first_gradient_norm,
              "first_layer_weight_change_norm_at_step_1": first_weight_change,
              "checkpoint_reload_verified": True, "elapsed_seconds": time.perf_counter() - started}
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez(output / "validation_results.npz", clean=val_clean.numpy(), noisy=val_noisy.numpy(),
             before=before_images.numpy(), after=restored.numpy())
    canvas = Image.new("RGB", (850, 660), "white")
    draw = ImageDraw.Draw(canvas)
    for col, (label, tensor) in enumerate([("Clean", val_clean), ("Noisy", val_noisy),
                                           ("Random model", before_images), ("After 200 steps", restored)]):
        draw.text((10 + col * 210, 10), label, fill="black")
        for row in range(3):
            panel = to_display_image(tensor[row, 0].numpy()).resize((200, 200), Image.Resampling.NEAREST)
            canvas.paste(panel, (10 + col * 210, 35 + row * 205))
    canvas.save(output / "comparison.png")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
