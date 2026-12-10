"""第二课：用 KAIR 官方 dncnn_25 权重完成一次去噪。

本文件是独立教学实现，结构与官方 BN 已合并的 17 层模型一致。
结构来源：https://github.com/cszn/KAIR/blob/master/models/network_dncnn.py
配置来源：https://github.com/cszn/KAIR/blob/master/main_test_dncnn.py
本课只做推理，不进行训练。模型只接收 noisy，不接收 clean 或真实 noise。
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn

from lesson_01_noise import make_clean_image, to_display_image


ROOT = Path(__file__).resolve().parent
WEIGHT_URL = "https://github.com/cszn/KAIR/releases/download/v1.0/dncnn_25.pth"


class DnCNN(nn.Module):
    """官方推理权重对应的结构：16 次 Conv+ReLU，最后一次 Conv。

    官方这份权重已把 BatchNorm 合并进卷积，故此处没有单独的 BN。
    未来从头训练时会另建含 BN 的标准训练结构。
    """

    def __init__(self):
        super().__init__()
        layers = [nn.Conv2d(1, 64, kernel_size=3, padding=1), nn.ReLU()]
        for _ in range(15):
            layers.extend([nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU()])
        layers.append(nn.Conv2d(64, 1, kernel_size=3, padding=1))
        self.model = nn.Sequential(*layers)

    def predict_noise(self, noisy):
        return self.model(noisy)

    def forward(self, noisy):
        # 与官方接口一致：直接返回恢复图，而不是返回噪声。
        return noisy - self.predict_noise(noisy)


def quality(estimate, clean):
    """按未截断、未量化的浮点数组评价；像素参考峰值为 1。"""
    mse = np.mean((estimate.astype(np.float64) - clean.astype(np.float64)) ** 2)
    return {"mse": float(mse), "psnr_db": float(-10 * math.log10(mse)) if mse else float("inf")}


def main():
    torch.set_num_threads(2)
    output = ROOT / "outputs" / "lesson_02"
    output.mkdir(parents=True, exist_ok=True)
    weight_path = ROOT / "model_zoo" / "dncnn_25.pth"

    # 与第一课默认设置一致，同一教学图、同一随机种子、sigma=25。
    clean = np.asarray(make_clean_image(), dtype=np.float32) / 255.0
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 1, clean.shape).astype(np.float32) * (25 / 255.0)
    noisy = clean + noise

    # [H,W] → [N,C,H,W]，此处 N=1 张图，C=1 个灰度通道。
    noisy_tensor = torch.from_numpy(noisy)[None, None, :, :]
    clean_tensor = torch.from_numpy(clean)[None, None, :, :]
    noise_tensor = torch.from_numpy(noise)[None, None, :, :]

    # 结构决定计算方式，权重提供已经学到的数值。严格检查二者匹配。
    model = DnCNN()
    weights = torch.load(weight_path, map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    model.eval()

    with torch.inference_mode():
        predicted_noise = model.predict_noise(noisy_tensor)
        restored_tensor = noisy_tensor - predicted_noise
        noise_mse = torch.mean((predicted_noise - noise_tensor) ** 2).item()
        image_mse = torch.mean((restored_tensor - clean_tensor) ** 2).item()
    # 在 y=x+n 且无截断的前提下，两种 MSE 数学上相同，仅有浮点舍入差异。
    assert math.isclose(noise_mse, image_mse, rel_tol=1e-5, abs_tol=1e-9)
    restored = restored_tensor[0, 0].numpy()
    assert restored.shape == clean.shape and np.isfinite(restored).all()

    report = {
        "image": "synthetic teaching image, 320x320; not a benchmark dataset",
        "sigma_255_scale": 25,
        "seed": 42,
        "device": "cpu",
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "weights_url": WEIGHT_URL,
        "weights_sha256": hashlib.sha256(weight_path.read_bytes()).hexdigest(),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "input_shape": list(noisy_tensor.shape),
        "metric_protocol": "raw float arrays; peak=1; no clipping, quantization or border crop",
        "noisy": quality(noisy, clean),
        "restored": quality(restored, clean),
        "noise_prediction_mse": noise_mse,
        "image_reconstruction_mse": image_mse,
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    panels = [("Clean", clean), ("Noisy: sigma = 25", noisy), ("DnCNN restored", restored)]
    canvas = Image.new("RGB", (1000, 540), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (label, array) in enumerate(panels):
        left = 10 + index * 330
        view = to_display_image(array)
        draw.text((left, 12), label, fill="black")
        canvas.paste(view, (left, 35))
        # 下方放大同一细线区域，不对三张图分别调节亮度。
        detail = view.crop((20, 200, 100, 280)).resize((160, 160), Image.Resampling.NEAREST)
        canvas.paste(detail, (left, 375))
        slug = ["clean", "noisy", "restored"][index]
        view.save(output / f"{slug}.png")
        np.save(output / f"{slug}.npy", array)
    np.save(output / "predicted_noise.npy", predicted_noise[0, 0].numpy())
    canvas.save(output / "comparison.png")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"对比图：{output / 'comparison.png'}")


if __name__ == "__main__":
    main()
