"""第六课：冻结 sigma=25 基线，在同一验证集上改变噪声强度。

不训练，不挑选新 checkpoint，不读取 Set12。指标与第五课保持一致。
"""

import csv
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from lesson_01_noise import to_display_image
from lesson_03_train import TrainDnCNN
from lesson_04_data import NaturalDenoisingDataset
from lesson_05_baseline import psnr

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/lesson_06_noise_sweep"
SIGMAS = [0, 5, 10, 15, 25, 35, 50, 75]
EXAMPLE_INDEX = 1  # 预先固定为验证清单第二张，与第五课展示过的样例一致。
CROP = (108, 0, 172, 64)  # 固定同一区域，不按结果重新挑选。


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    weight_path = ROOT / "outputs/lesson_05_sigma25/best.pt"
    digest_before = hashlib.sha256(weight_path.read_bytes()).hexdigest()
    checkpoint = torch.load(weight_path, map_location="cpu", weights_only=True)
    manifest_hash = hashlib.sha256((ROOT / "data/manifest.json").read_bytes()).hexdigest()
    assert manifest_hash == checkpoint["config"]["manifest_sha256"]
    model = TrainDnCNN()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    initial_state = {name: value.clone() for name, value in model.state_dict().items()}
    rows, summary, examples = [], [], {}
    # 缓存统一标准噪声，显式保证跨 sigma 只改变幅度。
    base_dataset = NaturalDenoisingDataset("val", sigma=255, seed=checkpoint["config"]["data_seed"])
    base_samples = [base_dataset[i] for i in range(len(base_dataset))]
    with torch.inference_mode():
        for sigma in SIGMAS:
            level_rows = []
            for index, sample in enumerate(base_samples):
                clean = sample["clean"]
                noisy = clean + sample["noise"] * (sigma / 255.0)
                restored = model(noisy.unsqueeze(0))[0]
                assert torch.isfinite(restored).all()
                input_psnr = psnr(noisy, clean)
                output_psnr = psnr(restored, clean)
                input_mse = ((noisy.double() - clean.double()) ** 2).mean().item()
                output_mse = ((restored.double() - clean.double()) ** 2).mean().item()
                item = {"sigma": sigma, "path": sample["path"], "input_psnr_db": input_psnr,
                        "output_psnr_db": output_psnr, "input_mse": input_mse,
                        "output_mse": output_mse, "improved": output_mse < input_mse}
                rows.append(item)
                level_rows.append(item)
                if index == EXAMPLE_INDEX:
                    examples[sigma] = {"clean": clean[0].numpy(), "noisy": noisy[0].numpy(),
                                       "restored": restored[0].numpy(), "path": sample["path"]}
            mean_input = sum(r["input_psnr_db"] for r in level_rows) / len(level_rows)
            mean_output = sum(r["output_psnr_db"] for r in level_rows) / len(level_rows)
            item = {"sigma": sigma,
                    "input_mean_psnr_db": mean_input if math.isfinite(mean_input) else None,
                    "output_mean_psnr_db": mean_output,
                    "gain_db": mean_output - mean_input if math.isfinite(mean_input) else None,
                    "improved_images": sum(r["improved"] for r in level_rows),
                    "total_images": len(level_rows)}
            summary.append(item)
            print(json.dumps(item), flush=True)
    # sigma=25 必须复现基线评估，否则先排查协议或数据不一致。
    score25 = next(row["output_mean_psnr_db"] for row in summary if row["sigma"] == 25)
    baseline = json.loads((ROOT / "outputs/lesson_05_sigma25/metrics.json").read_text())
    assert abs(score25 - baseline["best_val_mean_psnr_db"]) < 1e-7
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, initial_state[name]), f"Model state changed: {name}"
    assert hashlib.sha256(weight_path.read_bytes()).hexdigest() == digest_before
    with (OUTPUT / "per_image.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {"checkpoint": str(weight_path.relative_to(ROOT)), "checkpoint_sha256": digest_before,
              "checkpoint_epoch": checkpoint["epoch"], "train_sigma": 25, "eval_sigmas": SIGMAS,
              "split": "val", "manifest_sha256": manifest_hash, "data_seed": checkpoint["config"]["data_seed"],
              "metric_protocol": checkpoint["config"]["metric_protocol"],
              "same_standard_noise_across_sigmas": True, "state_unchanged_verified": True,
              "sigma25_matches_lesson05": True, "training_updates": 0, "test_set_evaluations": 0,
              "null_note": "At sigma=0 input PSNR is +infinity; input PSNR and gain are null in JSON",
              "scope": "single checkpoint and one fixed noise realization per image; not causal isolation of mismatch from task difficulty",
              "summary": summary}
    (OUTPUT / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

    # 固定局部对比；每列、每行采用相同显示范围，不单独增强对比度。
    shown_sigmas = [0, 5, 25, 50]
    canvas = Image.new("RGB", (580, 790), "white")
    draw = ImageDraw.Draw(canvas)
    for col, title in enumerate(["Clean crop", "Input crop", "DnCNN-25 output"]):
        draw.text((30 + col * 185, 8), title, fill="black")
    for row, sigma in enumerate(shown_sigmas):
        sample = examples[sigma]
        y = 45 + row * 185
        draw.text((10, y - 17), f"sigma = {sigma}", fill="black")
        for col, key in enumerate(["clean", "noisy", "restored"]):
            image = to_display_image(sample[key]).crop(CROP).resize((168, 168), Image.Resampling.NEAREST)
            canvas.paste(image, (10 + col * 190, y))
        np.savez_compressed(OUTPUT / f"example_sigma_{sigma}.npz", **{k: sample[k] for k in ["clean", "noisy", "restored"]})
    canvas.save(OUTPUT / "detail_comparison.png")
    (OUTPUT / "example.json").write_text(json.dumps({"path": examples[25]["path"], "validation_index": EXAMPLE_INDEX,
                                                   "crop_xyxy": CROP, "shown_sigmas": shown_sigmas}, indent=2))

    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    finite = [r for r in summary if r["input_mean_psnr_db"] is not None]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].plot(SIGMAS, [r["output_mean_psnr_db"] for r in summary], "o-", color="#148565", label="DnCNN trained at 25")
    axes[0].plot([r["sigma"] for r in finite], [r["input_mean_psnr_db"] for r in finite], "o--", color="#888888", label="Noisy input")
    axes[0].set(xlabel="Evaluation noise sigma (0-255 scale)", ylabel="Mean per-image PSNR (dB)", title="Restoration quality")
    axes[0].text(0.03, 0.03, "Clean input at sigma=0 has infinite PSNR (not plotted)", transform=axes[0].transAxes, fontsize=7)
    axes[0].legend(fontsize=8)
    colors = ["#148565" if r["gain_db"] >= 0 else "#d45a36" for r in finite]
    axes[1].bar([r["sigma"] for r in finite], [r["gain_db"] for r in finite], width=3.5, color=colors)
    axes[1].axhline(0, color="#555555", linewidth=1)
    axes[1].set(xlabel="Evaluation noise sigma (0-255 scale)", ylabel="Output PSNR minus input PSNR (dB)", title="Does processing help?")
    for ax in axes:
        ax.axvline(25, color="#d29020", linestyle=":", label="Training sigma")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Frozen DnCNN | 40 fixed validation images | only noise strength changes", fontsize=11)
    fig.savefig(OUTPUT / "noise_sweep.png", dpi=180)
    fig.savefig(OUTPUT / "noise_sweep.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
