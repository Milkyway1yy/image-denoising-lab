"""用已保存的训练记录绘图；不重跑训练。"""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/lesson_05_sigma25"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    history = json.loads((OUTPUT / "history.json").read_text())
    metrics = json.loads((OUTPUT / "metrics.json").read_text())
    train = [r for r in history if r["train_mse"] is not None]
    val = [r for r in history if r["val_psnr_db"] is not None]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    axes[0].plot([r["epoch"] for r in train], [r["train_mse"] for r in train], color="#2563eb", marker=".")
    axes[0].set(xlabel="Epoch", ylabel="Mean training MSE (log scale)", title="Training patches: lower is better", yscale="log")
    axes[1].plot([r["epoch"] for r in val], [r["val_psnr_db"] for r in val], color="#148565", marker="o", markersize=4, label="Our DnCNN")
    axes[1].axhline(metrics["noisy_val_mean_psnr_db"], color="#8b8b8b", linestyle="--", label="Noisy input")
    axes[1].scatter([metrics["best_epoch"]], [metrics["best_val_mean_psnr_db"]], color="#dc6b18", s=65, zorder=5,
                    label=f"Best: epoch {metrics['best_epoch']}")
    axes[1].set(xlabel="Epoch", ylabel="Mean per-image PSNR (dB)", title="40 fixed validation images: higher is better")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(fontsize=8)
    fig.suptitle("DnCNN from scratch | sigma = 25 | 360 train / 40 validation", fontsize=12)
    fig.savefig(OUTPUT / "learning_curves.png", dpi=180)
    fig.savefig(OUTPUT / "learning_curves.pdf")
    plt.close(fig)
    print(OUTPUT / "learning_curves.png")


if __name__ == "__main__":
    main()
