"""第七课：固定强度 vs 混合强度，等预算配对比较。

每张训练图块独立采样 sigma~Uniform[0,50)，其余随机流与第五课一致。
两组都评估第900步，不按不同验证条件挑选 checkpoint。不读测试集。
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
from torch import nn
from torch.utils.data import DataLoader

from lesson_01_noise import to_display_image
from lesson_03_train import TrainDnCNN
from lesson_04_data import NaturalDenoisingDataset
from lesson_05_baseline import evaluate, psnr
from lesson_06_noise_sweep import CROP, EXAMPLE_INDEX, SIGMAS

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/lesson_07_mixed_noise"
BASE = ROOT / "outputs/lesson_05_sigma25"
SIGMA_SEED = 707


def model_hash(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def train_mixed(config, baseline_checkpoint):
    if (OUTPUT / "latest.pt").exists():
        raise RuntimeError("Partial/completed training exists; do not overwrite it")
    torch.manual_seed(config["model_seed"])
    data = NaturalDenoisingDataset("train", sigma=255, patch_size=config["patch_size"], seed=config["data_seed"])
    shadow = NaturalDenoisingDataset("train", sigma=25, patch_size=config["patch_size"], seed=config["data_seed"])
    generator = torch.Generator().manual_seed(config["loader_seed"])
    shadow_generator = torch.Generator().manual_seed(config["loader_seed"])
    loader = DataLoader(data, batch_size=config["batch_size"], shuffle=True, num_workers=0, generator=generator)
    shadow_loader = DataLoader(shadow, batch_size=config["batch_size"], shuffle=True, num_workers=0, generator=shadow_generator)
    sigma_generator = torch.Generator().manual_seed(SIGMA_SEED)
    val_data = NaturalDenoisingDataset("val", sigma=25, seed=config["data_seed"])
    val_samples = [val_data[i] for i in range(len(val_data))]
    model = TrainDnCNN()
    initialization_hash = model_hash(model)
    initial_score, _, _ = evaluate(model, val_samples)
    baseline_history = json.loads((BASE / "history.json").read_text())
    assert abs(initial_score - baseline_history[0]["val_psnr_db"]) < 1e-7
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=config["lr_milestones"], gamma=config["lr_gamma"])
    criterion = nn.MSELoss()
    history = [{"epoch": 0, "step": 0, "train_mse": None, "val25_psnr_db": initial_score}]
    with (BASE / "training_steps.csv").open() as file:
        baseline_first_loss = float(next(csv.DictReader(file))["train_mse"])
    baseline_first_loss_verified = False
    start, step, sigma_values = time.perf_counter(), 0, []
    with (OUTPUT / "training_steps.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["epoch", "step", "train_mse", "learning_rate", "mean_sigma"])
        writer.writeheader()
        for epoch in range(1, config["epochs"] + 1):
            model.train()
            losses = []
            lr = optimizer.param_groups[0]["lr"]
            for batch, fixed_batch in zip(loader, shadow_loader, strict=True):
                # 全部900个批次核对：源图次序、增强后图块、标准噪声都与固定组相同。
                assert batch["path"] == fixed_batch["path"]
                assert torch.equal(batch["clean"], fixed_batch["clean"])
                assert torch.equal(batch["noise"] * (25 / 255.0), fixed_batch["noise"])
                if step == 0:
                    probe = copy.deepcopy(model).train()
                    # 与原训练使用相同的梯度模式，避免后端在 no_grad 路径上的微小舍入差异。
                    probe_loss = criterion(probe.predict_noise(fixed_batch["noisy"]), fixed_batch["noise"]).item()
                    assert abs(probe_loss - baseline_first_loss) < 1e-8, (probe_loss, baseline_first_loss)
                    baseline_first_loss_verified = True
                    del probe
                clean, standard_noise = batch["clean"], batch["noise"]
                # 独立随机数发生器，避免抽 sigma 改变图块/标准噪声的抽样序列。
                sigmas = torch.rand((clean.shape[0], 1, 1, 1), generator=sigma_generator) * 50.0
                noise = standard_noise * (sigmas / 255.0)
                noisy = clean + noise
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model.predict_noise(noisy), noise)
                assert torch.isfinite(loss)
                loss.backward()
                optimizer.step()
                step += 1
                losses.append(loss.item())
                sigma_values.extend(sigmas.flatten().tolist())
                writer.writerow({"epoch": epoch, "step": step, "train_mse": loss.item(),
                                 "learning_rate": lr, "mean_sigma": sigmas.mean().item()})
            scheduler.step()
            val_score = None
            if epoch % config["validate_every_epochs"] == 0:
                val_score, _, _ = evaluate(model, val_samples)
            history.append({"epoch": epoch, "step": step, "train_mse": float(np.mean(losses)),
                            "val25_psnr_db": val_score, "learning_rate": lr})
            state = {"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                     "scheduler_state_dict": scheduler.state_dict(), "epoch": epoch, "step": step,
                     "config": config, "torch_rng_state": torch.get_rng_state(),
                     "data_rng_state": data.generator.get_state(), "loader_rng_state": generator.get_state(),
                     "sigma_rng_state": sigma_generator.get_state()}
            torch.save(state, OUTPUT / "latest.pt")
            (OUTPUT / "history.json").write_text(json.dumps(history, indent=2))
            file.flush()
            label = f"{val_score:.3f}" if val_score is not None else "not evaluated"
            print(f"mixed epoch={epoch:02d}, step={step}, train MSE={np.mean(losses):.6f}, val sigma25 PSNR={label}", flush=True)
    assert step == baseline_checkpoint["step"] == 900
    assert torch.equal(data.generator.get_state(), baseline_checkpoint["data_rng_state"])
    assert torch.equal(generator.get_state(), baseline_checkpoint["loader_rng_state"])
    audit = {"initial_model_sha256": initialization_hash, "initial_val_score_matches_baseline": True,
             "first_fixed_batch_loss_matches_original_run": baseline_first_loss_verified,
             "paired_training_batches_checked": step, "data_and_loader_final_rng_match_baseline": True,
             "sampled_sigma_count": len(sigma_values), "sampled_sigma_mean": float(np.mean(sigma_values)),
             "sampled_sigma_mean_square": float(np.mean(np.square(sigma_values))),
             "training_seconds": time.perf_counter() - start,
             "checkpoint_selection": "final step 900 for BOTH models; validation is monitoring only"}
    (OUTPUT / "training_audit.json").write_text(json.dumps(audit, indent=2))
    np.save(OUTPUT / "training_sigmas.npy", np.array(sigma_values, dtype=np.float32))
    reloaded = TrainDnCNN()
    reloaded.load_state_dict(torch.load(OUTPUT / "latest.pt", weights_only=True)["model_state_dict"])
    assert model_hash(reloaded) == model_hash(model)
    torch.save(state, OUTPUT / "final.pt")


def compare(config, baseline_checkpoint):
    fixed, mixed = TrainDnCNN().eval(), TrainDnCNN().eval()
    fixed.load_state_dict(baseline_checkpoint["model_state_dict"])
    mixed_checkpoint = torch.load(OUTPUT / "final.pt", map_location="cpu", weights_only=True)
    assert mixed_checkpoint["step"] == baseline_checkpoint["step"] == 900
    mixed.load_state_dict(mixed_checkpoint["model_state_dict"])
    hashes = [model_hash(m) for m in (fixed, mixed)]
    dataset = NaturalDenoisingDataset("val", sigma=255, seed=config["data_seed"])
    samples = [dataset[i] for i in range(len(dataset))]
    rows, summaries, examples = [], [], {}
    previous = json.loads((ROOT / "outputs/lesson_06_noise_sweep/metrics.json").read_text())
    with torch.inference_mode():
        for sigma in SIGMAS:
            group = []
            for index, sample in enumerate(samples):
                clean = sample["clean"]
                noisy = clean + sample["noise"] * (sigma / 255.0)
                a, b = fixed(noisy.unsqueeze(0))[0], mixed(noisy.unsqueeze(0))[0]
                assert torch.isfinite(a).all() and torch.isfinite(b).all()
                input_score, a_score, b_score = psnr(noisy, clean), psnr(a, clean), psnr(b, clean)
                row = {"sigma": sigma, "path": sample["path"], "input_psnr_db": input_score,
                       "fixed_psnr_db": a_score, "mixed_psnr_db": b_score, "mixed_minus_fixed_db": b_score-a_score}
                group.append(row)
                rows.append(row)
                if index == EXAMPLE_INDEX:
                    examples[sigma] = {"clean": clean[0].numpy(), "noisy": noisy[0].numpy(),
                                       "fixed": a[0].numpy(), "mixed": b[0].numpy(), "path": sample["path"]}
            mean_input = float(np.mean([r["input_psnr_db"] for r in group]))
            mean_a = float(np.mean([r["fixed_psnr_db"] for r in group]))
            mean_b = float(np.mean([r["mixed_psnr_db"] for r in group]))
            prior = next(r for r in previous["summary"] if r["sigma"] == sigma)
            assert abs(mean_a - prior["output_mean_psnr_db"]) < 1e-7
            item = {"sigma": sigma, "input_mean_psnr_db": mean_input if math.isfinite(mean_input) else None,
                    "fixed_mean_psnr_db": mean_a, "mixed_mean_psnr_db": mean_b,
                    "mixed_minus_fixed_db": mean_b-mean_a,
                    "mixed_better_than_fixed_images": sum(r["mixed_psnr_db"] > r["fixed_psnr_db"] for r in group),
                    "mixed_better_than_input_images": sum(r["mixed_psnr_db"] > r["input_psnr_db"] for r in group),
                    "fixed_better_than_input_images": sum(r["fixed_psnr_db"] > r["input_psnr_db"] for r in group),
                    "total_images": len(group)}
            summaries.append(item)
            print(json.dumps(item), flush=True)
    assert [model_hash(m) for m in (fixed, mixed)] == hashes
    with (OUTPUT / "paired_per_image.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {"scope": "one paired seed, short training budget; validation exploration only",
              "train_sigmas": {"fixed": 25, "mixed": "independent Uniform[0,50) per patch"},
              "checkpoint_steps": {"fixed": 900, "mixed": 900}, "metric_protocol": config["metric_protocol"],
              "fixed_baseline_reproduced_all_sigmas": True, "states_unchanged_during_eval": True,
              "test_images_evaluated": 0, "summary": summaries,
              "null_note": "sigma=0 clean input has infinite PSNR, represented as null"}
    (OUTPUT / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    plot_results(summaries, examples)


def plot_results(summary, examples):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for key, label, color in [("fixed_mean_psnr_db", "Fixed sigma=25", "#376eb9"),
                              ("mixed_mean_psnr_db", "Mixed sigma in [0,50)", "#148565")]:
        axes[0].plot(SIGMAS, [r[key] for r in summary], "o-", label=label, color=color)
    finite = [r for r in summary if r["input_mean_psnr_db"] is not None]
    axes[0].plot([r["sigma"] for r in finite], [r["input_mean_psnr_db"] for r in finite], "--", color="#888888", label="Input")
    axes[0].set(xlabel="Evaluation noise sigma", ylabel="Mean per-image PSNR (dB)", title="Same inputs; both models at step 900")
    axes[0].legend(fontsize=8)
    axes[1].bar(SIGMAS, [r["mixed_minus_fixed_db"] for r in summary], width=3.5,
                color=["#148565" if r["mixed_minus_fixed_db"] >= 0 else "#d45a36" for r in summary])
    axes[1].axhline(0, color="#555555", linewidth=1)
    axes[1].set(xlabel="Evaluation noise sigma", ylabel="Mixed minus fixed PSNR (dB)", title="Where does mixed training help?")
    for ax in axes:
        ax.axvline(50, linestyle=":", color="#bd9441")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Noise-distribution comparison | 360 train / 40 validation | one paired seed", fontsize=11)
    fig.savefig(OUTPUT / "comparison_curve.png", dpi=180)
    fig.savefig(OUTPUT / "comparison_curve.pdf")
    plt.close(fig)
    canvas = Image.new("RGB", (760, 790), "white")
    draw = ImageDraw.Draw(canvas)
    for col, label in enumerate(["Clean", "Input", "Fixed sigma=25", "Mixed sigma 0-50"]):
        draw.text((10 + col*190, 8), label, fill="black")
    for row, sigma in enumerate([0, 5, 25, 50]):
        y = 45 + row*185
        draw.text((10, y-17), f"sigma={sigma}", fill="black")
        sample = examples[sigma]
        for col, key in enumerate(["clean", "noisy", "fixed", "mixed"]):
            image = to_display_image(sample[key]).crop(CROP).resize((168,168), Image.Resampling.NEAREST)
            canvas.paste(image, (10+col*190, y))
        np.savez_compressed(OUTPUT/f"example_sigma_{sigma}.npz", **{k:sample[k] for k in ["clean","noisy","fixed","mixed"]})
    canvas.save(OUTPUT / "detail_comparison.png")
    (OUTPUT/"example.json").write_text(json.dumps({"path": examples[25]["path"], "crop_xyxy": CROP,
                                                 "selection": "same preselected image and crop as lesson 06"}, indent=2))


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    baseline_checkpoint = torch.load(BASE/"latest.pt", map_location="cpu", weights_only=True)
    config = json.loads((BASE/"config.json").read_text())
    assert hashlib.sha256((ROOT/"data/manifest.json").read_bytes()).hexdigest() == config["manifest_sha256"]
    for filename in ["lesson_03_train.py", "lesson_04_data.py", "lesson_05_baseline.py"]:
        assert hashlib.sha256((ROOT/filename).read_bytes()).hexdigest() == config["code_sha256"][filename]
    config = {**config, "sigma": "Uniform[0,50) per training patch", "sigma_seed": SIGMA_SEED,
              "selection": "final step 900, not separately selected best checkpoints",
              "expected_sigma_squared": 50**2/3, "fixed_expected_sigma_squared": 25**2,
              "note": "Mean sigma is equal in expectation; mean noise variance is NOT matched",
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if not (OUTPUT/"final.pt").exists():
        (OUTPUT/"config.json").write_text(json.dumps(config, indent=2))
        train_mixed(config, baseline_checkpoint)
    compare(config, baseline_checkpoint)


if __name__ == "__main__":
    main()
