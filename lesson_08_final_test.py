"""第八课：冻结实验协议，在 Set12 上最终评估；不训练、不调参。

包含固定参数高斯滤波参照，以及仅在sigma25下运行的官方预训练参考。
"""

import csv
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import scipy
import skimage
import torch
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
from skimage.metrics import structural_similarity

from lesson_01_noise import to_display_image
from lesson_02_dncnn import DnCNN as OfficialDnCNN
from lesson_03_train import TrainDnCNN
from lesson_04_data import NaturalDenoisingDataset
from lesson_06_noise_sweep import SIGMAS
from lesson_07_mixed_noise import model_hash

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/lesson_08_final_test"
METHODS = ["input", "gaussian", "fixed", "mixed"]
SSIM_OPTIONS = dict(data_range=1.0, gaussian_weights=True, sigma=1.5,
                    win_size=11, use_sample_covariance=False, K1=0.01, K2=0.03, channel_axis=None)


def scores(clean, estimate):
    a, b = clean.astype(np.float64), estimate.astype(np.float64)
    mse = np.mean((a-b)**2)
    return {"mse": float(mse), "psnr_db": float(-10*math.log10(mse)) if mse else float("inf"),
            "ssim": float(structural_similarity(a, b, **SSIM_OPTIONS))}


def save_case(name, arrays, path, sigma, reason):
    """展示完整图和固定中心96×96局部，保持各方法同一显示尺度。"""
    height, width = arrays["clean"].shape
    x, y = (width-96)//2, (height-96)//2
    box = (x, y, x+96, y+96)
    keys = ["clean", "input", "gaussian", "fixed", "mixed"]
    labels = ["Clean", "Noisy input", "Gaussian filter", "Fixed sigma=25", "Mixed sigma 0-50"]
    canvas = Image.new("RGB", (1060, 480), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), f"{Path(path).name} | sigma={sigma} | {reason}", fill="black")
    for col, (key, label) in enumerate(zip(keys, labels)):
        left = 10 + col*210
        draw.text((left, 30), label, fill="black")
        image = to_display_image(arrays[key])
        full = image.copy().convert("RGB")
        ImageDraw.Draw(full).rectangle(box, outline="red", width=2)
        full.thumbnail((200,200))
        canvas.paste(full, (left, 50))
        detail = image.crop(box).resize((192,192), Image.Resampling.NEAREST)
        canvas.paste(detail, (left, 278))
    canvas.save(OUTPUT / f"{name}.png")
    np.savez_compressed(OUTPUT / f"{name}.npz", **arrays)
    return {"name": name, "path": path, "sigma": sigma, "selection_rule": reason, "crop_xyxy": box}


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    paths = {"fixed": ROOT/"outputs/lesson_05_sigma25/latest.pt",
             "mixed": ROOT/"outputs/lesson_07_mixed_noise/final.pt",
             "official_reference": ROOT/"model_zoo/dncnn_25.pth"}
    file_hashes = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()}
    manifest = json.loads((ROOT/"data/manifest.json").read_text())
    dataset = NaturalDenoisingDataset("test", sigma=255, seed=1234)
    assert len(dataset) == 12
    for record in manifest["splits"]["test"]:
        assert hashlib.sha256((ROOT/record["path"]).read_bytes()).hexdigest() == record["sha256"]
    protocol = {"split": "Set12 (12 images), untouched by training and checkpoint selection",
                "sigmas": SIGMAS, "data_seed": 1234, "checkpoint_selection": "step 900 for both own models",
                "checkpoint_sha256": file_hashes,
                "manifest_sha256": hashlib.sha256((ROOT/"data/manifest.json").read_bytes()).hexdigest(),
                "noise": "same standard Gaussian field per image, scaled across sigmas; unbounded additive noise",
                "psnr": "float64 MSE, peak=1, full image; arithmetic mean of per-image PSNR",
                "ssim": {**SSIM_OPTIONS, "edge_handling": "library averages valid centers after discarding 5-pixel window margin"},
                "array_protocol": "no clipping or quantization before either metric; PNGs are display only",
                "gaussian_baseline": {"spatial_sigma":1.0, "radius":2, "mode":"reflect", "tuned_on_test":False},
                "official_reference": "sigma25 only; author weights; different uncontrolled training budget, not own work",
                "qualitative_selection": ["preset first Set12 image at sigma25",
                    "worst mixed-minus-input PSNR at sigma5", "worst mixed-minus-fixed PSNR at sigma25",
                    "lowest mixed PSNR at sigma75"],
                "training_updates":0, "test_driven_parameter_changes":0,
                "versions": {"torch":str(torch.__version__), "numpy":np.__version__,
                             "scipy":scipy.__version__, "skimage":skimage.__version__},
                "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    protocol_path = OUTPUT/"protocol.json"
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text()) == protocol, "Do not silently change the frozen test protocol"
    protocol_path.write_text(json.dumps(protocol, indent=2))
    if (OUTPUT/"metrics.json").exists():
        print("Final test already exists; preserving saved results.")
        return
    models = {"fixed":TrainDnCNN().eval(), "mixed":TrainDnCNN().eval(), "official_reference":OfficialDnCNN().eval()}
    for key in ("fixed", "mixed"):
        checkpoint = torch.load(paths[key], map_location="cpu", weights_only=True)
        assert checkpoint["step"] == 900
        assert checkpoint["config"]["manifest_sha256"] == protocol["manifest_sha256"]
        models[key].load_state_dict(checkpoint["model_state_dict"])
    models["official_reference"].load_state_dict(torch.load(paths["official_reference"], map_location="cpu", weights_only=True))
    initial_model_hashes = {k:model_hash(m) for k,m in models.items()}
    samples = [dataset[i] for i in range(len(dataset))]
    clean0 = samples[0]["clean"][0].numpy()
    assert scores(clean0, clean0)["ssim"] == 1.0
    assert math.isinf(scores(clean0, clean0)["psnr_db"])
    rows, summary, reference_rows, cache = [], [], [], {}
    start = time.perf_counter()
    with torch.inference_mode():
        for sigma in SIGMAS:
            for index, sample in enumerate(samples):
                clean = sample["clean"][0].numpy()
                noisy_tensor = sample["clean"] + sample["noise"]*(sigma/255.0)
                noisy = noisy_tensor[0].numpy()
                arrays = {"clean":clean, "input":noisy,
                          "gaussian":gaussian_filter(noisy.astype(np.float64), sigma=1.0, radius=2, mode="reflect")}
                for key in ("fixed", "mixed"):
                    arrays[key] = models[key](noisy_tensor.unsqueeze(0))[0,0].numpy()
                for key in METHODS:
                    assert np.isfinite(arrays[key]).all()
                    rows.append({"sigma":sigma, "path":sample["path"], "method":key, **scores(clean, arrays[key])})
                if sigma == 25:
                    official = models["official_reference"](noisy_tensor.unsqueeze(0))[0,0].numpy()
                    reference_rows.append({"sigma":25,"path":sample["path"],"method":"official_reference",**scores(clean,official)})
                if sigma in (5,25,75):
                    cache[(sigma,index)] = arrays
            item = {"sigma":sigma}
            for key in METHODS:
                group = [r for r in rows if r["sigma"]==sigma and r["method"]==key]
                mean_psnr = float(np.mean([r["psnr_db"] for r in group]))
                item[key] = {"psnr_db":mean_psnr if math.isfinite(mean_psnr) else None,
                             "ssim":float(np.mean([r["ssim"] for r in group]))}
            item["mixed_minus_fixed_psnr_db"] = item["mixed"]["psnr_db"]-item["fixed"]["psnr_db"]
            item["mixed_minus_fixed_ssim"] = item["mixed"]["ssim"]-item["fixed"]["ssim"]
            def count_better(a,b,metric):
                left = {r["path"]:r[metric] for r in rows if r["sigma"]==sigma and r["method"]==a}
                right = {r["path"]:r[metric] for r in rows if r["sigma"]==sigma and r["method"]==b}
                return sum(left[p]>right[p] for p in left)
            item["mixed_better_than_fixed_psnr_images"] = count_better("mixed","fixed","psnr_db")
            item["mixed_better_than_input_psnr_images"] = count_better("mixed","input","psnr_db")
            item["mixed_better_than_gaussian_psnr_images"] = count_better("mixed","gaussian","psnr_db")
            summary.append(item)
            print(json.dumps(item), flush=True)
    assert {k:model_hash(m) for k,m in models.items()} == initial_model_hashes
    assert {k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()} == file_hashes
    with (OUTPUT/"per_image.csv").open("w", newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows+reference_rows)
    cases=[save_case("preset_sigma25",cache[(25,0)],samples[0]["path"],25,"preset first test image")]
    for name, sigma, a, b, reason in [
        ("failure_weak_noise",5,"mixed","input","largest mixed-model PSNR harm vs input at sigma5"),
        ("failure_sigma25_tradeoff",25,"mixed","fixed","largest mixed-model PSNR deficit vs fixed at sigma25"),
        ("failure_out_of_range",75,"mixed",None,"lowest mixed PSNR at sigma75")]:
        def criterion(index):
            path=samples[index]["path"]
            selected={r["method"]:r["psnr_db"] for r in rows if r["sigma"]==sigma and r["path"]==path}
            return selected[a]-(selected[b] if b else 0)
        index=min(range(len(samples)),key=criterion)
        cases.append(save_case(name,cache[(sigma,index)],samples[index]["path"],sigma,reason))
    (OUTPUT/"cases.json").write_text(json.dumps(cases,indent=2))
    report={"summary":summary,"official_sigma25_reference":{"psnr_db":float(np.mean([r["psnr_db"] for r in reference_rows])),
                "ssim":float(np.mean([r["ssim"] for r in reference_rows])),"not_controlled_training_comparison":True},
            "test_images":12,"evaluated_conditions_per_main_method":96,"main_methods":METHODS,
            "model_states_and_files_unchanged":True,"training_updates":0,"test_driven_parameter_changes":0,
            "elapsed_seconds":time.perf_counter()-start,
            "null_note":"Input PSNR at sigma0 is positive infinity, represented as null",
            "scope":"single paired training seed, single fixed noise realization per test image; no significance claim"}
    (OUTPUT/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    plot(summary)


def plot(summary):
    os.environ.setdefault("MPLCONFIGDIR",str(ROOT/".mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for method,label,color in [("input","Input","#888888"),("gaussian","Gaussian filter (fixed)","#b88537"),
                              ("fixed","DnCNN fixed sigma25","#376eb9"),("mixed","DnCNN mixed 0-50","#148565")]:
        for ax,metric in zip(axes,["psnr_db","ssim"]):
            valid=[r for r in summary if r[method][metric] is not None]
            ax.plot([r["sigma"] for r in valid],[r[method][metric] for r in valid],"o-",label=label,color=color,markersize=3)
    axes[0].set(xlabel="Test noise sigma",ylabel="Mean per-image PSNR (dB)",title="Pixel error")
    axes[1].set(xlabel="Test noise sigma",ylabel="Mean per-image SSIM",title="Local structural similarity")
    for ax in axes:
        ax.grid(alpha=0.2); ax.spines[["top","right"]].set_visible(False)
    axes[0].legend(fontsize=7)
    fig.suptitle("Final frozen evaluation | Set12 | 900 training steps per own model",fontsize=12)
    fig.savefig(OUTPUT/"test_curves.png",dpi=180)
    fig.savefig(OUTPUT/"test_curves.pdf")
    plt.close(fig)


if __name__=="__main__":
    main()
