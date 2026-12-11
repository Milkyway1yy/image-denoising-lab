"""Full-image BSD68 evaluation; shared noise across all compared methods."""

import argparse, csv, hashlib, json, math
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from model import DnCNN
from metrics import scores

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True)
    p.add_argument("--calibrated", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    torch.set_num_threads(2)
    models = {}
    hashes = {}
    for label, path in [("raw", a.raw), ("cal", a.calibrated)]:
        hashes[label] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        state = torch.load(path, map_location="cpu", weights_only=False)
        for kind in ["fixed", "mixed"]:
            m = DnCNN()
            m.load_state_dict(state["models"][kind])
            m.eval()
            models[kind + "_" + label] = m
    records = json.loads((ROOT / "data/bsd68_manifest.json").read_text())["records"]
    rows = []
    with torch.inference_mode():
        for r in records:
            payload = (ROOT / r["path"]).read_bytes()
            if hashlib.sha256(payload).hexdigest() != r["sha256"]:
                raise ValueError("Image checksum mismatch")
            clean = torch.from_numpy(
                np.asarray(
                    Image.open(ROOT / r["path"]).convert("L"), dtype=np.float32
                ).copy()
                / 255.0
            )[None, None]
            seed = int.from_bytes(
                hashlib.sha256(f"1234:bsd68:{r['path']}".encode()).digest()[:8],
                "little",
            ) % (2**63)
            epsilon = torch.randn(
                clean.shape, generator=torch.Generator().manual_seed(seed)
            )
            for sigma in [0, 5, 10, 15, 25, 35, 50, 75]:
                noisy = clean + epsilon * (sigma / 255)
                arrays = {"input": noisy[0, 0].numpy()}
                arrays["gaussian"] = gaussian_filter(
                    arrays["input"].astype(np.float64),
                    sigma=1.0,
                    radius=2,
                    mode="reflect",
                )
                arrays.update({k: m(noisy)[0, 0].numpy() for k, m in models.items()})
                for method, estimate in arrays.items():
                    metric = scores(clean[0, 0].numpy(), estimate)
                    rows.append(
                        {
                            "path": r["path"],
                            "sigma": sigma,
                            "method": method,
                            **{
                                k: (v if math.isfinite(v) else None)
                                for k, v in metric.items()
                            },
                        }
                    )
    with (out / "per_image.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "protocol.json").write_text(
        json.dumps(
            {
                "checkpoint_sha256": hashes,
                "images": len(records),
                "rows": len(rows),
                "noise_seed": 1234,
                "metrics": "raw float64 PSNR peak1; Gaussian SSIM 11x11 sigma1.5; no clipping or border crop",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
