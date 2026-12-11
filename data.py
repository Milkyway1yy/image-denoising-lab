import hashlib, json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, get_worker_info

ROOT = Path(__file__).resolve().parent


class NaturalDenoisingDataset(Dataset):
    def __init__(self, split="train", sigma=25, patch_size=40, seed=1234):
        if split not in ("train", "val", "test"):
            raise ValueError("split must be train, val or test")
        if sigma < 0 or patch_size < 1:
            raise ValueError("Invalid noise level or patch size")
        self.records = json.loads((ROOT / "data/manifest.json").read_text())["splits"][
            split
        ]
        self.split, self.sigma, self.patch_size, self.seed = (
            split,
            sigma,
            patch_size,
            seed,
        )
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        if get_worker_info() is not None:
            raise RuntimeError(
                "A single worker is required to preserve the saved generator state"
            )
        record = self.records[index]
        with Image.open(ROOT / record["path"]) as image:
            array = np.array(image.convert("L"), dtype=np.float32) / 255.0
        crop_box = (0, 0, array.shape[1], array.shape[0])

        if self.split == "train":
            height, width = array.shape
            size = self.patch_size
            if min(height, width) < size:
                raise ValueError(f"Image is smaller than patch size: {record['path']}")
            top = int(torch.randint(height - size + 1, (), generator=self.generator))
            left = int(torch.randint(width - size + 1, (), generator=self.generator))
            patch = array[top : top + size, left : left + size]
            crop_box = (left, top, left + size, top + size)
            # 90 度旋转和翻转，只重排像素，不改变清晰图与噪声的对应关系。
            turns = int(torch.randint(4, (), generator=self.generator))
            patch = np.rot90(patch, turns)
            if bool(torch.randint(2, (), generator=self.generator)):
                patch = np.fliplr(patch)
            array = patch
            generator = self.generator
        else:
            # 完整原图、不做增强；每张图使用固定噪声。种子不含 sigma，
            # 因而未来改变噪声强度时，也可复用同一份标准噪声模式。
            key = f"{self.seed}:{self.split}:{record['path']}".encode()
            fixed_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % (
                2**63
            )
            generator = torch.Generator().manual_seed(fixed_seed)

        # copy 保证数组连续，避免旋转/翻转产生负步长而无法转成张量。
        clean = torch.from_numpy(array.copy()).unsqueeze(0)  # [1,H,W]
        noise = torch.randn(clean.shape, generator=generator) * (self.sigma / 255.0)
        noisy = clean + noise  # 不截断；保持加性高斯噪声假设。
        return {
            "clean": clean,
            "noise": noise,
            "noisy": noisy,
            "path": record["path"],
            "crop_box": crop_box,
        }
