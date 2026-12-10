"""第四课：自然图像 Dataset 与 DataLoader。

先运行 prepare_natural_data.py。本文件检查数据读取，不训练、不评测测试集。
约定 num_workers=0，以便明确控制随机数流；训练按原图遍历，每次取一个新图块。
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset, get_worker_info

from lesson_01_noise import to_display_image
from lesson_03_train import TrainDnCNN

ROOT = Path(__file__).resolve().parent


class NaturalDenoisingDataset(Dataset):
    def __init__(self, split="train", sigma=25, patch_size=40, seed=1234):
        if split not in ("train", "val", "test"):
            raise ValueError("split must be train, val or test")
        if sigma < 0 or patch_size < 1:
            raise ValueError("Invalid noise level or patch size")
        self.records = json.loads((ROOT / "data/manifest.json").read_text())["splits"][split]
        self.split, self.sigma, self.patch_size, self.seed = split, sigma, patch_size, seed
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        if get_worker_info() is not None:
            raise RuntimeError("This teaching implementation requires num_workers=0")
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
            patch = array[top:top + size, left:left + size]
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
            fixed_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % (2**63)
            generator = torch.Generator().manual_seed(fixed_seed)

        # copy 保证数组连续，避免旋转/翻转产生负步长而无法转成张量。
        clean = torch.from_numpy(array.copy()).unsqueeze(0)  # [1,H,W]
        noise = torch.randn(clean.shape, generator=generator) * (self.sigma / 255.0)
        noisy = clean + noise  # 不截断；保持加性高斯噪声假设。
        return {"clean": clean, "noise": noise, "noisy": noisy,
                "path": record["path"], "crop_box": crop_box}


def main():
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    output = ROOT / "outputs/lesson_04"
    output.mkdir(parents=True, exist_ok=True)
    train_dataset = NaturalDenoisingDataset("train")
    val_dataset = NaturalDenoisingDataset("val")
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0,
                              generator=torch.Generator().manual_seed(2026))
    batch = next(iter(train_loader))
    assert tuple(batch["noisy"].shape) == (8, 1, 40, 40)
    torch.testing.assert_close(batch["noisy"] - batch["clean"], batch["noise"], rtol=1e-5, atol=1e-7)
    v1, v2 = val_dataset[0], val_dataset[0]
    assert torch.equal(v1["noisy"], v2["noisy"])
    expected = val_dataset.records[0]
    assert tuple(v1["clean"].shape) == (1, expected["height"], expected["width"])
    t1, t2 = train_dataset[0], train_dataset[0]
    assert not torch.equal(t1["noise"], t2["noise"])

    # 检查这一批数据确实能经过网络并产生有限梯度；不调用 step，不保存新模型。
    model = TrainDnCNN().train()
    loss = torch.mean((model.predict_noise(batch["noisy"]) - batch["noise"]) ** 2)
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    preview_dataset = NaturalDenoisingDataset("train", seed=4321)
    canvas = Image.new("RGB", (640, 910), "white")
    draw = ImageDraw.Draw(canvas)
    for col, title in enumerate(["Source + crop box", "Clean patch (augmented)", "Noisy patch: sigma=25"]):
        draw.text((10 + col * 210, 8), title, fill="black")
    for row in range(4):
        sample = preview_dataset[row]
        with Image.open(ROOT / sample["path"]) as source:
            source = source.convert("RGB")
        ImageDraw.Draw(source).rectangle(sample["crop_box"], outline="red", width=2)
        source.thumbnail((200, 200))
        y = 28 + row * 220
        canvas.paste(source, (10, y))
        for col, name in [(1, "clean"), (2, "noisy")]:
            panel = to_display_image(sample[name][0].numpy()).resize((200, 200), Image.Resampling.NEAREST)
            canvas.paste(panel, (10 + col * 210, y))
        draw.text((10, y + 202), Path(sample["path"]).name, fill="black")
    canvas.save(output / "data_pipeline.png")
    report = {"train_images": len(train_dataset), "val_images": len(val_dataset),
              "test_images_reserved": 12, "batch_shape": list(batch["noisy"].shape),
              "batches_per_epoch": len(train_loader), "patch_size": 40,
              "batch_noise_std_255_scale": batch["noise"].std().item() * 255,
              "validation_noise_repeatable": True, "training_noise_changes": True,
              "full_image_validation": True, "finite_forward_and_gradients": True,
              "training_updates_performed": 0, "test_set_model_evaluations": 0,
              "dataset_manifest_sha256": hashlib.sha256((ROOT / "data/manifest.json").read_bytes()).hexdigest()}
    (output / "checks.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
