"""Re-estimate BatchNorm statistics on training patches without gradients."""

import argparse, copy, json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from data import NaturalDenoisingDataset
from model import DnCNN


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(2)
    state = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    models = {k: DnCNN() for k in ["fixed", "mixed"]}
    for k, m in models.items():
        m.load_state_dict(state["models"][k])
    before = {k: copy.deepcopy(m.state_dict()) for k, m in models.items()}
    for m in models.values():
        m.train()
        for layer in m.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.reset_running_stats()
                layer.momentum = None
    data = NaturalDenoisingDataset("train", sigma=255, seed=8926)
    loader = DataLoader(
        data,
        batch_size=32,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(8927),
    )
    rng = torch.Generator().manual_seed(8928)
    count = 0
    with torch.no_grad():
        while count < 200:
            for b in loader:
                clean, epsilon = b["clean"], b["noise"]
                sigmas = torch.rand((32, 1, 1, 1), generator=rng) * 50
                models["fixed"].predict_noise(clean + epsilon * 25 / 255)
                models["mixed"].predict_noise(clean + epsilon * sigmas / 255)
                count += 1
                if count == 200:
                    break
    changed = {}
    for k, m in models.items():
        changed[k] = [
            n for n, v in m.state_dict().items() if not torch.equal(v, before[k][n])
        ]
        assert all(
            n.endswith(("running_mean", "running_var", "num_batches_tracked"))
            for n in changed[k]
        )
        m.eval()
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "models": {k: m.state_dict() for k, m in models.items()},
            "batches": 200,
            "gradient_updates": 0,
            "changed_buffers": changed,
        },
        out,
    )


if __name__ == "__main__":
    main()
