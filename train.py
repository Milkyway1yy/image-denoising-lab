"""Paired fixed/blind Gaussian-noise training with epoch-boundary recovery."""

import argparse, copy, json, time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from data import NaturalDenoisingDataset
from model import DnCNN

SEEDS = {2026: (1234, 2026, 707), 2027: (1235, 2027, 708), 2028: (1236, 2028, 709)}


def save(value, path):
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, choices=list(SEEDS), default=2027)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--out", required=True)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if not 1 <= a.epochs <= 200:
        p.error("epochs must be in [1,200]")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    data_seed, loader_seed, noise_seed = SEEDS[a.seed]
    data = NaturalDenoisingDataset("train", sigma=255, seed=data_seed)
    loader_rng = torch.Generator().manual_seed(loader_seed)
    noise_rng = torch.Generator().manual_seed(noise_seed)
    loader = DataLoader(
        data, batch_size=8, shuffle=True, num_workers=0, generator=loader_rng
    )
    fixed = DnCNN()
    models = {"fixed": fixed, "mixed": copy.deepcopy(fixed)}
    optimizers = {
        k: torch.optim.Adam(m.parameters(), lr=0.001) for k, m in models.items()
    }
    schedulers = {
        k: torch.optim.lr_scheduler.MultiStepLR(o, [120, 160], gamma=0.5)
        for k, o in optimizers.items()
    }
    history = []
    epoch0 = 1
    step = 0
    last = out / "last.pt"
    if last.exists():
        if not a.resume:
            raise FileExistsError(
                "Existing run: pass --resume or choose another output"
            )
        state = torch.load(last, weights_only=False)
        assert state["seed"] == a.seed
        for k in models:
            models[k].load_state_dict(state["models"][k])
            optimizers[k].load_state_dict(state["optimizers"][k])
            schedulers[k].load_state_dict(state["schedulers"][k])
        torch.set_rng_state(state["rng"])
        data.generator.set_state(state["data_rng"])
        loader_rng.set_state(state["loader_rng"])
        noise_rng.set_state(state["noise_rng"])
        history = state["history"]
        epoch0 = state["epoch"] + 1
        step = state["step"]
    for epoch in range(epoch0, a.epochs + 1):
        losses = {k: [] for k in models}
        for batch in loader:
            clean, epsilon = batch["clean"], batch["noise"]
            sigmas = torch.rand((len(clean), 1, 1, 1), generator=noise_rng) * 50
            for k, noise in [
                ("fixed", epsilon * 25 / 255),
                ("mixed", epsilon * sigmas / 255),
            ]:
                m = models[k]
                m.train()
                opt = optimizers[k]
                opt.zero_grad(set_to_none=True)
                loss = torch.nn.functional.mse_loss(
                    m.predict_noise(clean + noise), noise
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite loss")
                loss.backward()
                opt.step()
                losses[k].append(loss.item())
            step += 1
        for s in schedulers.values():
            s.step()
        history.append(
            {
                "epoch": epoch,
                "step": step,
                **{k: sum(v) / len(v) for k, v in losses.items()},
            }
        )
        state = {
            "seed": a.seed,
            "epoch": epoch,
            "step": step,
            "models": {k: m.state_dict() for k, m in models.items()},
            "optimizers": {k: o.state_dict() for k, o in optimizers.items()},
            "schedulers": {k: s.state_dict() for k, s in schedulers.items()},
            "rng": torch.get_rng_state(),
            "data_rng": data.generator.get_state(),
            "loader_rng": loader_rng.get_state(),
            "noise_rng": noise_rng.get_state(),
            "history": history,
        }
        save(state, last)
        (out / "history.json").write_text(json.dumps(history, indent=2))
        print(history[-1], flush=True)
    save(state, out / "final_pair.pt")


if __name__ == "__main__":
    main()
