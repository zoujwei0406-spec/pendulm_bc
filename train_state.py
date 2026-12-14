"""Train a small state-only behavior-cloning baseline on CPU."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from course_data import episode_split, read_manifest

ROOT = Path(__file__).resolve().parent


class StatePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(4))
        self.register_buffer("scale", torch.ones(4))
        self.net = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))

    def forward(self, state):
        return self.net((state - self.mean) / self.scale)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(ROOT / "mujoco_data" / "manifest.jsonl"))
    parser.add_argument("--output-dir", default="runs/state_retrain")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    records = read_manifest(args.manifest)
    train, val, split = episode_split(records, seed=args.seed)
    states = torch.tensor([row["state"] for row in records], dtype=torch.float32)
    actions = torch.tensor([row["action"][0] for row in records], dtype=torch.float32)
    loader = DataLoader(TensorDataset(states[train], actions[train]), batch_size=128, shuffle=True)
    model = StatePolicy()
    model.mean.copy_(states[train].mean(dim=0))
    model.scale.copy_(states[train].std(dim=0, unbiased=False).clamp_min(1e-6))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    output = Path(args.output_dir)
    output.mkdir(exist_ok=True, parents=True)
    best = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for state, action in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.smooth_l1_loss(model(state), action)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(state)
        model.eval()
        with torch.inference_mode():
            val_loss = nn.functional.smooth_l1_loss(model(states[val]), actions[val]).item()
        history.append({"epoch": epoch, "train_loss": total / len(train), "val_loss": val_loss})
        if val_loss < best:
            best = val_loss
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "val_loss": best}, output / "best.pt")
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"epoch={epoch} train_loss={total / len(train):.6f} val_loss={val_loss:.6f}")
    report = {"seed": args.seed, "train_samples": len(train), "val_samples": len(val), "split": split, "history": history}
    (output / "training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"checkpoint={output / 'best.pt'}")


if __name__ == "__main__":
    main()
