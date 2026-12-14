"""Train a small state-only behavior-cloning baseline on CPU."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from course_data import episode_split, read_manifest

ROOT = Path(__file__).resolve().parent


class StatePolicy(nn.Module):
    def __init__(self, architecture="mlp"):
        super().__init__()
        self.register_buffer("mean", torch.zeros(4))
        self.register_buffer("scale", torch.ones(4))
        if architecture == "mlp":
            self.net = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
        elif architecture == "affine":
            # Learn all five parameters from the demonstrations, not from the LQR gain.
            self.net = nn.Linear(4, 1)
            nn.init.zeros_(self.net.weight)
            nn.init.zeros_(self.net.bias)
        else:
            raise ValueError(f"unknown state policy architecture: {architecture}")

    def forward(self, state):
        action = self.net((state - self.mean) / self.scale)
        return action * self.action_std + self.action_mean if hasattr(self, "action_std") else action

    def set_action_normalization(self, mean, std):
        self.register_buffer("action_mean", mean.clone())
        self.register_buffer("action_std", std.clone())


def load_state_policy(payload):
    model = StatePolicy(payload.get("architecture", "mlp"))
    if "action_std" in payload["state_dict"]:
        model.set_action_normalization(torch.zeros(1), torch.ones(1))
    model.load_state_dict(payload["state_dict"])
    return model.eval()


def state_action_tensors(records):
    states = torch.tensor([row["state"] for row in records], dtype=torch.float32)
    actions = torch.tensor([row["action"][0] for row in records], dtype=torch.float32)
    if states.shape != (len(records), 4) or actions.shape != (len(records), 1):
        raise ValueError("expected four state components and a single action per sample")
    if not torch.isfinite(states).all() or not torch.isfinite(actions).all():
        raise ValueError("state and action values must be finite")
    return states, actions


def manifest_digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


@torch.inference_mode()
def action_metrics(model, states, actions):
    prediction = model(states)
    error = prediction - actions
    return {"val_loss": nn.functional.smooth_l1_loss(prediction, actions).item(),
            "val_mae": error.abs().mean().item(), "val_rmse": error.square().mean().sqrt().item()}


def verify_checkpoint_validation(checkpoint, manifest, test_seeds):
    """Recompute errors for the saved model on its exact, seed-isolated split."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    data = payload["data"]
    if manifest_digest(manifest) != data["manifest_sha256"]:
        raise ValueError("validation manifest does not match the checkpoint's training manifest")
    records = read_manifest(manifest)
    train, val, split = episode_split(records, val_ratio=data["val_ratio"], seed=data["seed"])
    if split != data["split"]:
        raise ValueError("reconstructed split does not match the checkpoint")
    train_seeds = {records[i]["seed"] for i in train}
    val_seeds = {records[i]["seed"] for i in val}
    if (train_seeds & val_seeds) or ((train_seeds | val_seeds) & set(test_seeds)):
        raise ValueError("training, validation and evaluation reset seeds must be disjoint")
    states, actions = state_action_tensors(records)
    model = load_state_policy(payload)
    return {"best_epoch": payload["epoch"], "samples": len(val), "manifest_sha256": data["manifest_sha256"],
            "architecture": payload.get("architecture", "mlp"),
            "train_seeds": sorted(train_seeds), "val_seeds": sorted(val_seeds),
            **action_metrics(model, states[val], actions[val])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(ROOT / "mujoco_data" / "manifest.jsonl"))
    parser.add_argument("--output-dir", default="runs/state_retrain")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Fraction of whole trajectories held out")
    parser.add_argument("--architecture", choices=("mlp", "affine"), default="mlp")
    parser.add_argument("--normalize-action", action="store_true")
    parser.add_argument("--cosine", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float)
    args = parser.parse_args()
    if args.epochs < 1 or args.learning_rate <= 0 or (args.weight_decay is not None and args.weight_decay < 0):
        parser.error("epochs and learning rate must be positive; weight decay must be nonnegative")
    if not 0 < args.val_ratio < 1:
        parser.error("val ratio must be between zero and one")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    records = read_manifest(args.manifest)
    train, val, split = episode_split(records, val_ratio=args.val_ratio, seed=args.seed)
    states, actions = state_action_tensors(records)
    training_data = {"seed": args.seed, "val_ratio": args.val_ratio, "split": split,
                     "manifest_sha256": manifest_digest(args.manifest)}
    loader = DataLoader(TensorDataset(states[train], actions[train]), batch_size=128, shuffle=True)
    model = StatePolicy(args.architecture)
    model.mean.copy_(states[train].mean(dim=0))
    model.scale.copy_(states[train].std(dim=0, unbiased=False).clamp_min(1e-6))
    if args.normalize_action:
        model.set_action_normalization(actions[train].mean(dim=0), actions[train].std(dim=0, unbiased=False).clamp_min(1e-6))
    weight_decay = args.weight_decay if args.weight_decay is not None else (0.0 if args.architecture == "affine" else 0.01)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs) if args.cosine else None
    output = Path(args.output_dir)
    output.mkdir(exist_ok=True, parents=True)
    best = None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for state, action in loader:
            optimizer.zero_grad(set_to_none=True)
            if args.normalize_action:
                error = (model(state) - action) / model.action_std
                loss = nn.functional.smooth_l1_loss(error, torch.zeros_like(error))
            else:
                loss = nn.functional.smooth_l1_loss(model(state), action)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(state)
        model.eval()
        metrics = {"epoch": epoch, "train_loss": total / len(train), **action_metrics(model, states[val], actions[val])}
        history.append(metrics)
        if best is None or metrics["val_loss"] < best["val_loss"]:
            best = metrics
            torch.save({"state_dict": model.state_dict(), "architecture": args.architecture, **metrics,
                        "data": training_data}, output / "best.pt")
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"epoch={epoch} train_loss={metrics['train_loss']:.8g} val_loss={metrics['val_loss']:.8g} "
                  f"val_mae={metrics['val_mae']:.8g}")
        if scheduler is not None:
            scheduler.step()
    report = {**training_data, "manifest": args.manifest, "architecture": args.architecture,
              "optimizer": {"name": "AdamW", "lr": args.learning_rate, "weight_decay": weight_decay, "batch_size": 128,
                            "cosine": args.cosine}, "normalize_action": args.normalize_action,
              "train_loss_space": "normalized" if args.normalize_action else "action",
              "train_samples": len(train), "val_samples": len(val),
              "best_epoch": best["epoch"], "best": best, "history": history}
    (output / "training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"checkpoint={output / 'best.pt'}")


if __name__ == "__main__":
    main()
