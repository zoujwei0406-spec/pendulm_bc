"""Train a small BLIP-based Vision-Language-Action policy by behavior cloning.

JSONL format, one sample per line:
    {"image": "images/000001.png", "instruction": "keep the pole upright",
     "state": [0.0, 0.1, 0.0, -0.2], "action": [[0.3]]}

The BLIP backbone is frozen by default. The trainable part learns to combine
image features, an instruction representation, and robot state into an action
chunk. This is a research/education baseline, not a safety-certified policy.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, Subset
from transformers import BlipConfig, BlipForConditionalGeneration, BlipProcessor

from course_data import episode_split

ROOT = Path(__file__).resolve().parent
BUNDLED_CHECKPOINT = ROOT / "vla-checkpoint" / "vla_policy.pt"


def read_policy_checkpoint(path):
    """Read local weights and the architecture, without consulting the Hub."""
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    config = payload["config"].get("backbone_config")
    backbone = (
        BlipConfig.from_dict(config) if config is not None
        else BlipConfig.from_json_file(ROOT / "blip_base_config.json")
    )
    return payload, backbone


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class VLADataset(Dataset):
    def __init__(self, manifest: str, image_root: Optional[str] = None):
        self.manifest = Path(manifest).resolve()
        self.image_root = Path(image_root).resolve() if image_root else self.manifest.parent
        self.records: List[Dict[str, object]] = []
        with self.manifest.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                required = {"image", "instruction", "state", "action"}
                missing = required.difference(record)
                if missing:
                    raise ValueError(f"{self.manifest}:{line_number} missing {sorted(missing)}")
                self.records.append(record)
        if not self.records:
            raise ValueError(f"No records found in {self.manifest}")

        self.state_dim = len(self.records[0]["state"])
        first_action = self.records[0]["action"]
        self.horizon = len(first_action)
        self.action_dim = len(first_action[0])
        for record in self.records:
            if len(record["state"]) != self.state_dim:
                raise ValueError("All state vectors must have the same dimension")
            if len(record["action"]) != self.horizon:
                raise ValueError("All action chunks must have the same horizon")
            if any(len(step) != self.action_dim for step in record["action"]):
                raise ValueError("All action vectors must have the same dimension")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, object]:
        record = self.records[index]
        image_path = Path(str(record["image"]))
        if not image_path.is_absolute():
            image_path = self.image_root / image_path
        try:
            image = Image.open(image_path).convert("RGB")
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Could not read image: {image_path}") from exc
        return {
            "image": image,
            "instruction": str(record["instruction"]),
            "state": torch.tensor(record["state"], dtype=torch.float32),
            "action": torch.tensor(record["action"], dtype=torch.float32),
        }


def make_collate_fn(processor: BlipProcessor, max_text_length: int):
    def collate(samples: List[Dict[str, object]]) -> Dict[str, object]:
        batch = processor(
            images=[sample["image"] for sample in samples],
            text=[sample["instruction"] for sample in samples],
            padding=True,
            truncation=True,
            max_length=max_text_length,
            return_tensors="pt",
        )
        batch["state"] = torch.stack([sample["state"] for sample in samples])
        batch["target_actions"] = torch.stack([sample["action"] for sample in samples])
        return batch

    return collate


class VLAActionPolicy(nn.Module):
    """Frozen BLIP features plus a trainable state/fusion/action policy head."""

    def __init__(
        self,
        model_name: str,
        state_dim: int,
        action_dim: int,
        horizon: int,
        fusion_dim: int = 256,
        freeze_backbone: bool = True,
        backbone_config=None,
    ):
        super().__init__()
        self.blip = (
            BlipForConditionalGeneration.from_pretrained(model_name)
            if backbone_config is None
            else BlipForConditionalGeneration(backbone_config)
        )
        self.freeze_backbone = freeze_backbone
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.horizon = horizon
        self.fusion_dim = fusion_dim

        vision_dim = self.blip.config.vision_config.hidden_size
        text_dim = self.blip.config.text_config.hidden_size
        if freeze_backbone:
            for parameter in self.blip.parameters():
                parameter.requires_grad = False

        self.image_projection = nn.Linear(vision_dim, fusion_dim)
        self.text_projection = nn.Linear(text_dim, fusion_dim)
        self.state_projection = nn.Sequential(
            nn.Linear(state_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Linear(fusion_dim, fusion_dim),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=fusion_dim,
            nhead=8,
            dim_feedforward=fusion_dim * 4,
            dropout=0.1,
            batch_first=True,
            norm_first=False,
        )
        self.fusion = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.action_head = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, fusion_dim),
            nn.GELU(),
            nn.Linear(fusion_dim, horizon * action_dim),
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.blip.eval()
        return self

    def _features(self, pixel_values: Tensor, input_ids: Tensor, attention_mask: Tensor):
        backbone_frozen = not any(parameter.requires_grad for parameter in self.blip.parameters())
        context = torch.no_grad() if backbone_frozen else torch.enable_grad()
        with context:
            vision = self.blip.vision_model(pixel_values=pixel_values)
            image_feature = vision.pooler_output
            # BLIP's text decoder contains a BERT-style encoder whose hidden
            # states provide a compact representation of the instruction.
            text = self.blip.text_decoder.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
            ).last_hidden_state
            mask = attention_mask.unsqueeze(-1).to(text.dtype)
            text_feature = (text * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return image_feature, text_feature

    def forward(
        self,
        pixel_values: Tensor,
        input_ids: Tensor,
        attention_mask: Tensor,
        state: Tensor,
    ) -> Tensor:
        image_feature, text_feature = self._features(
            pixel_values,
            input_ids,
            attention_mask,
        )
        tokens = torch.stack(
            [
                self.image_projection(image_feature),
                self.text_projection(text_feature),
                self.state_projection(state),
            ],
            dim=1,
        )
        fused = self.fusion(tokens).mean(dim=1)
        actions = self.action_head(fused)
        return actions.view(-1, self.horizon, self.action_dim)

    @torch.no_grad()
    def predict(self, processor, image: Image.Image, instruction: str, state: List[float], device):
        inputs = processor(
            images=[image],
            text=[instruction],
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}
        state_tensor = torch.tensor([state], dtype=torch.float32, device=device)
        action = self(
            pixel_values=inputs["pixel_values"],
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            state=state_tensor,
        )
        return action[0].cpu()


def move_batch(batch: Dict[str, object], device: torch.device):
    return {
        key: value.to(device) if isinstance(value, Tensor) else value
        for key, value in batch.items()
    }


def save_checkpoint(policy, processor, output_dir: str, config: dict):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    torch.save({"config": config, "state_dict": policy.state_dict()}, output / "vla_policy.pt")
    processor.save_pretrained(output / "processor")


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device(args.device or default_device())
    dataset = VLADataset(args.manifest, args.image_root)

    train_indices, val_indices, split_info = episode_split(dataset.records, args.val_ratio, args.seed)
    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices) if val_indices else None

    payload, backbone = None, None
    if args.model_name is None:
        # Reuse only pretrained BLIP tensors; do not reuse the saved action head.
        payload, backbone = read_policy_checkpoint(BUNDLED_CHECKPOINT)
        model_name = payload["config"]["model_name"]
        processor = BlipProcessor.from_pretrained(BUNDLED_CHECKPOINT.parent / "processor", local_files_only=True)
    else:
        model_name = args.model_name
        processor = BlipProcessor.from_pretrained(model_name)

    collate = make_collate_fn(processor, args.max_text_length)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate,
    )
    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate,
        )
        if val_dataset is not None
        else None
    )

    policy = VLAActionPolicy(
        model_name=model_name,
        state_dim=dataset.state_dim,
        action_dim=dataset.action_dim,
        horizon=dataset.horizon,
        fusion_dim=args.fusion_dim,
        freeze_backbone=not args.unfreeze_backbone,
        backbone_config=backbone,
    )
    if payload is not None:
        weights = {k.removeprefix("blip."): v for k, v in payload["state_dict"].items() if k.startswith("blip.")}
        policy.blip.load_state_dict(weights, strict=True)
        del weights, payload
    policy.to(device)
    trainable = [parameter for parameter in policy.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=args.weight_decay)

    best_val = float("inf")
    config = {
        "model_name": model_name,
        "state_dim": dataset.state_dim,
        "action_dim": dataset.action_dim,
        "horizon": dataset.horizon,
        "fusion_dim": args.fusion_dim,
        "backbone_config": policy.blip.config.to_dict(),
        "split": split_info,
    }
    print(f"device={device}, train={len(train_dataset)}, trainable={sum(p.numel() for p in trainable):,}")

    for epoch in range(args.epochs):
        policy.train()
        train_loss = 0.0
        epoch_start = time.time()
        total_steps = len(train_loader)
        for step, batch in enumerate(train_loader, start=1):
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            prediction = policy(
                pixel_values=batch["pixel_values"],
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                state=batch["state"],
            )
            loss = F.smooth_l1_loss(prediction, batch["target_actions"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            train_loss += loss.item()

            if step == 1 or step % args.log_every == 0 or step == total_steps:
                elapsed = time.time() - epoch_start
                print(
                    f"epoch={epoch + 1}/{args.epochs} "
                    f"step={step}/{total_steps} "
                    f"batch_loss={loss.item():.6f} "
                    f"elapsed={elapsed:.1f}s",
                    flush=True,
                )

        train_loss /= max(len(train_loader), 1)
        message = f"epoch={epoch + 1}/{args.epochs} train_action_loss={train_loss:.6f}"
        if val_loader is not None:
            policy.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    batch = move_batch(batch, device)
                    prediction = policy(
                        pixel_values=batch["pixel_values"],
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        state=batch["state"],
                    )
                    val_loss += F.smooth_l1_loss(
                        prediction,
                        batch["target_actions"],
                    ).item()
            val_loss /= max(len(val_loader), 1)
            message += f" val_action_loss={val_loss:.6f}"
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(policy, processor, Path(args.output_dir) / "best", config)
        print(message)

    final_dir = Path(args.output_dir) / "final"
    save_checkpoint(policy, processor, final_dir, config)
    print(f"saved to {final_dir.resolve() / 'vla_policy.pt'}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train a BLIP-based VLA policy")
    parser.add_argument("--manifest", default=str(ROOT / "mujoco_data" / "manifest.jsonl"))
    parser.add_argument("--image-root", default=None)
    parser.add_argument("--model-name", help="Optional external BLIP model; defaults to the bundled offline weights")
    parser.add_argument("--output-dir", default="./runs/blip")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--fusion-dim", type=int, default=256)
    parser.add_argument("--max-text-length", type=int, default=32)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--unfreeze-backbone", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.log_every) < 1:
        parser.error("epochs, batch size and log interval must be positive")
    return args


if __name__ == "__main__":
    train(parse_args())
