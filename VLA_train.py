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
from train_state import manifest_digest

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


def blip_image_features(blip, pixels):
    return blip.vision_model(pixel_values=pixels).pooler_output


def blip_text_features(blip, input_ids, attention_mask):
    text = blip.text_decoder.bert(input_ids=input_ids, attention_mask=attention_mask,
                                 return_dict=True).last_hidden_state
    mask = attention_mask.unsqueeze(-1).to(text.dtype)
    return (text * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)


def load_local_blip(blip, payload):
    weights = {key.removeprefix("blip."): value for key, value in payload["state_dict"].items()
               if key.startswith("blip.")}
    blip.load_state_dict(weights, strict=True)
    return len(weights)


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
            with Image.open(image_path) as source:
                image = source.convert("RGB")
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
        architecture="legacy",
        ablate_image=False,
        max_text_length=32,
        load_backbone=True,
    ):
        super().__init__()
        self.blip = (
            (BlipForConditionalGeneration.from_pretrained(model_name) if backbone_config is None
             else BlipForConditionalGeneration(backbone_config)) if load_backbone else None
        )
        self.freeze_backbone = freeze_backbone
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.horizon = horizon
        self.fusion_dim = fusion_dim
        self.architecture = architecture
        self.ablate_image = ablate_image
        self.max_text_length = max_text_length
        self._text_cache = {}

        config = backbone_config if self.blip is None else self.blip.config
        self.vision_dim = config.vision_config.hidden_size
        self.text_dim = config.text_config.hidden_size
        if freeze_backbone and self.blip is not None:
            self.blip.requires_grad_(False).eval()

        if architecture == "normalized_fusion":
            self.register_buffer("state_mean", torch.zeros(state_dim))
            self.register_buffer("state_std", torch.ones(state_dim))
            self.register_buffer("action_mean", torch.zeros(horizon, action_dim))
            self.register_buffer("action_std", torch.ones(horizon, action_dim))
            self.image_projection = nn.Sequential(nn.Linear(self.vision_dim, fusion_dim), nn.LayerNorm(fusion_dim))
            self.text_projection = nn.Sequential(nn.Linear(self.text_dim, fusion_dim), nn.LayerNorm(fusion_dim))
            # A wider LN epsilon and small input weights keep state magnitude
            # informative around equilibrium and reduce saturation at reset.
            self.state_projection = nn.Sequential(nn.Linear(state_dim, fusion_dim), nn.LayerNorm(fusion_dim, eps=1.0))
            with torch.no_grad():
                self.state_projection[0].weight.mul_(0.12)
                self.state_projection[0].bias.zero_()
            self.modality_embedding = nn.Parameter(torch.empty(3, fusion_dim))
            nn.init.normal_(self.modality_embedding, std=0.02)
            self.fusion = nn.TransformerEncoderLayer(fusion_dim, 4, dim_feedforward=2 * fusion_dim,
                                                     dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
            with torch.no_grad():
                self.fusion.self_attn.out_proj.weight.mul_(0.02)
                self.fusion.linear2.weight.mul_(0.02)
                self.fusion.linear2.bias.zero_()
            self.action_head = nn.Linear(3 * fusion_dim, horizon * action_dim)
            with torch.no_grad():
                self.action_head.weight.mul_(0.1)
                self.action_head.bias.zero_()
            return
        if architecture != "legacy":
            raise ValueError(f"unknown VLA architecture: {architecture}")

        self.image_projection = nn.Linear(self.vision_dim, fusion_dim)
        self.text_projection = nn.Linear(self.text_dim, fusion_dim)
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
        if mode:
            self._text_cache.clear()
        if self.freeze_backbone and self.blip is not None:
            self.blip.eval()
        return self

    def _apply(self, fn, recurse=True):
        self._text_cache.clear()
        return super()._apply(fn, recurse=recurse)

    def _features(self, pixel_values: Tensor, input_ids: Tensor, attention_mask: Tensor):
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_backbone):
            image_feature = blip_image_features(self.blip, pixel_values)
            text_feature = blip_text_features(self.blip, input_ids, attention_mask)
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
        return self.forward_from_features(image_feature, text_feature, state)

    def forward_from_features(self, image_feature, text_feature, state, *, zero_image=False):
        if self.ablate_image or zero_image:
            image_feature = torch.zeros_like(image_feature)
        if self.architecture == "normalized_fusion":
            state = (state - self.state_mean) / self.state_std
        tokens = torch.stack(
            [
                self.image_projection(image_feature),
                self.text_projection(text_feature),
                self.state_projection(state),
            ],
            dim=1,
        )
        if self.architecture == "normalized_fusion":
            fused = self.fusion(tokens + self.modality_embedding)
            normalized = self.action_head(fused.flatten(1)).reshape(-1, self.horizon, self.action_dim)
            return normalized * self.action_std + self.action_mean
        fused = self.fusion(tokens).mean(dim=1)
        actions = self.action_head(fused)
        return actions.view(-1, self.horizon, self.action_dim)

    @torch.no_grad()
    def predict(self, processor, image: Optional[Image.Image], instruction: str, state: List[float], device,
                *, cache_text=False, zero_image=False):
        if self.architecture != "legacy" or cache_text or zero_image:
            if cache_text and (self.training or not self.freeze_backbone):
                raise ValueError("text caching requires a frozen backbone in evaluation mode")
            key = (id(processor), instruction, str(device))
            text_feature = self._text_cache.get(key) if cache_text else None
            if text_feature is None:
                encoded = processor.tokenizer(instruction, return_tensors="pt", truncation=True,
                                              max_length=self.max_text_length).to(device)
                text_feature = blip_text_features(self.blip, encoded["input_ids"], encoded["attention_mask"])
                if cache_text:
                    self._text_cache[key] = text_feature
            if self.ablate_image or zero_image:
                image_feature = text_feature.new_zeros((1, self.vision_dim))
            else:
                if image is None:
                    raise ValueError("a fresh image is required for visual inference")
                pixels = processor.image_processor(images=image, return_tensors="pt")["pixel_values"].to(device)
                image_feature = blip_image_features(self.blip, pixels)
            state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device).reshape(1, -1)
            return self.forward_from_features(image_feature, text_feature, state_tensor, zero_image=zero_image)[0].cpu()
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


def phase3_policy(config, backbone, *, load_backbone):
    keys = ("model_name", "state_dim", "action_dim", "horizon", "fusion_dim", "architecture", "ablate_image", "max_text_length")
    return VLAActionPolicy(**{key: config[key] for key in keys}, backbone_config=backbone, load_backbone=load_backbone)


def load_fusion_checkpoint(path, device):
    from cache_blip import sha256

    trained = torch.load(path, map_location="cpu", weights_only=True)
    if sha256(BUNDLED_CHECKPOINT) != trained["backbone_checkpoint_sha256"]:
        raise ValueError("local BLIP backbone does not match the training checkpoint")
    payload, backbone = read_policy_checkpoint(BUNDLED_CHECKPOINT)
    model = phase3_policy(trained["config"], backbone, load_backbone=True)
    load_local_blip(model.blip, payload)
    missing = model.load_state_dict(trained["state_dict"], strict=False)
    if missing.unexpected_keys or set(missing.missing_keys) != {f"blip.{key}" for key in model.blip.state_dict()}:
        raise ValueError(f"invalid fusion checkpoint: {missing}")
    processor = BlipProcessor.from_pretrained(BUNDLED_CHECKPOINT.parent / "processor", local_files_only=True)
    return model.to(device).eval(), processor, trained


def train_cached(args):
    """Identical optimizer/data path for both conditions; only the image mask differs."""
    from cache_blip import source_metadata

    set_seed(args.seed)
    torch.set_num_threads(1)
    device = torch.device(args.device or "cpu")
    dataset = VLADataset(args.manifest, args.image_root)
    split_train, split_val, split = episode_split(dataset.records, args.val_ratio, args.seed)
    cache = torch.load(args.feature_cache, map_location="cpu", weights_only=True)
    source = source_metadata(args.manifest, args.max_text_length)
    if any(cache["metadata"].get(key) != value for key, value in source.items()):
        raise ValueError("cache does not match manifest, local backbone or preprocessing")
    states = torch.tensor([row["state"] for row in dataset.records], dtype=torch.float32, device=device)
    actions = torch.tensor([row["action"] for row in dataset.records], dtype=torch.float32, device=device)
    inputs = (cache["image"].to(device), cache["text"].to(device), states)
    if any(len(tensor) != len(dataset) or not torch.isfinite(tensor).all() for tensor in (*inputs, actions)):
        raise ValueError("cache and action dataset must be aligned and finite")
    positions, early = {}, []
    for row in dataset.records:
        episode = row["episode"]
        step = positions.get(episode, 0)
        early.append(step < 10)
        positions[episode] = step + 1
    early = torch.tensor(early, dtype=torch.bool, device=device)
    train_idx = torch.tensor(split_train, device=device)
    val_idx = torch.tensor(split_val, device=device)
    if not len(train_idx) or not len(val_idx) or not early[val_idx].any():
        raise ValueError("training requires disjoint train/validation trajectories with early frames")
    payload, backbone = read_policy_checkpoint(BUNDLED_CHECKPOINT)
    config = {"model_name": payload["config"]["model_name"], "state_dim": dataset.state_dim,
              "action_dim": dataset.action_dim, "horizon": dataset.horizon, "fusion_dim": args.fusion_dim,
              "architecture": "normalized_fusion", "ablate_image": args.ablate_image,
              "backbone_config": backbone.to_dict(), "max_text_length": args.max_text_length,
              "split": split, "manifest_sha256": manifest_digest(args.manifest),
              "train_seeds": sorted({dataset.records[i]["seed"] for i in split_train}),
              "val_seeds": sorted({dataset.records[i]["seed"] for i in split_val}),
              "optimizer": {"name": "AdamW", "learning_rate": args.learning_rate, "weight_decay": args.weight_decay,
                            "epochs": args.epochs, "batch_size": args.batch_size, "schedule": "cosine",
                            "seed": args.seed, "val_ratio": args.val_ratio, "loss": "normalized_mse",
                            "early_weight": args.early_weight, "augmentation_std": args.augmentation_std,
                            "device": str(device)}}
    del payload
    model = phase3_policy(config, backbone, load_backbone=False).to(device)
    model.state_mean.copy_(states[train_idx].mean(0))
    model.state_std.copy_(states[train_idx].std(0, unbiased=False).clamp_min(1e-6))
    model.action_mean.copy_(actions[train_idx].mean(0))
    model.action_std.copy_(actions[train_idx].std(0, unbiased=False).clamp_min(1e-6))
    # Optional perturbation labels use a local slope fitted to training data only.
    # This augmentation is never part of the model or its inference path.
    local_slope = None
    if args.augmentation_std > 0:
        norm = ((states[train_idx] - model.state_mean) / model.state_std).cpu().double()
        design = torch.cat((norm, torch.ones_like(norm[:, :1])), dim=1)
        target = ((actions[train_idx] - model.action_mean) / model.action_std).flatten(1).cpu().double()
        local_slope = torch.linalg.lstsq(design, target).solution[:-1].to(device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    shuffle = torch.Generator().manual_seed(args.seed)
    augment_rng = torch.Generator().manual_seed(args.seed + 1)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    history, best, best_weights = [], None, None
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        batches = train_idx[torch.randperm(len(train_idx), generator=shuffle).to(device)].split(args.batch_size)
        for idx in batches:
            image, text, state = (value[idx] for value in inputs)
            labels = actions[idx]
            if local_slope is not None:
                epsilon = torch.randn(state.shape, generator=augment_rng).to(device) * args.augmentation_std
                state = state + epsilon * model.state_std
                labels = labels + (epsilon @ local_slope).reshape_as(labels) * model.action_std
            prediction = model.forward_from_features(image, text, state)
            error = ((prediction - labels) / model.action_std).square().flatten(1).mean(1)
            loss = (error * torch.where(early[idx], args.early_weight, 1.0)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.inference_mode():
            prediction = torch.cat([model.forward_from_features(*(feature[idx] for feature in inputs))
                                    for idx in val_idx.split(args.batch_size)])
            error = prediction - actions[val_idx]
            metrics = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "train_loss": total / len(train_idx),
                       "val_loss": (error / model.action_std).square().mean().item(),
                       "val_mae": error.abs().mean().item(), "val_rmse": error.square().mean().sqrt().item(),
                       "val_first10_mae": error[early[val_idx]].abs().mean().item()}
        history.append(metrics)
        if best is None or metrics["val_loss"] < best["val_loss"]:
            best = metrics
            best_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        scheduler.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"epoch={epoch} loss={metrics['train_loss']:.5g} val={metrics['val_loss']:.5g} "
                  f"mae={metrics['val_mae']:.5g} first10={metrics['val_first10_mae']:.5g}", flush=True)
    torch.save({"config": config, "state_dict": best_weights, "best": best,
                "backbone_checkpoint_sha256": source["backbone_checkpoint_sha256"]}, output / "best.pt")
    (output / "training.json").write_text(json.dumps({"config": config, "train_samples": len(train_idx),
        "val_samples": len(val_idx), "val_first10_samples": int(early[val_idx].sum()), "best": best,
        "seconds": time.perf_counter() - started, "history": history}, indent=2) + "\n", encoding="utf-8")
    print(f"Best {best}; checkpoint: {output / 'best.pt'}", flush=True)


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
    parser.add_argument("--feature-cache", type=Path, help="Train normalized fusion on local frozen BLIP features")
    parser.add_argument("--ablate-image", action="store_true")
    parser.add_argument("--early-weight", type=float, default=1.0)
    parser.add_argument("--augmentation-std", type=float, default=0.0)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.log_every) < 1:
        parser.error("epochs, batch size and log interval must be positive")
    if args.feature_cache and (args.unfreeze_backbone or args.model_name or args.image_root or args.fusion_dim % 4):
        parser.error("cache training requires the frozen bundled model, manifest-relative images, and fusion dim divisible by four")
    if not args.feature_cache and (args.ablate_image or args.early_weight != 1 or args.augmentation_std != 0):
        parser.error("ablation and augmentation options require --feature-cache")
    if args.early_weight < 1 or args.augmentation_std < 0:
        parser.error("early weight must be at least one and augmentation std nonnegative")
    return args


if __name__ == "__main__":
    args = parse_args()
    (train_cached if args.feature_cache else train)(args)
