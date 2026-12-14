"""Precompute offline frozen BLIP features for the Phase 3 training manifest."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader
from transformers import BlipForConditionalGeneration, BlipProcessor
from devices import DEVICES, cli_device

from VLA_train import (BUNDLED_CHECKPOINT, VLADataset, blip_image_features, blip_text_features,
                       load_local_blip, make_collate_fn, read_policy_checkpoint)


def sha256(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def source_metadata(manifest, max_text_length=32):
    return {"manifest_sha256": sha256(manifest), "backbone_checkpoint_sha256": sha256(BUNDLED_CHECKPOINT),
            "processor_sha256": {p.name: sha256(p) for p in sorted((BUNDLED_CHECKPOINT.parent / "processor").iterdir())
                                 if p.is_file()}, "max_text_length": max_text_length}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("mujoco_data/manifest.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("runs/blip_cache.pt"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=DEVICES)
    args = parser.parse_args()
    if args.batch_size < 1 or args.output.exists():
        parser.error("provide a positive batch size and a new cache path")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    device = torch.device(cli_device(parser, args.device))
    payload, config = read_policy_checkpoint(BUNDLED_CHECKPOINT)
    blip = BlipForConditionalGeneration(config)
    tensor_count = load_local_blip(blip, payload)
    del payload
    blip = blip.requires_grad_(False).eval().to(device)
    processor = BlipProcessor.from_pretrained(BUNDLED_CHECKPOINT.parent / "processor", local_files_only=True)
    dataset = VLADataset(str(args.manifest))
    instructions = list(dict.fromkeys(row["instruction"] for row in dataset.records))
    ids = {text: index for index, text in enumerate(instructions)}
    metadata = source_metadata(args.manifest)
    metadata.update(device=str(device), batch_size=args.batch_size, samples=len(dataset),
                    backbone_tensors=tensor_count, unique_instructions=len(instructions), torch=str(torch.__version__))
    loader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=make_collate_fn(processor, 32), shuffle=False)
    features = []
    start = perf_counter()
    with torch.inference_mode():
        text = processor.tokenizer(instructions, return_tensors="pt", padding=True, truncation=True, max_length=32).to(device)
        text_bank = blip_text_features(blip, text["input_ids"], text["attention_mask"]).cpu()
        for step, batch in enumerate(loader, 1):
            features.append(blip_image_features(blip, batch["pixel_values"].to(device)).cpu())
            if step == 1 or step % 20 == 0 or step == len(loader):
                print(f"Cache batch {step}/{len(loader)}: {perf_counter()-start:.1f}s", flush=True)
        image = torch.cat(features)
        text = text_bank[[ids[row["instruction"]] for row in dataset.records]]
    elapsed = perf_counter() - start
    if not torch.isfinite(image).all() or not torch.isfinite(text).all():
        raise ValueError("non-finite frozen features")
    metadata.update(extraction_seconds=elapsed, samples_per_second=len(dataset) / elapsed,
                    image_shape=list(image.shape), text_shape=list(text.shape))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"metadata": metadata, "image": image, "text": text}, args.output)
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
