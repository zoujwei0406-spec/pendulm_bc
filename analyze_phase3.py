"""Audit offline action errors and matched conditions without running BLIP encoders."""

import argparse
import json
from pathlib import Path

import torch
from transformers import BlipConfig

from VLA_train import phase3_policy
from course_data import episode_split, read_manifest
from train_state import load_state_policy, manifest_digest, state_action_tensors
from project_assets import CHECKPOINTS, MANIFEST, ROOT


def errors(prediction, actions, first):
    diff = prediction.flatten(1) - actions.flatten(1)
    return {"mae": diff.abs().mean().item(), "rmse": diff.square().mean().sqrt().item(),
            "first10_mae": diff[first].abs().mean().item(), "first10_rmse": diff[first].square().mean().sqrt().item()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "runs/blip_cache.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/offline_audit.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    manifest = MANIFEST
    records = read_manifest(manifest)
    train, val, split = episode_split(records, 0.2, 42)
    counts = {}
    is_early = []
    for row in records:
        step = counts.get(row["episode"], 0)
        is_early.append(step < 10)
        counts[row["episode"]] = step + 1
    first = torch.tensor(is_early)[val]
    state, action = state_action_tensors(records)
    cache = torch.load(args.cache, map_location="cpu", weights_only=True)
    provenance = manifest_digest(manifest)
    if cache["metadata"]["manifest_sha256"] != provenance:
        raise ValueError("feature cache does not match dataset")
    result = {"cache": cache["metadata"], "train_samples": len(train), "val_samples": len(val),
              "val_first10_samples": int(first.sum()), "split": split, "state_models": {}, "vla_models": {}}

    historical = json.loads((ROOT / "results/offline_audit.json").read_text(encoding="utf-8"))["state_models"]
    result["state_models"] = dict(historical)
    paths = {"default_80_epochs": CHECKPOINTS["state_mlp_default"],
             "tuned_120_epochs": CHECKPOINTS["state_mlp_tuned"], "affine": CHECKPOINTS["state_affine"]}
    for name, path in paths.items():
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["data"]["split"] != split or payload["data"]["manifest_sha256"] != provenance:
            raise ValueError(f"different dataset or split for {name}")
        model = load_state_policy(payload)
        stats = {**historical[name], **errors(model(state[val]), action[val], first), "best_epoch": payload["epoch"]}
        result["state_models"][name] = stats

    pair = []
    for name in ("blip_vla", "blip_no_image"):
        payload = torch.load(CHECKPOINTS[name], map_location="cpu", weights_only=True)
        config = payload["config"]
        pair.append({key: value for key, value in config.items() if key != "ablate_image"})
        if config["manifest_sha256"] != provenance or config["split"] != split:
            raise ValueError("VLA split or manifest does not match the state experiments")
        model = phase3_policy(config, BlipConfig.from_dict(config["backbone_config"]), load_backbone=False)
        model.load_state_dict(payload["state_dict"], strict=True)
        model.eval()
        torch.testing.assert_close(model.state_mean, state[train].mean(0), rtol=0, atol=0)
        torch.testing.assert_close(model.state_std, state[train].std(0, unbiased=False).clamp_min(1e-6), rtol=0, atol=0)
        torch.testing.assert_close(model.action_mean.flatten(), action[train].mean(0), rtol=0, atol=0)
        torch.testing.assert_close(model.action_std.flatten(), action[train].std(0, unbiased=False).clamp_min(1e-6), rtol=0, atol=0)
        inputs = (cache["image"][val], cache["text"][val], state[val])
        prediction = model.forward_from_features(*inputs)
        result["vla_models"][name] = {"best": payload["best"], **errors(prediction, action[val], first)}
        if name == "blip_vla":
            zero = model.forward_from_features(*inputs, zero_image=True)
            result["vla_models"]["blip_vla_zero_img_test"] = {
                **errors(zero, action[val], first), "mean_action_change": (prediction - zero).abs().mean().item()}
    if pair[0] != pair[1]:
        raise ValueError("VLA training conditions differ beyond image ablation")
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
