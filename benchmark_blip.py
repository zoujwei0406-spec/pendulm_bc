"""Time the saved BLIP policy and frozen visual features on CUDA, MPS or CPU."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import gymnasium as gym
import mujoco
import numpy as np
import torch
from PIL import Image
from transformers import __version__ as transformers_version

from course_data import read_manifest
from devices import DEVICES, cli_device
from mujoco_vla_test import ENV_ID, INSTRUCTION, ROOT, get_image, get_state, load_blip_policy, make_renderer
from project_assets import CHECKPOINTS


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def clear_device_cache(name):
    if name == "cuda":
        torch.cuda.empty_cache()
    elif name == "mps":
        torch.mps.empty_cache()


def measure_rollout(model, processor, device, steps, warmup):
    times, render_times, policy_times = [], [], []
    with gym.make(ENV_ID, max_episode_steps=steps + warmup + 1) as env:
        with make_renderer(env) as renderer:
            def step():
                synchronize(device)
                start = perf_counter()
                image = get_image(env, renderer)
                rendered = perf_counter()
                raw = model.predict(processor, image, INSTRUCTION, get_state(env).tolist(), device,
                                    cache_text=model.architecture != "legacy")[0].numpy()
                synchronize(device)
                predicted = perf_counter()
                action = np.clip(raw, env.action_space.low, env.action_space.high).astype(env.action_space.dtype)
                _, _, terminated, truncated, _ = env.step(action)
                end = perf_counter()
                return end - start, rendered - start, predicted - rendered, terminated or truncated

            env.reset(seed=1000)
            for _ in range(warmup):
                if step()[-1]:
                    env.reset(seed=1000)
            env.reset(seed=1000)
            resets = 0
            for index in range(steps):
                total, render, policy, done = step()
                times.append(total)
                render_times.append(render)
                policy_times.append(policy)
                if done and index + 1 < steps:
                    resets += 1
                    env.reset(seed=1000)
    return {"steps": steps, "warmup_steps": warmup, "seed": 1000, "midrun_resets": resets,
            "total_seconds": sum(times), "mean_ms": 1000 * float(np.mean(times)),
            "median_ms": 1000 * float(np.median(times)), "p95_ms": 1000 * float(np.percentile(times, 95)),
            "render_mean_ms": 1000 * float(np.mean(render_times)), "predict_mean_ms": 1000 * float(np.mean(policy_times)),
            "step_ms": [value * 1000 for value in times]}


@torch.inference_mode()
def measure_features(model, processor, device, image_paths, batch_size):
    def extract(paths):
        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        pixels = processor.image_processor(images=images, return_tensors="pt")["pixel_values"].to(device)
        return model.blip.vision_model(pixel_values=pixels).pooler_output.cpu()

    extract(image_paths[:batch_size])  # Warm up one batch outside measurement.
    synchronize(device)
    start = perf_counter()
    features = torch.cat([extract(image_paths[i:i + batch_size]) for i in range(0, len(image_paths), batch_size)])
    synchronize(device)
    elapsed = perf_counter() - start
    if len(features) != len(image_paths) or not torch.isfinite(features).all():
        raise RuntimeError("invalid frozen vision features")
    return {"images": len(image_paths), "batch_size": batch_size, "warmup_images": min(batch_size, len(image_paths)),
            "seconds": elapsed, "images_per_second": len(image_paths) / elapsed, "shape": list(features.shape)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=DEVICES, nargs="+", help="One or more devices; auto-select one by default")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--images", type=int, default=100)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINTS["blip_vla"],
                        help="Defaults to the v2 vision model; supply the bundled full model to time the legacy policy")
    parser.add_argument("--output", type=Path, default=Path("runs/blip_benchmark.json"))
    args = parser.parse_args()
    devices = [cli_device(parser, name) for name in (args.device or [None])]
    if min(args.steps, args.batch_size, args.images) < 1 or args.warmup < 0:
        parser.error("steps, batch size and images must be positive; warmup must be nonnegative")
    data = ROOT / "mujoco_data"
    records = read_manifest(data / "manifest.jsonl")
    if args.images > len(records):
        parser.error("not enough images in the manifest")
    indices = np.linspace(0, len(records) - 1, args.images, dtype=int)
    image_paths = [data / records[index]["image"] for index in indices]
    report = {"platform": platform.platform(), "torch": torch.__version__, "numpy": np.__version__,
              "transformers": transformers_version, "gymnasium": gym.__version__, "mujoco": mujoco.__version__,
              "checkpoint": str(args.checkpoint.resolve().relative_to(ROOT)) if args.checkpoint.resolve().is_relative_to(ROOT)
              else str(args.checkpoint), "feature_sampling": "evenly spaced manifest rows",
              "rollout_scope": "RGB render and PIL conversion, processor, transfers, prediction, clipping, env.step",
              "feature_scope": "PNG read, RGB conversion, preprocessing, transfer, frozen BLIP vision pooled features back to CPU; no text",
              "devices": {}}
    failed = False
    for name in dict.fromkeys(devices):
        entry = {}
        try:
            print(f"Loading policy on {name}...", flush=True)
            model, processor, device = load_blip_policy(args.checkpoint, name)
            entry["torch_intraop_threads"] = torch.get_num_threads()
            entry["rollout"] = measure_rollout(model, processor, device, args.steps, args.warmup)
            print(f"{name} rollout: {entry['rollout']['mean_ms']:.2f} ms/step", flush=True)
            entry["features"] = measure_features(model, processor, device, image_paths, args.batch_size)
            entry["status"] = "ok"
            print(f"{name} features: {entry['features']['seconds']:.3f} s", flush=True)
        except (RuntimeError, NotImplementedError) as exc:
            entry.update(status="failed", error=str(exc))
            print(f"{name} benchmark failed: {exc}", flush=True)
            failed = True
        finally:
            report["devices"][name] = entry
            if "model" in locals():
                del model, processor
            clear_device_cache(name)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"report: {args.output}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
