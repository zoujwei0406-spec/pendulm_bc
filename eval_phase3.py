"""Evaluate all seven Phase 3 controls; the image policy always renders and encodes live."""

import argparse
import csv
import json
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import gymnasium as gym
import mujoco
import numpy as np
import torch

from VLA_train import load_fusion_checkpoint
from lqr_expert import LQRExpert
from mujoco_vla_test import ENV_ID, INSTRUCTION, ROOT, get_image, get_state, make_renderer
from train_state import load_state_policy
from project_assets import CHECKPOINTS, MANIFEST
from cache_blip import sha256
from devices import DEVICES, cli_device

NAMES = ("zero", "expert", "state_affine", "state_mlp_tuned", "blip_vla", "blip_no_image", "blip_vla_zero_img_test")


def run(name, seeds, args, loaded):
    with ExitStack() as stack, torch.inference_mode():
        env = stack.enter_context(gym.make(ENV_ID, max_episode_steps=200))
        vision_calls = 0
        rendered = 0
        renderer = None
        online_vision = name == "blip_vla"
        if name in NAMES[-3:]:
            key = "no_image" if name == "blip_no_image" else "vla"
            if key not in loaded:
                path = args.no_image if key == "no_image" else args.vla
                loaded[key] = load_fusion_checkpoint(path, args.device)
            model, processor, checkpoint = loaded[key]
            expected = name == "blip_no_image"
            if checkpoint["config"]["ablate_image"] != expected:
                raise ValueError(f"incorrect checkpoint condition for {name}")
            if (set(checkpoint["config"]["train_seeds"]) | set(checkpoint["config"]["val_seeds"])) & set(seeds):
                raise ValueError("evaluation seeds overlap training or validation")
            if online_vision:
                renderer = stack.enter_context(make_renderer(env))

            def count_call(*unused):
                nonlocal vision_calls
                vision_calls += 1

            stack.callback(model.blip.vision_model.register_forward_hook(count_call).remove)

            def predict(state, image):
                return model.predict(processor, image, INSTRUCTION, state, args.device, cache_text=True,
                                     zero_image=name == "blip_vla_zero_img_test")[0].numpy()
        elif name in ("state_affine", "state_mlp_tuned"):
            path = args.affine if name == "state_affine" else args.mlp
            checkpoint = torch.load(path, weights_only=True, map_location="cpu")
            training = checkpoint["data"]
            from course_data import read_manifest
            from train_state import manifest_digest

            manifest = args.manifest
            if manifest_digest(manifest) != training["manifest_sha256"] or {
                row["seed"] for row in read_manifest(manifest)
            } & set(seeds):
                raise ValueError("evaluation overlaps state data or manifest does not match the checkpoint")
            model = load_state_policy(checkpoint)

            def predict(state, image):
                return model(torch.from_numpy(state).float()).numpy()
        elif name == "expert":
            expert = LQRExpert.from_env(env)

            def predict(state, image):
                return expert.action(state)
        else:
            def predict(state, image):
                return np.zeros(1, dtype=np.float32)

        # Warm the same path before timing. Reset explicitly; warmup is not a test frame.
        if name in NAMES[-3:]:
            env.reset(seed=seeds[0])
            predict(get_state(env, dtype=np.float64), get_image(env, renderer) if online_vision else None)
            vision_calls = 0
        rows = []
        for index, seed in enumerate(seeds, 1):
            env.reset(seed=seed)
            state = get_state(env, dtype=np.float64)
            peaks = np.abs(state[:2])
            reward_sum, elapsed = 0., 0.
            for step in range(1, 201):
                start = perf_counter()
                image = get_image(env, renderer) if online_vision else None
                rendered += int(online_vision)
                action = np.asarray(predict(state, image), dtype=env.action_space.dtype)
                if action.shape != env.action_space.shape or not np.isfinite(action).all():
                    raise RuntimeError(f"invalid action for {name} on seed {seed}, step {step}")
                action = np.clip(action, env.action_space.low, env.action_space.high)
                _, reward, terminated, truncated, _ = env.step(action)
                state = get_state(env, dtype=np.float64)
                elapsed += perf_counter() - start
                if not np.isfinite(state).all():
                    raise RuntimeError(f"nonfinite state for {name} on seed {seed}, step {step}")
                reward_sum += reward
                peaks = np.maximum(peaks, np.abs(state[:2]))
                if terminated or truncated:
                    break
            rows.append({"policy": name, "seed": seed, "steps": step, "return": float(reward_sum),
                         "limit_reached": bool(step == 200 and not terminated and truncated),
                         "terminated": bool(terminated), "truncated": bool(truncated),
                         "max_abs_x": float(peaks[0]), "max_abs_theta": float(peaks[1]),
                         "elapsed_seconds": elapsed, "mean_step_ms": 1000 * elapsed / step})
            if index == 1 or index % 5 == 0 or index == len(seeds) or terminated:
                print(f"{name} {index}/{len(seeds)} seed={seed} steps={step} avg={1000*elapsed/step:.2f}ms", flush=True)
        steps = sum(row["steps"] for row in rows)
        expected = steps if online_vision else 0
        if rendered != expected or vision_calls != expected:
            raise RuntimeError(f"live render/encoder mismatch: {rendered=}, {vision_calls=}, {steps=}")
    return rows, {"measured_steps": steps, "live_renders": rendered, "vision_encoder_calls": vision_calls}


def summarize(rows, audit):
    rewards = np.array([row["return"] for row in rows])
    return {"full_episodes": sum(row["limit_reached"] for row in rows), "episodes": len(rows),
            "mean_return": float(rewards.mean()), "std_return": float(rewards.std()),
            "min_return": float(rewards.min()), "max_return": float(rewards.max()),
            "max_abs_x": max(row["max_abs_x"] for row in rows), "max_abs_theta": max(row["max_abs_theta"] for row in rows),
            "mean_step_ms": 1000 * sum(row["elapsed_seconds"] for row in rows) / audit["measured_steps"], **audit}


def save_results(output, report):
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(output)
    csv_output = output.with_suffix(".csv")
    tmp = output.with_suffix(".csv.tmp")
    group_columns = ("full_episodes", "mean_return", "mean_step_ms")
    fieldnames = [*report["episodes"][0], *(f"group_{name}" for name in group_columns)]
    with tmp.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in report["episodes"]:
            group = report["summary"][row["policy"]]
            writer.writerow({**row, **{f"group_{name}": group[name] for name in group_columns}})
    tmp.replace(csv_output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policies", nargs="+", choices=NAMES, default=NAMES)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--device", choices=DEVICES)
    parser.add_argument("--vla", type=Path, default=CHECKPOINTS["blip_vla"])
    parser.add_argument("--no-image", type=Path, default=CHECKPOINTS["blip_no_image"])
    parser.add_argument("--affine", type=Path, default=CHECKPOINTS["state_affine"])
    parser.add_argument("--mlp", type=Path, default=CHECKPOINTS["state_mlp_tuned"])
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/comparison.json")
    args = parser.parse_args()
    args.device = cli_device(parser, args.device)
    if args.episodes < 1 or len(set(args.policies)) != len(args.policies):
        parser.error("provide positive episode count and distinct policies")
    torch.set_num_threads(1)
    seeds = list(range(args.seed, args.seed + args.episodes))
    if "blip_vla" in args.policies and "blip_no_image" in args.policies:
        configs = [torch.load(p, map_location="cpu", weights_only=True)["config"] for p in (args.vla, args.no_image)]
        if {key: val for key, val in configs[0].items() if key != "ablate_image"} != {
            key: val for key, val in configs[1].items() if key != "ablate_image"
        }:
            raise ValueError("ablation conditions differ beyond the image mask")
    report = {"env_id": ENV_ID, "gymnasium": gym.__version__, "mujoco": mujoco.__version__, "seeds": seeds,
              "max_steps": 200, "device": args.device, "vla_checkpoint": str(args.vla),
              "checkpoint_sha256": {name: sha256(path) for name, path in
                  (("blip_vla", args.vla), ("blip_no_image", args.no_image), ("state_affine", args.affine), ("state_mlp_tuned", args.mlp))
                  if name in args.policies or (name == "blip_vla" and "blip_vla_zero_img_test" in args.policies)},
              "no_image_checkpoint": str(args.no_image), "step_timing": "state acquisition, render if used, synchronized inference and env.step; excludes warmup/reset",
              "summary": {}, "episodes": []}
    loaded = {}
    for name in args.policies:
        rows, audit = run(name, seeds, args, loaded)
        report["episodes"].extend(rows)
        report["summary"][name] = summarize(rows, audit)
        save_results(args.output, report)
        print(f"{name}: {report['summary'][name]}", flush=True)
    if "blip_vla" in args.policies:
        result = report["summary"]["blip_vla"]["full_episodes"]
        if (args.episodes == 10 and result < 10) or (args.episodes == 50 and result < 48):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
