"""Collect InvertedPendulum demonstrations, compare policies, or show a rollout."""

import argparse
import csv
import json
import time
from contextlib import ExitStack
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from lqr_expert import LQRExpert

ENV_ID = "InvertedPendulum-v5"
INSTRUCTION = "keep the pole upright"
ROOT = Path(__file__).resolve().parent
POLICIES = ("zero", "expert", "state", "blip")


def get_state(env, *, dtype=np.float32):
    data = env.unwrapped.data
    return np.concatenate((data.qpos, data.qvel)).astype(dtype, copy=False)


def legacy_action(state):
    x, theta, dx, dtheta = state
    return [float(np.clip(8.0 * theta + 1.5 * dtheta - 0.2 * x - 0.1 * dx, -1, 1))]


def make_expert(env, controller):
    if controller == "lqr":
        return LQRExpert.from_env(env).action
    if controller == "legacy":
        return legacy_action
    raise ValueError(f"unknown expert controller: {controller}")


def make_renderer(env):
    model = env.unwrapped.model
    return mujoco.Renderer(
        model, height=min(480, model.vis.global_.offheight), width=min(480, model.vis.global_.offwidth)
    )


def get_image(env, renderer):
    renderer.update_scene(env.unwrapped.data)
    return Image.fromarray(renderer.render())


def collect(args):
    output = Path(args.output_dir)
    image_dir = output / "images"
    image_dir.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        env = gym.make(ENV_ID, render_mode="rgb_array", max_episode_steps=args.max_steps)
        stack.callback(env.close)
        expert = make_expert(env, args.expert_controller)
        manifest = stack.enter_context((output / "manifest.jsonl").open("x", encoding="utf-8"))
        count = 0
        episodes = []
        for episode in range(args.episodes):
            seed = args.seed + episode
            env.reset(seed=seed)
            total_reward = 0.0
            for step in range(args.max_steps):
                state = get_state(env, dtype=np.float64)
                action = np.asarray(expert(state), dtype=env.action_space.dtype)
                if not np.isfinite(state).all() or not env.action_space.contains(action):
                    raise RuntimeError(f"invalid state or action during collection: seed={seed}, step={step}")
                image_path = image_dir / f"episode_{episode:04d}_step_{step:04d}.png"
                Image.fromarray(env.render()).save(image_path)
                manifest.write(json.dumps({"image": image_path.relative_to(output).as_posix(), "episode": episode,
                    "seed": seed, "instruction": INSTRUCTION, "state": state.astype(np.float32).tolist(),
                    "action": [action.tolist()]}) + "\n")
                count += 1
                _, reward, terminated, truncated, _ = env.step(action)
                total_reward += float(reward)
                if terminated or truncated:
                    break
            episodes.append({"episode": episode, "seed": seed, "steps": step + 1, "return": total_reward,
                             "terminated": bool(terminated), "truncated": bool(truncated)})
    full = sum(row["steps"] == args.max_steps and not row["terminated"] and row["truncated"] for row in episodes)
    collection = {"env_id": ENV_ID, "expert_controller": args.expert_controller, "gymnasium": gym.__version__,
                  "mujoco": mujoco.__version__, "seed": args.seed, "max_steps": args.max_steps,
                  "samples": count, "full_episodes": full, "episodes": episodes}
    (output / "collection.json").write_text(json.dumps(collection, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {count} samples to {output / 'manifest.jsonl'}")
    print(f"Unterminated episodes at the time limit: {full}/{args.episodes}")
    if args.require_full_episodes and full != args.episodes:
        raise SystemExit("collection failed: not all episodes reached the time limit without instability")


def make_policy(name, args):
    if name == "zero":
        return lambda state, image: [0.0]
    if name == "state":
        import torch

        from train_state import load_state_policy

        model = load_state_policy(torch.load(args.state_checkpoint, map_location="cpu", weights_only=True))

        @torch.inference_mode()
        def predict(state, image):
            return model(torch.from_numpy(state)).numpy()

        return predict

    model, processor, device = load_blip_policy(args.checkpoint, args.device)
    return lambda state, image: model.predict(processor, image, INSTRUCTION, state.tolist(), device,
                                              cache_text=model.architecture != "legacy")[0].numpy()


def load_blip_policy(checkpoint, device=None):
    import torch
    from transformers import BlipProcessor
    from VLA_train import VLAActionPolicy, default_device, load_fusion_checkpoint, read_policy_checkpoint

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    device = torch.device(device or default_device())
    checkpoint = Path(checkpoint)
    payload, config = read_policy_checkpoint(checkpoint)
    info = payload["config"]
    if info.get("architecture") == "normalized_fusion":
        model, processor, _ = load_fusion_checkpoint(checkpoint, device)
        return model, processor, device
    model = VLAActionPolicy(info["model_name"], info["state_dim"], info["action_dim"], info["horizon"],
                            info["fusion_dim"], backbone_config=config)
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    processor = BlipProcessor.from_pretrained(checkpoint.parent / "processor", local_files_only=True)
    return model, processor, device


def rollout(name, args):
    predict = None if name == "expert" else make_policy(name, args)
    rows = []
    gif = getattr(args, "gif", None)
    frames = []
    font = ImageFont.load_default(size=16) if gif else None
    with ExitStack() as stack:
        env = gym.make(ENV_ID, render_mode="human" if args.render else None, max_episode_steps=args.max_steps)
        stack.callback(env.close)
        if name == "expert":
            expert = make_expert(env, args.expert_controller)
        renderer = stack.enter_context(make_renderer(env)) if name == "blip" or gif else None
        for seed in range(args.seed, args.seed + args.episodes):
            env.reset(seed=seed)
            observation = get_state(env, dtype=np.float64)
            max_abs_x, max_abs_theta = np.abs(observation[:2])
            total = 0.0
            for step in range(1, args.max_steps + 1):
                use_lqr = name == "expert" and args.expert_controller == "lqr"
                state = observation if use_lqr else observation.astype(np.float32)
                image = get_image(env, renderer) if renderer else None
                action = np.asarray(expert(state) if name == "expert" else predict(state, image), dtype=env.action_space.dtype)
                if action.shape != env.action_space.shape or not np.isfinite(action).all():
                    raise ValueError(f"invalid {name} action at seed={seed}, step={step}: {action}")
                action = np.clip(action, env.action_space.low, env.action_space.high)
                _, reward, terminated, truncated, _ = env.step(action)
                total += float(reward)
                observation = get_state(env, dtype=np.float64)
                if not np.isfinite(observation).all():
                    raise RuntimeError(f"nonfinite state for {name} at seed={seed}, step={step}")
                max_abs_x, max_abs_theta = np.maximum((max_abs_x, max_abs_theta), np.abs(observation[:2]))
                if gif:
                    frame = get_image(env, renderer).resize((360, 360))
                    draw = ImageDraw.Draw(frame)
                    draw.rectangle((0, 0, 360, 53), fill="white")
                    draw.text((8, 5), f"{name}  seed {seed}  step {step}/{args.max_steps}", font=font, fill="black")
                    status = "STOP" if terminated else "LIMIT" if truncated else "RUN"
                    draw.text((8, 29), f"u {action[0]:+.3f}  angle {observation[1]:+.3f} rad  {status}", font=font, fill="black")
                    frames.append(frame)
                if args.verbose:
                    print(f"seed={seed} step={step} action={action[0]:+.4f} x={state[0]:+.4f} rad={state[1]:+.4f}")
                if args.render and args.render_delay:
                    time.sleep(args.render_delay)
                if terminated or truncated:
                    break
            rows.append({"policy": name, "seed": seed, "steps": step, "return": total,
                         "limit_reached": bool(step == args.max_steps and not terminated and truncated),
                         "terminated": bool(terminated), "truncated": bool(truncated),
                         "max_abs_x": float(max_abs_x), "max_abs_theta": float(max_abs_theta)})
            print(f"{name:6} seed={seed} steps={step} return={total:.0f} terminated={terminated}", flush=True)
        if args.render and args.hold_seconds:
            time.sleep(args.hold_seconds)
    if gif:
        path = Path(gif)
        path.parent.mkdir(parents=True, exist_ok=True)
        frames[0].save(path, save_all=True, append_images=frames[1:],
                       duration=[70] * (len(frames) - 1) + [1500], loop=0)
        print(f"saved demo to {path}")
    return rows


def evaluate(args):
    policies = args.policies if args.command == "compare" else [args.policy]
    if len(set(policies)) != len(policies):
        raise ValueError("choose each policy only once")
    seeds = list(range(args.seed, args.seed + args.episodes))
    offline_validation = None
    if args.state_val_manifest is not None:
        if "state" not in policies:
            raise ValueError("--state-val-manifest requires the state policy")
        from train_state import verify_checkpoint_validation

        offline_validation = verify_checkpoint_validation(args.state_checkpoint, args.state_val_manifest, seeds)
    rows, summary = [], {}
    for name in policies:
        episodes = rollout(name, args)
        rows.extend(episodes)
        scores = np.array([row["return"] for row in episodes])
        successes = sum(row["limit_reached"] for row in episodes)
        summary[name] = {"mean_return": float(scores.mean()), "std_return": float(scores.std()),
                         "min_return": float(scores.min()), "max_return": float(scores.max()),
                         "episodes": len(episodes), "limit_reached_count": successes,
                         "limit_reached_rate": successes / len(episodes),
                         "max_abs_x": max(row["max_abs_x"] for row in episodes),
                         "max_abs_theta": max(row["max_abs_theta"] for row in episodes)}
        print(f"{name}: {summary[name]}", flush=True)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        metadata = {"env_id": ENV_ID, "max_steps": args.max_steps, "seeds": seeds,
                    "gymnasium": gym.__version__, "mujoco": mujoco.__version__,
                    "checkpoints": {key: path for key, path in (("blip", args.checkpoint), ("state", args.state_checkpoint)) if key in policies},
                    "summary": summary, "episodes": rows}
        if "expert" in policies:
            metadata["expert_controller"] = args.expert_controller
        if offline_validation is not None:
            metadata["state_offline_validation"] = offline_validation
        output.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect_parser = commands.add_parser("collect")
    collect_parser.add_argument("--output-dir", default="new_data")
    collect_parser.add_argument("--require-full-episodes", action="store_true",
                                help="Fail if any demonstration terminates before the time limit or is unstable at it")
    eval_parser = commands.add_parser("eval")
    eval_parser.add_argument("--policy", choices=POLICIES, default="blip")
    eval_parser.add_argument("--render", action="store_true")
    eval_parser.add_argument("--render-delay", type=float, default=0.08)
    eval_parser.add_argument("--hold-seconds", type=float, default=3.0)
    eval_parser.add_argument("--gif", help="Save one annotated rollout as an animated GIF")
    compare = commands.add_parser("compare")
    compare.add_argument("--policies", nargs="+", choices=POLICIES, default=list(POLICIES))
    compare.set_defaults(render=False, hold_seconds=0.0, render_delay=0.0)
    for item in (eval_parser, compare):
        item.add_argument("--checkpoint", default=str(ROOT / "vla-checkpoint" / "vla_policy.pt"))
        item.add_argument("--state-checkpoint", default=str(ROOT / "checkpoints" / "state_affine" / "best.pt"))
        item.add_argument("--state-val-manifest", help="Verify the saved validation split and report offline MAE/RMSE")
        item.add_argument("--device", default=None)
        item.add_argument("--verbose", action="store_true")
        item.add_argument("--output", default="runs/comparison.json" if item is compare else None)
    for item, seed, episodes in ((collect_parser, 42, 20), (eval_parser, 1000, 1), (compare, 1000, 10)):
        item.add_argument("--expert-controller", choices=("lqr", "legacy"), default="lqr",
                          help="LQR by default; legacy is only for reproducing the historical report")
        item.add_argument("--episodes", type=int, default=episodes)
        item.add_argument("--seed", type=int, default=seed)
        item.add_argument("--max-steps", type=int, default=200)
    args = parser.parse_args()
    if min(args.episodes, args.max_steps) < 1 or args.seed < 0:
        parser.error("episodes and max steps must be positive; seed must be nonnegative")
    if args.command == "eval" and min(args.render_delay, args.hold_seconds) < 0:
        parser.error("render delays must be nonnegative")
    if args.command == "eval" and args.gif and (args.episodes != 1 or args.max_steps > 1000):
        parser.error("GIF recording requires one episode and at most 1000 steps")
    return args


if __name__ == "__main__":
    args = parse_args()
    (collect if args.command == "collect" else evaluate)(args)
