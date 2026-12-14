"""Paired reset-angle and impulse tests on the frozen Phase 3 policies."""

import argparse
import csv
import json
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import gymnasium as gym
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from cache_blip import sha256
from devices import DEVICES, cli_device
from lqr_expert import LQRExpert
from mujoco_vla_test import ENV_ID, INSTRUCTION, ROOT, get_image, get_state, legacy_action, make_renderer
from train_state import load_state_policy
from VLA_train import BUNDLED_CHECKPOINT, load_fusion_checkpoint
from project_assets import CHECKPOINTS, DEMO_NAMES

MAX_STEPS = 200
SHOCK_STEP = 50  # After 50 actions, before choosing action 51.
ANGLE_BAND, SPEED_BAND, HOLD_STEPS = 0.01, 0.05, 10
POLICIES = ("expert", "state_affine", "state_mlp_tuned", "blip_vla", "blip_no_image")
TRACE_POLICIES = ("zero", "legacy_expert", "expert", "state_mlp_tuned", "blip_vla", "blip_no_image")


@dataclass(frozen=True)
class Scenario:
    kind: str
    magnitude: float = 0.0

    @property
    def key(self):
        return "standard" if self.kind == "standard" else f"{self.kind}_{self.magnitude:g}"

    @property
    def seeds(self):
        return range(3000, 3010) if self.kind == "angle" else range(1000, 1010) if self.kind == "shock" else (1000,)


SCENARIOS = (Scenario("standard"), *(Scenario("angle", x) for x in (.03, .06, .09, .12, .15)),
             *(Scenario("shock", x) for x in (.3, .6)))


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def reset(env, scenario, seed):
    env.reset(seed=seed)
    sim = env.unwrapped
    if scenario.kind == "angle":
        # Alternating signs: the exact same seed/sign pair for every policy and amplitude.
        sim.data.qpos[1] = scenario.magnitude * (1 if seed % 2 == 0 else -1)
        mujoco.mj_forward(sim.model, sim.data)
    return get_state(env, dtype=np.float64)


def impulse(env, change):
    sim = env.unwrapped
    before = float(sim.data.qvel[1])
    sim.data.qvel[1] += change
    mujoco.mj_forward(sim.model, sim.data)
    return before, float(sim.data.qvel[1])


def load_predictor(name, env, stack, device):
    if name in ("blip_vla", "blip_no_image"):
        model, processor, payload = load_fusion_checkpoint(ROOT / CHECKPOINTS[name], device)
        if payload["config"]["ablate_image"] != (name == "blip_no_image"):
            raise ValueError("BLIP checkpoint does not match requested image condition")
        calls = [0]

        def count(*unused):
            calls[0] += 1

        stack.callback(model.blip.vision_model.register_forward_hook(count).remove)
        def predict(state, image):
            return model.predict(processor, image, INSTRUCTION, state, device, cache_text=True)[0].numpy()

        return predict, calls
    if name in ("state_affine", "state_mlp_tuned"):
        model = load_state_policy(torch.load(ROOT / CHECKPOINTS[name], map_location="cpu", weights_only=True))
        def predict(state, image):
            return model(torch.as_tensor(state, dtype=torch.float32)).numpy()

        return predict, [0]
    if name == "expert":
        expert = LQRExpert.from_env(env)
        return lambda state, image: expert.action(state), [0]
    if name == "legacy_expert":
        return lambda state, image: legacy_action(state.astype(np.float32)), [0]
    if name == "zero":
        return lambda state, image: np.zeros(1, dtype=np.float32), [0]
    raise ValueError(f"unknown policy {name}")


def frame_image(image, name, sample, status):
    output = Image.new("RGB", (640, 490), "#f8fafc")
    output.paste(image.resize((400, 400), Image.Resampling.LANCZOS), (120, 88))
    draw = ImageDraw.Draw(output)
    draw.rectangle((0, 0, 640, 87), fill="#152940")
    font = ImageFont.load_default(size=21)
    title = {"expert": "LQR expert", "state_mlp_tuned": "Tuned state MLP", "blip_vla": "BLIP VLA | live vision"}[name]
    draw.text((16, 10), f"{title}    {sample['step']:03d}/200    {status}", font=font, fill="white")
    draw.text((16, 47), f"u {sample['u']:+.4f}    theta {sample['theta']:+.5f} rad    x {sample['x']:+.5f} m",
              font=font, fill="#dbeafa")
    return output.quantize(colors=128, dither=Image.Dither.NONE)


def run_episode(env, policy, scenario, seed, predict, calls, renderer, demo_path=None):
    state = reset(env, scenario, seed)
    dt = env.unwrapped.dt
    trace = [{"step": 0, "time_s": 0.0, "theta": float(state[1]), "x": float(state[0]), "u": None,
              "dtheta": float(state[3])}]
    frames = []
    display_data = mujoco.MjData(env.unwrapped.model) if demo_path is not None else None
    peak = np.abs(state[:2])
    initial = state.tolist()
    first_call = calls[0]
    online = policy == "blip_vla"
    impact = None
    post_peak, recovered, consecutive = None, None, 0
    score, renders = 0., 0
    for step in range(1, MAX_STEPS + 1):
        if scenario.kind == "shock" and step == SHOCK_STEP + 1:
            impact = impulse(env, scenario.magnitude)
            state = get_state(env, dtype=np.float64)
            post_peak = abs(float(state[1]))
        image = get_image(env, renderer) if online else None
        renders += int(online)
        action = np.asarray(predict(state, image), dtype=env.action_space.dtype)
        if action.shape != env.action_space.shape or not np.isfinite(action).all():
            raise ValueError(f"invalid action at {policy=} {seed=} {step=}")
        action = np.clip(action, env.action_space.low, env.action_space.high)
        _, reward, terminated, truncated, _ = env.step(action)
        state = get_state(env, dtype=np.float64)
        if not np.isfinite(state).all():
            raise ValueError(f"invalid state at {policy=} {seed=} {step=}")
        peak = np.maximum(peak, np.abs(state[:2]))
        score += float(reward)
        sample = {"step": step, "time_s": step * dt, "theta": float(state[1]), "x": float(state[0]),
                  "u": float(action[0]), "dtheta": float(state[3])}
        trace.append(sample)
        if impact is not None:
            post_peak = max(post_peak, abs(sample["theta"]))
            in_band = abs(sample["theta"]) <= ANGLE_BAND and abs(sample["dtheta"]) <= SPEED_BAND
            consecutive = consecutive + 1 if in_band else 0
            if recovered is None and consecutive >= HOLD_STEPS:
                recovered = (step - SHOCK_STEP) * dt  # Confirmation at the end of the dwell window.
        if demo_path is not None:
            status = "STOP" if terminated else "LIMIT" if truncated else "RUN"
            # Draw the post-action pose on scratch data. Do not refresh or mutate
            # live simulation data just to record a frame.
            model = env.unwrapped.model
            display_data.qpos[:] = state[:2]
            display_data.qvel[:] = state[2:]
            mujoco.mj_forward(model, display_data)
            renderer.update_scene(display_data)
            frames.append(frame_image(Image.fromarray(renderer.render()), policy, sample, status))
        if terminated or truncated:
            break
    calls_made = calls[0] - first_call
    if calls_made != renders or renders != (step if online else 0):
        raise RuntimeError(f"live vision audit failed: {policy=} {calls_made=} {renders=} {step=}")
    passed = bool(step == MAX_STEPS and not terminated and truncated)
    if demo_path is not None:
        if not passed:
            raise RuntimeError(f"requested 200-step demo did not reach LIMIT: {policy}")
        demo_path.parent.mkdir(parents=True, exist_ok=True)
        frames[0].save(demo_path, save_all=True, append_images=frames[1:], loop=0, optimize=False,
                       duration=[60] * (len(frames) - 1) + [1500])
    return {"policy": policy, "scenario": scenario.key, "kind": scenario.kind, "magnitude": scenario.magnitude,
            "seed": seed, "initial_state": initial, "steps": step, "return": score, "limit_reached": passed,
            "terminated": bool(terminated), "truncated": bool(truncated), "max_abs_x": float(peak[0]),
            "max_abs_theta": float(peak[1]), "shock_applied": impact is not None,
            "dtheta_before_shock": impact[0] if impact else None, "dtheta_after_shock": impact[1] if impact else None,
            "post_shock_max_abs_theta": post_peak, "recovery_seconds": recovered,
            "live_policy_renders": renders, "vision_encoder_calls": calls_made}, trace


def summarize(rows):
    recovered = [r["recovery_seconds"] for r in rows if r["recovery_seconds"] is not None]
    post = [r["post_shock_max_abs_theta"] for r in rows if r["post_shock_max_abs_theta"] is not None]
    return {"episodes": len(rows), "full_episodes": sum(r["limit_reached"] for r in rows),
            "pass_rate": sum(r["limit_reached"] for r in rows) / len(rows),
            "mean_return": float(np.mean([r["return"] for r in rows])), "min_return": min(r["return"] for r in rows),
            "max_abs_x": max(r["max_abs_x"] for r in rows), "max_abs_theta": max(r["max_abs_theta"] for r in rows),
            "shocks_applied": len(post), "recovered": len(recovered), "post_shock_max_abs_theta": max(post, default=None),
            "median_recovery_seconds": float(np.median(recovered)) if recovered else None,
            "max_recovery_seconds": max(recovered, default=None),
            "live_policy_renders": sum(r["live_policy_renders"] for r in rows),
            "vision_encoder_calls": sum(r["vision_encoder_calls"] for r in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=DEVICES)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/robustness")
    parser.add_argument("--gifs-only", action="store_true", help="Record only the three standard demonstrations")
    parser.add_argument("--no-gifs", action="store_true", help="Run the complete stress protocol without recording GIFs")
    parser.add_argument("--resume", action="store_true", help="Resume from per-episode records in the output directory")
    parser.add_argument("--refresh-demos", action="store_true", help="Regenerate standard seed-1000 demos when resuming")
    args = parser.parse_args()
    args.device = cli_device(parser, args.device)
    if args.gifs_only and (args.no_gifs or args.resume):
        parser.error("--gifs-only cannot be combined with --no-gifs or --resume")
    torch.set_num_threads(1)
    output = args.output_dir
    if args.gifs_only:
        for name, filename in DEMO_NAMES.items():
            with ExitStack() as stack, torch.inference_mode():
                env = stack.enter_context(gym.make(ENV_ID, max_episode_steps=MAX_STEPS))
                predict, calls = load_predictor(name, env, stack, args.device)
                renderer = stack.enter_context(make_renderer(env))
                row, _ = run_episode(env, name, Scenario("standard"), 1000, predict, calls, renderer, output / f"{filename}.gif")
                print(f"{name}: {row['steps']} frames; {row['vision_encoder_calls']} live encoder calls", flush=True)
        return
    progress = output / ".phase4_progress.json"
    with gym.make(ENV_ID, max_episode_steps=MAX_STEPS) as env:
        dt = float(env.unwrapped.dt)
    metadata = {"protocol_version": 1, "env_id": ENV_ID, "gymnasium": gym.__version__, "mujoco": mujoco.__version__,
                "torch": str(torch.__version__), "device": args.device, "max_steps": MAX_STEPS,
                "shock_after_step": SHOCK_STEP, "recovery_angle_band": ANGLE_BAND, "recovery_speed_band": SPEED_BAND,
                "recovery_dwell_steps": HOLD_STEPS, "record_gifs": not args.no_gifs,
                "checkpoint_sha256": {name: sha256(CHECKPOINTS[name]) for name in POLICIES if name != "expert"},
                "backbone_sha256": sha256(BUNDLED_CHECKPOINT), "scenarios": {s.key: asdict(s) for s in SCENARIOS}}
    if progress.exists():
        if not args.resume:
            parser.error("phase4 output already exists; use --resume or a new --output-dir")
        saved = json.loads(progress.read_text(encoding="utf-8"))
        if saved["metadata"] != metadata:
            raise ValueError("resume metadata differs from the initialized protocol and checkpoint hashes")
        if args.refresh_demos:
            for name in DEMO_NAMES:
                key = f"{name}/standard/1000"
                saved["episodes"].pop(key, None)
                saved["traces"].pop(key, None)
    else:
        saved = {"metadata": metadata, "episodes": {}, "traces": {}}
    start = perf_counter()
    for name in TRACE_POLICIES + ("state_affine",):
        applicable = [(s, s.seeds) for s in SCENARIOS if (name in TRACE_POLICIES and s.kind == "standard") or
                      (name in POLICIES and s.kind != "standard")]
        if name in ("zero", "legacy_expert"):
            # Context traces only; do not mix these one-seed episodes into the stress comparison.
            applicable.extend((s, (1000,)) for s in SCENARIOS if s.kind == "shock")
        if all(f"{name}/{s.key}/{seed}" in saved["episodes"] for s, seeds in applicable for seed in seeds):
            continue
        with ExitStack() as stack, torch.inference_mode():
            env = stack.enter_context(gym.make(ENV_ID, max_episode_steps=MAX_STEPS))
            predict, calls = load_predictor(name, env, stack, args.device)
            renderer = stack.enter_context(make_renderer(env)) if name in DEMO_NAMES else None
            for scenario, seeds in applicable:
                print(f"{name}: {scenario.key}", flush=True)
                for seed in seeds:
                    key = f"{name}/{scenario.key}/{seed}"
                    if key in saved["episodes"]:
                        continue
                    demo = output / f"{DEMO_NAMES[name]}.gif" if not args.no_gifs and name in DEMO_NAMES and scenario.kind == "standard" else None
                    row, trace = run_episode(env, name, scenario, seed, predict, calls, renderer, demo)
                    saved["episodes"][key] = row
                    if seed == 1000:
                        saved["traces"][key] = {"episode": row, "frames": trace}
                    dump(progress, saved)
                    print(f"  {seed=} steps={row['steps']} return={row['return']:.0f} ({perf_counter()-start:.0f}s)", flush=True)
    rows = [r for r in saved["episodes"].values() if r["kind"] != "standard" and r["policy"] in POLICIES]
    expected = len(POLICIES) * sum(len(s.seeds) for s in SCENARIOS if s.kind != "standard")
    if len(rows) != expected:
        raise RuntimeError(f"incomplete stress test: {len(rows)}/{expected}")
    summary = {s.key: {name: summarize([r for r in rows if r["scenario"] == s.key and r["policy"] == name])
                       for name in POLICIES} for s in SCENARIOS if s.kind != "standard"}
    dump(output / "robustness.json", {**metadata, "motion_dt": dt, "summary": summary, "episodes": rows})
    with (output / "robustness.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    dump(output / "trajectories_seed1000.json", {**metadata, "seed": 1000, "traces": saved["traces"]})


if __name__ == "__main__":
    main()
