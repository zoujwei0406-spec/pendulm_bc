"""Check the Phase 2 LQR dataset and replay its recorded state/action pairs headlessly."""

import argparse
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image

from course_data import read_manifest
from mujoco_vla_test import ENV_ID, get_state

EPISODES, STEPS, FIRST_SEED = 25, 200, 42


def verify(dataset):
    dataset = dataset.resolve()
    manifest = dataset / "manifest.jsonl"
    rows = read_manifest(manifest)
    collection = json.loads((dataset / "collection.json").read_text(encoding="utf-8"))
    expected = {"env_id": ENV_ID, "expert_controller": "lqr", "seed": FIRST_SEED, "max_steps": STEPS,
                "samples": EPISODES * STEPS, "full_episodes": EPISODES}
    if any(collection[key] != value for key, value in expected.items()):
        raise ValueError("unexpected collection configuration or incomplete collection")
    if len(rows) != EPISODES * STEPS or len(collection["episodes"]) != EPISODES:
        raise ValueError("unexpected number of records or episodes")

    images = set()
    with gym.make(ENV_ID, max_episode_steps=STEPS) as env:
        for episode, log in enumerate(collection["episodes"]):
            seed = FIRST_SEED + episode
            expected_log = {"episode": episode, "seed": seed, "steps": STEPS, "return": float(STEPS),
                            "terminated": False, "truncated": True}
            if log != expected_log:
                raise ValueError(f"incomplete episode in collection log: {log}")
            env.reset(seed=seed)
            for step in range(STEPS):
                row = rows[episode * STEPS + step]
                expected_image = f"images/episode_{episode:04d}_step_{step:04d}.png"
                if row["episode"] != episode or row["seed"] != seed or row["image"] != expected_image:
                    raise ValueError(f"unexpected record at episode={episode}, step={step}")
                image = (dataset / row["image"]).resolve()
                if not image.is_relative_to(dataset) or image in images:
                    raise ValueError(f"duplicate or external image path: {image}")
                with Image.open(image) as frame:
                    frame.load()  # Decode the pixels, not just the PNG header.
                    if frame.format != "PNG" or frame.mode != "RGB" or min(frame.size) < 1:
                        raise ValueError(f"invalid RGB PNG: {image}")
                images.add(image)

                state = np.asarray(row["state"], dtype=np.float32)
                action = np.asarray(row["action"], dtype=env.action_space.dtype)
                if state.shape != (4,) or not np.isfinite(state).all() or action.shape != (1, 1):
                    raise ValueError(f"invalid state or action shape/value at episode={episode}, step={step}")
                if not np.isfinite(action).all() or not env.action_space.contains(action[0]):
                    raise ValueError(f"invalid action at episode={episode}, step={step}")
                np.testing.assert_allclose(state, get_state(env), rtol=0, atol=1e-7)
                _, reward, terminated, truncated, _ = env.step(action[0])
                if terminated or truncated != (step == STEPS - 1) or reward != 1.0:
                    raise ValueError(f"unexpected replay outcome: episode={episode}, step={step}")
    if len(list((dataset / "images").glob("*.png"))) != len(images):
        raise ValueError("unreferenced PNGs found")
    with manifest.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    return {**expected, "episodes_checked": EPISODES, "readable_unique_pngs": len(images),
            "finite_state_action_records": len(rows), "replay_passed_episodes": EPISODES,
            "collection_seeds": list(range(FIRST_SEED, FIRST_SEED + EPISODES)), "manifest_sha256": digest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("mujoco_data"))
    parser.add_argument("--output", type=Path, default=Path("runs/dataset_audit.json"))
    args = parser.parse_args()
    result = verify(args.dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {result['episodes_checked']} full trajectories and {result['samples']} readable PNGs with finite labels.")
    print(f"Independent state/action replay passed; audit: {args.output}")


if __name__ == "__main__":
    main()
