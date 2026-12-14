"""Reproduce the course experiments from an isolated copy of the folder."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from course_data import episode_split, read_manifest

ROOT = Path(__file__).resolve().parent
CHECKPOINT = "vla-checkpoint/vla_policy.pt"


def verify_inputs(*, state_only=False):
    data = ROOT / "mujoco_data"
    rows = read_manifest(data / "manifest.jsonl")
    train, val, split = episode_split(rows, seed=42)
    if (len(rows), len(train), len(val), len(split["train"]), len(split["val"])) != (3228, 2944, 284, 18, 2):
        raise ValueError("bundled dataset is not the 20-trajectory report dataset")
    for row in rows:
        image = (data / row["image"]).resolve()
        if not image.is_relative_to(data) or not image.is_file():
            raise ValueError(f"missing bundled image or path outside dataset: {image}")
    required = ["results/comparison.json"]
    if not state_only:
        required.extend(("vla-checkpoint/processor/processor_config.json",
                         "vla-checkpoint/processor/tokenizer.json", "vla-checkpoint/processor/tokenizer_config.json",
                         "blip_base_config.json"))
    for path in required:
        if not (ROOT / path).is_file():
            raise FileNotFoundError(ROOT / path)
    if state_only:
        return

    checkpoint = ROOT / CHECKPOINT
    if not checkpoint.is_file():
        raise FileNotFoundError(f"{CHECKPOINT} is missing. Download the Release asset as described in README.md, "
                                "or run with --state-only to skip BLIP.")
    expected, filename = (ROOT / "vla-checkpoint" / "SHA256SUMS").read_text(encoding="ascii").split()
    if filename != CHECKPOINT:
        raise ValueError(f"unexpected file in SHA256SUMS: {filename}")
    with checkpoint.open("rb") as stream:
        if stream.read(64).startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError(f"{CHECKPOINT} is a Git LFS pointer. Run git lfs pull or download the Release asset.")
        stream.seek(0)
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {CHECKPOINT}. Expected {expected}, got {actual}. "
                         "Download the report checkpoint again.")


def compare_collection(regenerated):
    original = ROOT / "mujoco_data"
    before = read_manifest(original / "manifest.jsonl")
    after = read_manifest(regenerated / "manifest.jsonl")
    matched = sum(all(new.get(key) == value for key, value in old.items()) for old, new in zip(before, after))
    by_name = {row["image"]: row for row in after}
    image_matches = sum(
        image in by_name and (original / image).read_bytes() == (regenerated / image).read_bytes()
        for image in (row["image"] for row in before)
    )
    print(f"Recollected {len(after)} samples. Identical original records: {matched}/{len(before)}; "
          f"byte-identical images: {image_matches}/{len(before)}.", flush=True)


def compare_with_report(output, policies):
    report = json.loads((ROOT / "results/comparison.json").read_text(encoding="utf-8"))
    actual = json.loads(output.read_text(encoding="utf-8"))
    actual_rows = {(r["policy"], r["seed"]): r for r in actual["episodes"]}
    keys = ("steps", "return", "limit_reached", "terminated")
    expected = [r for r in report["episodes"] if r["policy"] in policies]
    matched = sum(
        all(actual_rows[(r["policy"], r["seed"])][k] == r[k] for k in keys)
        for r in expected
    )
    print(f"Per-episode matches against the report: {matched}/{len(expected)}", flush=True)
    if matched != len(expected):
        print("Review the new CSV: differences may occur across platforms or dependency versions.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(ROOT / "runs" / "reproduced"))
    parser.add_argument("--state-only", action="store_true", help="Skip BLIP and all OpenGL rendering")
    parser.add_argument("--check-only", action="store_true", help="Verify bundled data and checkpoint without training or simulation")
    parser.add_argument("--gifs", action="store_true", help="Also regenerate the demonstrations")
    parser.add_argument("--collect", action="store_true", help="Also regenerate 20 demonstrations in a separate directory")
    parser.add_argument("--train-blip", action="store_true", help="Also train a new BLIP policy for one epoch, separately from the report")
    args = parser.parse_args()
    if (args.state_only or args.check_only) and (args.gifs or args.collect or args.train_blip):
        parser.error("--state-only and --check-only cannot combine with --gifs, --collect or --train-blip")
    try:
        verify_inputs(state_only=args.state_only)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Input verification failed: {exc}\n")
    if args.check_only:
        print("Verified 3,228 samples; BLIP skipped." if args.state_only else
              "Verified 3,228 samples and the BLIP checkpoint SHA-256.")
        return
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_HOME": str(output / "hf-empty"), "PYTHONNOUSERSITE": "1"}
    # Avoid external module and model-cache paths overriding the folder's inputs.
    for name in ("PYTHONPATH", "HF_HUB_CACHE", "TRANSFORMERS_CACHE"):
        env.pop(name, None)

    def run(script, *options):
        subprocess.run([sys.executable, "-B", str(ROOT / script), *map(str, options)],
                       cwd=output, env=env, check=True)

    if args.collect:
        run("mujoco_vla_test.py", "collect", "--output-dir", "data_regenerated",
            "--seed", 42, "--episodes", 20, "--max-steps", 200)
        compare_collection(output / "data_regenerated")

    state_checkpoint = output / "state" / "best.pt"
    run("train_state.py", "--epochs", 40, "--seed", 42, "--output-dir", "state")
    policies = ["zero", "expert", "state"] if args.state_only else ["zero", "expert", "state", "blip"]
    run("mujoco_vla_test.py", "compare", "--policies", *policies, "--device", "cpu",
        "--seed", 1000, "--episodes", 10, "--max-steps", 200, "--state-checkpoint", state_checkpoint,
        "--output", "comparison.json")
    compare_with_report(output / "comparison.json", policies)

    if args.gifs:
        for policy in ("state", "blip"):
            run("mujoco_vla_test.py", "eval", "--policy", policy, "--device", "cpu", "--seed", 1000,
                "--state-checkpoint", state_checkpoint, "--gif", f"{policy}_demo.gif")
    if args.train_blip:
        run("VLA_train.py", "--epochs", 1, "--batch-size", 4, "--seed", 42, "--output-dir", "blip_new")
        run("mujoco_vla_test.py", "eval", "--policy", "blip", "--device", "cpu",
            "--checkpoint", "blip_new/best/vla_policy.pt", "--output", "blip_new_eval.json")
    print(f"Reproduction outputs: {output}")


if __name__ == "__main__":
    main()
