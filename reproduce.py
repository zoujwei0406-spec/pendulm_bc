"""Verify and reproduce the published v2 pendulum experiments."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from course_data import episode_split, read_manifest
from project_assets import CHECKPOINTS, MANIFEST, ROOT

BLIP = "vla-checkpoint/vla_policy.pt"
STATE_POLICIES = ("zero", "expert", "state_affine", "state_mlp_tuned")
VISION_POLICIES = ("blip_vla", "blip_no_image", "blip_vla_zero_img_test")


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_inputs(*, state_only):
    assets = read(ROOT / "ASSETS.json")
    if assets.get("version") != 2:
        raise ValueError("expected a v2 asset inventory")
    for filename, digest in assets["files"].items():
        if sha256(ROOT / filename) != digest:
            raise ValueError(f"published asset checksum mismatch: {filename}")
    rows = read_manifest(MANIFEST)
    train, val, split = episode_split(rows, 0.2, 42)
    if (len(rows), len(train), len(val), len(split["train"]), len(split["val"])) != (5000, 4000, 1000, 20, 5):
        raise ValueError("unexpected LQR dataset or trajectory split")
    pngs = {f"mujoco_data/{r['image']}" for r in rows}
    if len(pngs) != 5000 or pngs != {f for f in assets["files"] if f.startswith("mujoco_data/images/")}:
        raise ValueError("manifest images do not match the registered PNGs")
    if len(list(MANIFEST.parent.glob("images/*.png"))) != len(pngs):
        raise ValueError("unexpected PNG count on disk")
    for path in CHECKPOINTS.values():
        log = path.parent / "training.json"
        if any(p.relative_to(ROOT).as_posix() not in assets["files"] for p in (path, log)):
            raise ValueError(f"checkpoint missing from integrity inventory: {path.name}")
        training = read(log)
        info = training.get("config", training)
        if info["manifest_sha256"] != assets["files"]["mujoco_data/manifest.jsonl"] or info["split"] != split:
            raise ValueError(f"training provenance mismatch: {path.parent.name}")
    if len(read(ROOT / "results/comparison.json")["episodes"]) != 350:
        raise ValueError("published comparison does not contain 350 rounds")
    if not state_only:
        checkpoint = ROOT / BLIP
        if not checkpoint.is_file():
            raise FileNotFoundError(f"{BLIP} missing: obtain the original Release asset or select --state-only")
        expected, filename = (ROOT / "vla-checkpoint/SHA256SUMS").read_text(encoding="ascii").split()
        if filename != BLIP or sha256(checkpoint) != expected:
            raise ValueError("BLIP checkpoint SHA-256 mismatch; download the original attachment again")
    print(f"Verified 5,000 samples, 20/5 split, 5 checkpoints and {len(assets['files'])} asset checksums; "
          f"BLIP {'skipped' if state_only else 'SHA-256 verified'}.", flush=True)


def compare_with_reference(reference, actual):
    keys = ("steps", "return", "limit_reached", "terminated")
    rows = {(row["policy"], row["seed"]): row for row in reference["episodes"]}
    count = sum(all(row[k] == rows[row["policy"], row["seed"]][k] for k in keys) for row in actual["episodes"])
    return count, len(actual["episodes"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/reproduced_v2")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--state-only", action="store_true")
    parser.add_argument("--episodes", type=int, choices=range(1, 51), metavar="1–50", default=50)
    parser.add_argument("--device", choices=("mps", "cpu"), help="Auto-select MPS when available, otherwise CPU")
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--gifs", action="store_true")
    parser.add_argument("--figures", action="store_true")
    parser.add_argument("--font", type=Path, help="CJK TTF/TTC path for --figures")
    parser.add_argument("--robustness", action="store_true")
    parser.add_argument("--train-blip", action="store_true")
    args = parser.parse_args()
    graphical = args.collect or args.gifs or args.robustness or args.train_blip
    if (args.state_only and graphical) or (args.check_only and (graphical or args.figures)):
        parser.error("headless checks/training cannot combine with those extra operations")
    try:
        verify_inputs(state_only=args.state_only)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Input verification failed: {exc}\n")
    if args.check_only:
        return 0

    import torch

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    if not args.state_only and device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable; choose --device cpu")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_HOME": str(output / "hf-empty"), "PYTHONNOUSERSITE": "1",
           "PYTORCH_ENABLE_MPS_FALLBACK": "0", "PYTHONDONTWRITEBYTECODE": "1"}
    for key in ("PYTHONPATH", "HF_HUB_CACHE", "TRANSFORMERS_CACHE"):
        env.pop(key, None)

    def run(script, *options, accepted=(0,)):
        process = subprocess.run([sys.executable, "-B", str(ROOT / script), *map(str, options)], cwd=ROOT, env=env)
        if process.returncode not in accepted:
            process.check_returncode()

    if args.collect:
        dataset = output / "lqr_dataset"
        run("mujoco_vla_test.py", "collect", "--output-dir", dataset, "--seed", 42, "--episodes", 25,
            "--max-steps", 200, "--expert-controller", "lqr", "--require-full-episodes")
        run("verify_lqr_dataset.py", "--dataset", dataset, "--output", output / "dataset_audit.json")

    common = ("--manifest", MANIFEST, "--val-ratio", ".2", "--seed", 42)
    affine, tuned = output / "state_affine", output / "state_mlp_tuned"
    run("train_state.py", *common, "--output-dir", affine, "--architecture", "affine", "--epochs", 80)
    run("train_state.py", *common, "--output-dir", tuned, "--epochs", 120, "--normalize-action", "--cosine", "--weight-decay", ".00001")
    current = output / "comparison.json"
    policies = STATE_POLICIES + (() if args.state_only else VISION_POLICIES)
    run("eval_phase3.py", "--policies", *policies, "--episodes", args.episodes, "--device", device,
        "--affine", affine / "best.pt", "--mlp", tuned / "best.pt", "--output", current, accepted=(0, 1))
    report = read(current)
    if len(report["episodes"]) != len(policies) * args.episodes:
        raise RuntimeError("evaluation output is incomplete")
    matched, total = compare_with_reference(read(ROOT / "results/comparison.json"), report)
    print(f"Per-episode matches against v2: {matched}/{total} (timing and floating-point peaks excluded)", flush=True)
    if args.robustness:
        run("eval_phase4.py", "--device", device, "--output-dir", output, *(() if args.gifs else ("--no-gifs",)))
    elif args.gifs:
        run("eval_phase4.py", "--device", device, "--output-dir", output, "--gifs-only")
    if args.figures:
        results = output if args.robustness else ROOT / "results"
        run("plot_phase4.py", "--results", results, "--output-dir", output / "figures",
            *(("--font", args.font.resolve()) if args.font else ()))
    if args.train_blip:
        cache = output / "blip_cache.pt"
        run("cache_blip.py", "--manifest", MANIFEST, "--output", cache, "--device", device, "--batch-size", 16)
        for name in ("blip_vla", "blip_no_image"):
            run("VLA_train.py", *common, "--feature-cache", cache, "--output-dir", output / name, "--device", "cpu",
                "--epochs", 100, "--fusion-dim", 32, "--batch-size", 128, "--learning-rate", ".001",
                "--weight-decay", ".00001", "--early-weight", 5, "--augmentation-std", ".75",
                *(("--ablate-image",) if name == "blip_no_image" else ()))
        run("eval_phase3.py", "--policies", *VISION_POLICIES, "--episodes", args.episodes, "--device", device,
            "--vla", output / "blip_vla/best.pt", "--no-image", output / "blip_no_image/best.pt",
            "--output", output / "comparison_retrained_blip.json", accepted=(0, 1))
    print(f"Outputs: {output}")
    return int(matched != total)


if __name__ == "__main__":
    raise SystemExit(main())
