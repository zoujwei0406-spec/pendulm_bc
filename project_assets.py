"""Published v2 asset paths. All paths resolve relative to this project."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "mujoco_data/manifest.jsonl"
MODELS = ("state_affine", "state_mlp_default", "state_mlp_tuned", "blip_vla", "blip_no_image")
CHECKPOINTS = {name: ROOT / "checkpoints" / name / "best.pt" for name in MODELS}
DEMO_NAMES = {"expert": "expert_demo", "state_mlp_tuned": "state_demo", "blip_vla": "blip_demo"}
INVENTORY_DIRS = ("mujoco_data", "checkpoints", "results", "vla-checkpoint/processor")
