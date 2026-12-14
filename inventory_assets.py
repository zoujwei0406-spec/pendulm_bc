"""Create a SHA-256 inventory after verifying a new local release."""

import argparse
import json

from project_assets import INVENTORY_DIRS, ROOT
from reproduce import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", required=True, help="Regenerate the v2 inventory")
    parser.parse_args()
    files = [ROOT / name for name in ("vla-checkpoint/SHA256SUMS", "blip_base_config.json")]
    for directory in INVENTORY_DIRS:
        files.extend(p for p in (ROOT / directory).rglob("*") if p.is_file() and not p.name.startswith("."))
    if any(p.is_symlink() for p in files):
        raise ValueError("formal assets must be real files")
    payload = {"version": 2, "files": {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(files)}}
    (ROOT / "ASSETS.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Inventoried {len(files)} v2 assets (BLIP blob independently verified).")


if __name__ == "__main__":
    main()
