"""Validate all delivered Phase 4 data, group pairings, and media sizes."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from eval_phase4 import DEMO_NAMES, POLICIES, SCENARIOS, TRACE_POLICIES, summarize


def check(output):
    result = json.loads((output / "robustness.json").read_text(encoding="utf-8"))
    traces = json.loads((output / "trajectories_seed1000.json").read_text(encoding="utf-8"))["traces"]
    episodes = result["episodes"]
    with (output / "robustness.csv").open(encoding="utf-8", newline="") as src:
        csv_rows = list(csv.DictReader(src))
    assert len(episodes) == len(csv_rows) == 350
    assert [(r["policy"],r["scenario"],str(r["seed"])) for r in episodes] == [
        (r["policy"],r["scenario"],r["seed"]) for r in csv_rows
    ]
    groups = defaultdict(list)
    for row in episodes:
        groups[row["scenario"],row["policy"]].append(row)
        expected_calls = row["steps"] if row["policy"] == "blip_vla" else 0
        assert row["live_policy_renders"] == row["vision_encoder_calls"] == expected_calls
        assert row["limit_reached"] == (row["steps"] == 200 and not row["terminated"] and row["truncated"])
        assert np.isfinite([row["max_abs_x"],row["max_abs_theta"],row["return"]]).all()
        if row["kind"] == "angle":
            assert row["initial_state"][1] == row["magnitude"] * (1 if row["seed"] % 2 == 0 else -1)
        if row["shock_applied"]:
            assert abs(row["dtheta_after_shock"]-row["dtheta_before_shock"]-row["magnitude"]) < 1e-14
    assert len(groups) == 35
    for scenario in SCENARIOS[1:]:
        initial_states = []
        for policy in POLICIES:
            rows = groups[scenario.key,policy]
            assert [r["seed"] for r in rows] == list(scenario.seeds)
            assert summarize(rows) == result["summary"][scenario.key][policy]
            initial_states.append([r["initial_state"] for r in rows])
        assert all(states == initial_states[0] for states in initial_states)
    for name in TRACE_POLICIES:
        standard = traces[f"{name}/standard/1000"]
        assert len(standard["frames"]) == standard["episode"]["steps"]+1
        for scenario in (s for s in SCENARIOS if s.kind == "shock"):
            case = traces[f"{name}/{scenario.key}/1000"]
            count = min(51,len(case["frames"]),len(standard["frames"]))
            assert case["frames"][:count] == standard["frames"][:count]
    for name, filename in DEMO_NAMES.items():
        path = output / f"{filename}.gif"
        with Image.open(path) as image:
            assert image.size == (640, 490) and image.n_frames == 200
            for n in range(200):
                image.seek(n)
                image.load()
            assert image.info["duration"] == 1500
        assert traces[f"{name}/standard/1000"]["episode"]["limit_reached"]
    files = list((output / "figures").glob("fig[1-4]_*.png"))
    assert len(files) == 4
    for path in files:
        with Image.open(path) as image:
            image.load()
            assert image.width >= 1400
    return sum(r["vision_encoder_calls"] for r in episodes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    print(f"Verified 350 paired episodes, {check(args.results)} live vision calls, trajectory alignment, four PNGs and three 200-frame GIFs.")
