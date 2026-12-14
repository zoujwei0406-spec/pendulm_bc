"""Split the recorded samples by entire trajectory, not individual frames."""

import json
import random
from pathlib import Path


def read_manifest(path):
    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def episode_split(records, val_ratio=0.1, seed=42):
    if not 0 <= val_ratio < 1:
        raise ValueError("validation ratio must be in [0, 1)")
    groups = []
    for record in records:
        episode = record.get("episode")
        if episode is None:
            stem = Path(record["image"]).stem
            episode, sep, _ = stem.partition("_step_")
            if not sep:
                raise ValueError("each sample needs episode or an episode_*_step_* filename")
        groups.append(str(episode))
    episodes = sorted(set(groups))
    if not episodes or (val_ratio and len(episodes) < 2):
        raise ValueError("a nonempty training set and at least two episodes for validation are required")
    random.Random(seed).shuffle(episodes)
    val_count = min(len(episodes) - 1, max(1, round(len(episodes) * val_ratio))) if val_ratio else 0
    val_episodes = set(episodes[:val_count])
    train, val = [], []
    for index, episode in enumerate(groups):
        (val if episode in val_episodes else train).append(index)
    return train, val, {"train": sorted(set(episodes) - val_episodes), "val": sorted(val_episodes)}
