"""Discover accepted demonstration trajectories from a collector manifest."""
from __future__ import annotations

import json
from pathlib import Path


def accepted_trajectories(root: Path) -> list[Path] | None:
    manifest = Path(root) / "manifest.json"
    if not manifest.is_file():
        return None
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if data.get("schema") != "benchmark_v2_demo_v1":
        return None
    result = []
    for episode in data.get("episodes", []):
        if not episode.get("success"):
            continue
        directory = Path(episode["directory"])
        if not directory.is_absolute():
            directory = Path(root) / directory
        result.append((directory / f"episode_{int(episode['seed'])}.npz").resolve())
    return result
