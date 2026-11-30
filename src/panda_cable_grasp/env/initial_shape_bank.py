"""Read planar initial-shape snapshots from the accepted shape-bank assets."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class InitialShapeBank:
    positions_xy: np.ndarray
    seeds: np.ndarray
    valid_steps: np.ndarray
    source_center_x: float
    _entries: dict[int, int]

    @classmethod
    def load(cls, path: Path, *, node_count: int, length_scale: float) -> "InitialShapeBank":
        # Existing assets contain a time axis. Only the selected starting
        # snapshot is reconstructed, regardless of the episode control period.
        with np.load(path, allow_pickle=False) as archive:
            version = int(archive["format_version"])
            if version not in {1, 2}:
                raise ValueError(f"Unsupported initial shape bank format {version}: {path}")
            meta = json.loads(str(archive["meta_json"]))
            positions = archive["positions_xy"]
            seeds = np.asarray(archive["seeds"], dtype=np.int64)
            valid = np.asarray(archive["valid_steps"], dtype=np.int64)
            if version == 2 and (not np.all(archive["node_counts"] == node_count)
                                 or not np.allclose(archive["length_scales"], length_scale)):
                raise ValueError(f"Incompatible initial shape bank topology: {path}")
        if (positions.ndim != 4 or positions.shape[2:] != (node_count, 2)
                or seeds.ndim != 1 or len(seeds) == 0 or len(seeds) != len(positions)
                or valid.shape != seeds.shape or np.any(valid < 1)
                or np.any(valid > positions.shape[1])):
            raise ValueError(f"Incompatible initial shape bank arrays: {path}")
        source_scale = meta.get("source_env_overrides", {}).get("cable_length_scale", 1.)
        if meta.get("cable_discretization") != "spacing_020_v1" or not np.isclose(source_scale, length_scale):
            raise ValueError(f"Incompatible initial shape bank discretization: {path}")
        center = float(meta.get("source_initial_cable_center_x", .62))
        return cls(positions, seeds, valid, center, {int(seed): i for i, seed in enumerate(seeds)})

    @property
    def entry_count(self) -> int:
        return len(self.seeds)

    def index_for_seed(self, seed: int | None) -> int | None:
        return self._entries.get(seed)
