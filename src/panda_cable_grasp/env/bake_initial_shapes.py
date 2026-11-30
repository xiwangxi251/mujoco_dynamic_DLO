"""Bake immutable shape-bank assets for zero-step benchmark resets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..scenarios.registry import get_scenario
from .environment import CableGraspEnv
from .factory import build_env_config
from .initial_shape_bank import InitialShapeBank, load_or_settle_shape, shape_cache_path, shape_physics_key

import numpy as np


_bake_model = None


def _init_worker(config) -> None:
    global _bake_model
    _bake_model = CableGraspEnv._load_model(config, cable_only=True)


def _bake_entry(path: Path, positions: np.ndarray) -> np.ndarray:
    return load_or_settle_shape(path, positions, lambda: _bake_model)


def bake(source: Path, output: Path, *, workers: int = 1) -> None:
    if output.exists() or output.resolve() == source.resolve():
        raise FileExistsError(output)
    config = build_env_config(get_scenario("cable_static_v1"), seed=0)
    model = CableGraspEnv._load_model(config, cable_only=True)
    node_count = (model.nq - 7) // 4 + 1
    bank = InitialShapeBank.load(source, node_count=node_count, length_scale=config.cable_length_scale)
    physics_key = shape_physics_key(config)
    time_range = config.initial_shape_time_range
    snapshots = [bank.snapshot_step(entry, time_range) for entry in range(bank.entry_count)]
    positions = [bank.positions_xy[entry, step] for entry, step in enumerate(snapshots)]
    paths = [shape_cache_path(bank.sha256, physics_key, entry, step)
             for entry, step in enumerate(snapshots)]
    if workers == 1:
        poses = [load_or_settle_shape(path, shape, lambda: model)
                 for path, shape in zip(paths, positions, strict=True)]
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(config,)) as pool:
            poses = []
            for pose in pool.map(_bake_entry, paths, positions):
                poses.append(pose)
                if len(poses) % 10 == 0 or len(poses) == len(positions):
                    print(f"settled {len(poses)}/{len(positions)}", flush=True)
    with np.load(source, allow_pickle=False) as archive:
        arrays = dict(archive)
    arrays.update(cable_qpos=np.asarray(poses), cable_qpos_snapshot_steps=np.asarray(snapshots),
                  cable_qpos_physics_key=np.asarray(physics_key))
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        np.savez_compressed(stream, **arrays)
    try:
        temporary.rename(output)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    bake(args.source, args.output, workers=args.workers)


if __name__ == "__main__":
    main()
