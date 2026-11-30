"""Load initial shape banks and reuse robot-independent settled cable poses."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import mujoco
import numpy as np

from ..paths import output_path


SETTLE_STEPS = (1250, 7500)


@dataclass(frozen=True)
class InitialShapeBank:
    positions_xy: np.ndarray
    seeds: np.ndarray
    valid_steps: np.ndarray
    source_center_x: float
    _entries: dict[int, int]
    sha256: str
    baked_qpos: np.ndarray | None
    baked_snapshot_steps: np.ndarray | None
    baked_physics_key: str | None

    @classmethod
    def load(cls, path: Path, *, node_count: int, length_scale: float) -> "InitialShapeBank":
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
            source.seek(0)
            with np.load(source, allow_pickle=False) as archive:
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
                baked = archive["cable_qpos"] if "cable_qpos" in archive else None
                snapshots = archive["cable_qpos_snapshot_steps"] if baked is not None else None
                physics = str(archive["cable_qpos_physics_key"]) if baked is not None else None
        if (positions.ndim != 4 or positions.shape[2:] != (node_count, 2)
                or seeds.ndim != 1 or len(seeds) == 0 or len(seeds) != len(positions)
                or valid.shape != seeds.shape or np.any(valid < 1)
                or np.any(valid > positions.shape[1])):
            raise ValueError(f"Incompatible initial shape bank arrays: {path}")
        if baked is not None and (
                baked.shape != (len(seeds), len(SETTLE_STEPS), 7 + 4 * (node_count - 1))
                or snapshots.shape != seeds.shape or not np.isfinite(baked).all()
                or np.any(snapshots < 0) or np.any(snapshots >= valid)):
            raise ValueError(f"Invalid settled cable poses: {path}")
        overrides = meta.get("source_env_overrides", {})
        source_scale = overrides.get("cable_length_scale", 1.)
        # The original training bank stored source geometry in its override
        # section, while the held-out bank also repeated it at the top level.
        layout = meta.get("cable_discretization", overrides.get("cable_discretization"))
        if layout != "spacing_020_v1" or not np.isclose(source_scale, length_scale):
            raise ValueError(f"Incompatible initial shape bank discretization: {path}")
        center_key = "source_initial_cable_center_x"
        center = float(meta.get(center_key, overrides.get(center_key.removeprefix("source_"), .62)))
        return cls(positions, seeds, valid, center, {int(seed): i for i, seed in enumerate(seeds)},
                   digest.hexdigest(), baked, snapshots, physics)

    @property
    def entry_count(self) -> int:
        return len(self.seeds)

    def index_for_seed(self, seed: int | None) -> int | None:
        return self._entries.get(seed)

    def snapshot_step(self, entry: int, time_range: tuple[float, float]) -> int:
        # For the original paired seeds this reproduces their old snapshot draw.
        rng = np.random.default_rng(int(self.seeds[entry]) ^ 0x5A9E17)
        valid = int(self.valid_steps[entry])
        return min(int(rng.uniform(*time_range) * valid), valid - 1)


def shape_physics_key(config) -> str:
    """Identify the independent cable solver and its physical parameters."""
    from .environment import XML_PATH

    identity = (mujoco.__version__, SETTLE_STEPS, config.cable_length_scale,
                config.cable_density_scale, config.cable_stiffness_scale,
                config.cable_damping_scale, config.cable_friction_scale, config.table_half_size)
    digest = hashlib.sha256(XML_PATH.read_bytes())
    digest.update(repr(identity).encode("ascii"))
    return digest.hexdigest()


def settle_planar_shape(model: mujoco.MjModel, positions: np.ndarray) -> np.ndarray:
    """Settle on a level table in a separate, robot-free physics state."""
    data = mujoco.MjData(model)
    tangent = np.arctan2(*np.diff(positions, axis=0).T[::-1])
    angles = np.r_[tangent[0], np.diff(tangent), 0.]
    quaternions = data.qpos[3:].reshape(-1, 4)
    quaternions[:] = 0.
    quaternions[:, 0] = np.cos(angles / 2.)
    quaternions[:, 3] = np.sin(angles / 2.)
    mujoco.mj_kinematics(model, data)
    body_ids = [i for i in range(model.nbody) if model.body(i).name.startswith("cableB")]
    table_center = data.geom_xpos[model.geom("table").id, :2]
    center = np.average(data.xpos[body_ids, :2], axis=0, weights=model.body_mass[body_ids])
    data.qpos[:2] += table_center - center
    result = []
    previous = 0
    for steps in SETTLE_STEPS:
        mujoco.mj_step(model, data, nstep=steps - previous)
        result.append(data.qpos.copy())
        previous = steps
    return np.asarray(result)


def settled_shape(bank, entry, time_range, physics_key, static, make_model) -> np.ndarray:
    snapshot = bank.snapshot_step(entry, time_range)
    slot = int(static)
    if (bank.baked_qpos is not None and bank.baked_physics_key == physics_key
            and bank.baked_snapshot_steps[entry] == snapshot):
        return bank.baked_qpos[entry, slot]

    path = shape_cache_path(bank.sha256, physics_key, entry, snapshot)
    return load_or_settle_shape(path, bank.positions_xy[entry, snapshot], make_model)[slot]


def shape_cache_path(bank_sha256: str, physics_key: str, entry: int, snapshot: int) -> Path:
    return output_path("initial_shape_cache", bank_sha256, physics_key, f"{entry}-{snapshot}.npy")


def load_or_settle_shape(path: Path, positions: np.ndarray, make_model) -> np.ndarray:
    try:
        return np.load(path, allow_pickle=False)
    except FileNotFoundError:
        values = settle_planar_shape(make_model(), positions)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            np.save(stream, values)
        try:
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return values
