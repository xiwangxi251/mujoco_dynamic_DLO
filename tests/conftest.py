"""Local fixture for the starting shapes used by the core registry."""

import json

import numpy as np
import pytest

from panda_cable_grasp.env.environment import CableGraspEnv
from panda_cable_grasp.env.factory import build_env_config
from panda_cable_grasp.env.initial_shape_bank import shape_physics_key, settle_planar_shape
from panda_cable_grasp.scenarios.registry import SHAPE_BANK_NAME, get_scenario


@pytest.fixture(autouse=True, scope="session")
def core_shape_bank(tmp_path_factory):
    output = tmp_path_factory.mktemp("benchmark-assets")
    folder = output / "motion_banks"
    folder.mkdir()
    seeds = np.unique(np.r_[np.arange(512), np.arange(20260804, 20261104)])
    x = .35 + .02 * np.arange(40)
    curve = np.column_stack((x, .05 * np.sin(9. * x)))
    scene = get_scenario("cable_static_v1")
    config = build_env_config(scene, seed=int(seeds[0]))
    model = CableGraspEnv._load_model(config, cable_only=True)
    poses = settle_planar_shape(model, curve)
    np.savez(
        folder / f"{SHAPE_BANK_NAME}.npz",
        format_version=1,
        meta_json=json.dumps({"cable_discretization": "spacing_020_v1"}),
        seeds=seeds,
        positions_xy=np.broadcast_to(curve, (len(seeds), 3, 40, 2)),
        valid_steps=np.full(len(seeds), 3),
        cable_qpos=np.broadcast_to(poses, (len(seeds), *poses.shape)),
        cable_qpos_snapshot_steps=np.array([
            int(np.random.default_rng(int(seed) ^ 0x5A9E17)
                .uniform(*config.initial_shape_time_range) * 3)
            for seed in seeds
        ]),
        cable_qpos_physics_key=shape_physics_key(config),
    )
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("PANDA_CABLE_OUTPUT_ROOT", str(output))
        yield folder
