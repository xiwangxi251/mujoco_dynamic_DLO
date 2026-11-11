"""Period-2 torque, scenario selection, and paired-reset contracts."""

import numpy as np

from panda_cable_grasp.env.environment import CableGraspEnv, EnvConfig
from panda_cable_grasp.env.sector_placement import STATIC_SECTOR, centerline_centroid
from panda_cable_grasp.env.two_wave_drive import body_torques_z
from panda_cable_grasp.scenarios.registry import SCENARIO_FAMILIES, ScenarioConfig, get_scenario


SHAPE = "cable_two_wave_period2_v1"
COMBINED = "cable_two_wave_period2_combined_v1"


def test_torques_match_reference_drive():
    s = np.linspace(0., 1., 40)
    midpoint = (s[:-1] + s[1:]) / 2
    phases = np.random.default_rng(991000).uniform(0., 2 * np.pi, 2)
    for time in (0., .82, 1.40, 15.):
        joint = .0187 * (
            np.sin(2 * np.pi * (midpoint - .25 * time) + phases[0])
            + np.sin(2 * np.pi * (2 * midpoint + .375 * time) + phases[1])
        )
        expected = np.r_[0., joint] - np.r_[joint, 0.]
        actual = body_torques_z(midpoint, time, phases)
        np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-15)
        np.testing.assert_allclose(actual.sum(), 0., rtol=0., atol=1e-15)


def test_scenes_are_standalone_and_serializable():
    for name in (SHAPE, COMBINED):
        scenario = get_scenario(name)
        assert ScenarioConfig.from_dict(scenario.asdict()) == scenario
        assert all(name not in members for members in SCENARIO_FAMILIES.values())


def test_paired_reset_and_combined_forces():
    envs = [
        CableGraspEnv(EnvConfig(robot="nero", **get_scenario(name).to_env_overrides()))
        for name in (SHAPE, COMBINED)
    ]
    try:
        poses, phases, torques = [], [], []
        # Trial 02 was among the reference episodes re-placed for the center rule.
        for env in envs:
            _, info = env.reset(seed=202611031)
            nodes = env.data.xpos[env.cable_ids].copy()
            assert STATIC_SECTOR.contains_xy(centerline_centroid(nodes)[:2])
            assert STATIC_SECTOR.contains_xy(nodes[:, :2]).mean() >= .3
            assert np.all(nodes[:, :2] >= env.table_xy_min + env.cable_radius - 1e-10)
            assert np.all(nodes[:, :2] <= env.table_xy_max - env.cable_radius + 1e-10)
            np.testing.assert_array_equal(env.model.body_parentid[env.cable_ids[1:]], env.cable_ids[:-1])
            poses.append(nodes)
            phases.append(info["two_wave_drive"]["phases_rad"])

            env.data.time = 1.
            env.data.xfrc_applied[:] = 0.
            env._apply_cable_disturbance()
            wrench = env.data.xfrc_applied[env.cable_ids]
            np.testing.assert_array_equal(wrench[:, 3:5], 0.)
            torques.append(wrench[:, 5].copy())
            assert np.linalg.norm(torques[-1]) > 0.
            if env.config.motion_mode == "shape":
                np.testing.assert_array_equal(wrench[:, :3], 0.)
            else:
                assert wrench[:, 1].sum() > 0.
        np.testing.assert_array_equal(poses[0], poses[1])
        np.testing.assert_array_equal(phases[0], phases[1])
        np.testing.assert_array_equal(torques[0], torques[1])
        _, repeated = envs[0].reset(seed=202611031)
        _, next_episode = envs[0].reset(seed=202611032)
        assert repeated["two_wave_drive"]["phases_rad"] == phases[0]
        assert next_episode["two_wave_drive"]["phases_rad"] != phases[0]
    finally:
        for env in envs:
            env.close()
