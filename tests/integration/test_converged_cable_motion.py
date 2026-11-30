"""Converged cable scenes exercise the compiled physical paths."""

import json

import mujoco
import numpy as np
import pytest

from panda_cable_grasp.env.bounded_random_walk import BoundedRandomWalkDrive, inward_velocity, sector_boundaries
from panda_cable_grasp.env.control_pipeline import DEFAULT_CONTROL_PIPELINE, apply_env_pipeline
from panda_cable_grasp.env.environment import CableGraspEnv, EnvConfig
from panda_cable_grasp.env.two_wave_drive import SingleBendWave
from panda_cable_grasp.evaluation.motion_diagnostics import MotionTracker
from panda_cable_grasp.scenarios.registry import (
    BOUNDED_OU_PROFILE, CABLE_MOTION_L1_SPEED_RANGE, CABLE_MOTION_SCENES, get_scenario,
)

SEED = 20260804
STATIC, DIRECTED, RANDOM, PERIODIC, TWO_WAVE, COMBINED = (row[0] for row in CABLE_MOTION_SCENES)
NAMES = tuple(row[0] for row in CABLE_MOTION_SCENES)


def make_env(name, bank_dir=None, robot="nero", *, scenario=None):
    scenario = scenario or get_scenario(name)
    config = EnvConfig(robot=robot, seed=SEED, episode_seconds=2.,
                       replay_bank_dir=str(bank_dir) if bank_dir else None,
                       **scenario.to_env_overrides())
    apply_env_pipeline(config, DEFAULT_CONTROL_PIPELINE)
    config.__post_init__()
    return CableGraspEnv(config)


@pytest.fixture
def shape_bank(tmp_path):
    env = make_env(TWO_WAVE)
    try:
        ids = env.cable_ids
        n = len(ids)
        x = np.arange(n) * .02 + .35
        shape = np.stack((x, .05 * np.sin(9. * x)), axis=-1)
        np.savez(
            tmp_path / f"{get_scenario(STATIC).initial_shape_bank}.npz",
            format_version=1, meta_json=json.dumps({
                "control_dt": .02, "robot": "nero", "cable_discretization": "spacing_020_v1",
                "source_env_overrides": {"cable_length_scale": 1.},
            }),
            seeds=[SEED], positions_xy=np.broadcast_to(shape, (1, 3, n, 2)), valid_steps=[3],
            placed_com_xy=[shape.mean(axis=0)], target_index=[n // 2], cable_ids=ids,
        )
        return tmp_path
    finally:
        env.close()


def test_ou_clock_and_sector_boundaries():
    coarse = BoundedRandomWalkDrive(SEED)
    fine = BoundedRandomWalkDrive(SEED)
    for tick in range(200):
        time = tick * .02
        expected = coarse.at_time(time)
        actual = fine.at_time(time)
        np.testing.assert_allclose(actual[0], expected[0], atol=1e-13)
        np.testing.assert_allclose(actual[1:], expected[1:], atol=1e-13)
        fine.at_time(time + .009)
    center = np.array([.77, .08])
    velocity = np.array([.3, -.2])
    np.testing.assert_allclose(inward_velocity(velocity, sector_boundaries(center)), velocity)
    assert inward_velocity(velocity, sector_boundaries(np.array([.96, .08])))[0] < 0.


def test_ou_preserves_shape_and_reproduces_without_a_motion_bank(shape_bank):
    env = make_env(RANDOM, shape_bank)
    try:
        assert env.config.replay_bank is None
        assert env.config.motion_profile_version == BOUNDED_OU_PROFILE
        traces = []
        for _ in range(2):
            initial, info = env.reset(seed=SEED)
            tracker = MotionTracker(initial["cable_positions"], env.cable_mass,
                                    env.table_xy_min + env.cable_radius, env.table_xy_max - env.cable_radius)
            assert info["bounded_random_walk"]["rng_stream_id"] == 0xB00D
            trace = []
            for _ in range(50):
                obs, _, _, _, info = env.step(env.ready_ctrl)
                trace.append(obs["cable_positions"])
                tracker.record(float(env.data.time), obs["cable_positions"], info)
            assert tracker.summary()["shape_change_rms_m"] < .002
            assert tracker.summary()["table_exit_rate"] == 0.
            traces.append(trace)
        np.testing.assert_array_equal(*traces)
    finally:
        env.close()


def test_single_wave_reset_matches_target_and_keeps_legacy_defaults():
    legacy = SingleBendWave(39, .7, angle_tracking=True)
    wave = SingleBendWave(39, .7, angle_tracking=True, match_initial_target=True)
    np.testing.assert_array_equal(wave.initial_bends(), wave.target_bends(0.))
    assert legacy.initial_bend_amplitude_rad == .128 and legacy.frequency_hz == .53


def test_periodic_restoration_reenables_after_touch_and_lift():
    env = make_env(PERIODIC)
    try:
        env.reset(seed=SEED)
        q = env.cable_free_qadr
        env.data.qpos[q] += .18
        mujoco.mj_forward(env.model, env.data)
        env._last_contact_count = 1
        env._apply_cable_disturbance()
        assert np.linalg.norm(env._last_ungated_scene_force) > 0.
        env.rigid_motion_suspended = True
        env._apply_cable_disturbance()
        assert not np.any(env._last_ungated_scene_force)
        env.rigid_motion_suspended = False
        env.data.qpos[q + 2] += .20
        mujoco.mj_forward(env.model, env.data)
        env._apply_cable_disturbance()
        assert not np.any(env._last_ungated_scene_force)
        env.data.qpos[q + 2] -= .20
        mujoco.mj_forward(env.model, env.data)
        env._apply_cable_disturbance()
        assert np.linalg.norm(env._last_ungated_scene_force) > 0.
    finally:
        env.close()


@pytest.mark.parametrize("robot", ["nero", "panda"])
@pytest.mark.parametrize("scenario", NAMES)
def test_robots_use_calibrated_base_and_step(shape_bank, robot, scenario):
    env = make_env(scenario, shape_bank, robot)
    try:
        robot_base = env.model.body(env.robot_spec.base_body_name).id
        np.testing.assert_allclose(env.data.xpos[robot_base], [.35, 0., 0.], atol=1e-12)
        env.reset(seed=SEED)
        env.step(env.ready_ctrl)
        assert np.all(np.isfinite(env.data.qpos))
    finally:
        env.close()


def test_new_family_clears_cable_applied_force_before_each_substep():
    env = make_env(TWO_WAVE)
    try:
        env.data.qfrc_applied[env.cable_free_dadr:] = 1.
        env.step(env.ready_ctrl)
        assert not np.any(env.data.qfrc_applied[env.cable_free_dadr:])
    finally:
        env.close()


def test_directed_l1_reaches_speed_at_robot_unlock(shape_bank):
    first, combined = get_scenario(DIRECTED), get_scenario(COMBINED)
    assert first.rigid_motion_speed_range == combined.rigid_motion_speed_range == CABLE_MOTION_L1_SPEED_RANGE
    assert first.rigid_motion_start_time == combined.rigid_motion_start_time == 0.
    env = make_env(DIRECTED, shape_bank)
    try:
        env.reset(seed=SEED)
        for _ in range(41):
            env.step(env.ready_ctrl)
        velocity = env._cable_world_linear_velocities(np.asarray(env.cable_ids))
        assert np.average(velocity[:, 1], weights=env.cable_mass) >= .95 * env._rigid_motion_speed()
        assert -.74 < env.rigid_motion_com_y < -.66
        env._check_directed_spawn()
    finally:
        env.close()


def test_panda_legacy_rejects_wrong_base():
    config = EnvConfig(robot="panda", controller_profile="legacy", **get_scenario(TWO_WAVE).to_env_overrides())
    with pytest.raises(ValueError, match="calibrated base"):
        CableGraspEnv(config)



@pytest.mark.parametrize("name", [RANDOM, PERIODIC, TWO_WAVE, COMBINED])
def test_converged_drives_ignore_legacy_amplitude_and_frequency(name, shape_bank):
    env = make_env(name, shape_bank)
    try:
        def forces_at_matching_time():
            _, info = env.reset(seed=SEED)
            env.data.time = .32
            env._apply_cable_disturbance()
            return (info["motion_profile_hash"], env.data.qfrc_applied.copy(),
                    env.data.xfrc_applied.copy())

        nominal = forces_at_matching_time()
        env.config.disturbance_strength = 3.
        env.config.motion_frequency_scale = 1.5
        varied = forces_at_matching_time()
        assert nominal[0] == varied[0]
        np.testing.assert_array_equal(nominal[1], varied[1])
        np.testing.assert_array_equal(nominal[2], varied[2])
    finally:
        env.close()
