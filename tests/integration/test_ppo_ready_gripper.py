"""Ready-period requests cannot close fingers, accumulate yaw or leak history."""
from dataclasses import replace

import numpy as np
import pytest

from panda_cable_grasp.rl.environment import (
    READY_ACTION_VERSION, READY_GRIPPER_VERSION, JointTargetRLCableGraspEnv, RLCableGraspEnv,
    RLConfig, VerticalDownRLCableGraspEnv,
)
from panda_cable_grasp.rl.future_geometry import FutureGeometryObservation
from panda_cable_grasp.scenarios.registry import MotionRegularity


@pytest.mark.parametrize("mode", ("ordinary", "speed", "future"))
@pytest.mark.parametrize("yaw_mode", ("instantaneous", "accumulated_target"))
def test_close_policy_stays_physically_open_until_unlock(mode, yaw_mode):
    core = VerticalDownRLCableGraspEnv(
        robot="nero", scenario_names=("cable_two_wave_deformation_v1",),
        controller_profile="enhanced7_continuous_v1",
        rl_config=RLConfig(arm_velocity_limit_scale=2. if mode == "speed" else 1.,
                           yaw_control_mode=yaw_mode),
    )
    env = FutureGeometryObservation(core) if mode == "future" else core
    try:
        env.reset(seed=20260804)
        start = core.base_env._arm_motion_start_time()
        assert start == pytest.approx(.80)
        initial_rotation = core._desired_hand_rotation.copy()
        action = np.array([.1, -.2, .3, 1., -1.])
        count = 0
        while not core.base_env.policy_ready:
            _, reward, terminated, truncated, info = env.step(action)
            count += 1
            assert np.isfinite(reward) and not (terminated or truncated)
            assert info["ready_gripper_open_active"]
            assert info["ready_action_wait_active"]
            np.testing.assert_array_equal(core._desired_hand_rotation, initial_rotation)
            np.testing.assert_array_equal(core._previous_action, np.zeros(5))
            np.testing.assert_array_equal(info["commanded_world_translation"], np.zeros(3))
            assert not info["gripper_closed"]
            assert not info["premature_close_event"]
            assert info["gripper_switch_count"] == 0
            for key in ("reward_gripper_switch", "reward_premature_close_event",
                        "reward_premature_close", "reward_action_magnitude", "reward_action_rate"):
                assert info[key] == 0.
            assert info["mujoco_action"][-1] == core.base_env.gripper_open_ctrl
            assert core.base_env._last_applied_action[-1] == core.base_env.gripper_open_ctrl
            assert np.min(np.abs(core.data.qpos[core.base_env.finger_qpos_adr])) > .045
            np.testing.assert_array_equal(info["requested_policy_action"], action)
            np.testing.assert_array_equal(info["effective_policy_action"], np.zeros(5))
            np.testing.assert_array_equal(action, [.1, -.2, .3, 1., -1.])
        assert count == 20
        assert core.data.time == pytest.approx(.80)
        # Last waiting step ends at unlock: diagnostic still describes that step.
        assert info["ready_gripper_open_active"] and not info["arm_motion_delayed"]
        assert info["ready_gripper_version"] == READY_GRIPPER_VERSION
        assert core.execution_configuration()["ready_gripper_version"] == READY_GRIPPER_VERSION
        assert info["ready_action_version"] == READY_ACTION_VERSION
        assert core.execution_configuration()["ready_action_version"] == READY_ACTION_VERSION

        # A deadband command must not replay the ignored close request.
        expected_rotation = (core._vertical_down_rotation() if yaw_mode == "instantaneous"
                             else initial_rotation)
        _, _, _, _, info = env.step(np.zeros(5))
        assert not info["ready_gripper_open_active"]
        assert not info["ready_action_wait_active"]
        assert not info["gripper_closed"] and info["gripper_switch_count"] == 0
        np.testing.assert_allclose(core._desired_hand_rotation, expected_rotation, atol=1e-14, rtol=0.)
        assert info["reward_action_rate"] == info["reward_action_magnitude"] == 0.
        expected_rotation = core._rotation_about_z(core.rl_config.yaw_delta_scale) @ (
            core._vertical_down_rotation() if yaw_mode == "instantaneous" else initial_rotation)
        _, _, _, _, info = env.step(action)
        np.testing.assert_allclose(core._desired_hand_rotation,
            expected_rotation,
            atol=1e-14, rtol=0.)
        np.testing.assert_array_equal(info["effective_policy_action"], action)
        assert info["reward_action_magnitude"] == pytest.approx(
            core.rl_config.reward_action_magnitude * np.mean(action ** 2))
        assert info["reward_action_rate"] == pytest.approx(
            core.rl_config.reward_action_rate * np.mean(action ** 2))
        assert info["gripper_closed"] and info["gripper_switch_count"] == 1
        assert info["mujoco_action"][-1] == core.rl_config.gripper_closed_ctrl
        assert core.base_env._last_applied_action[-1] < core.base_env.gripper_open_ctrl
        _, _, _, _, info = env.step(np.zeros(5))
        assert info["gripper_closed"] and info["gripper_switch_count"] == 1
        _, _, _, _, info = env.step(np.array([0., 0., 0., 0., 1.]))
        assert not info["gripper_closed"] and info["gripper_switch_count"] == 2

        # Reset restores open state and discards the previous action history.
        env.reset(seed=20260804)
        _, _, _, _, info = env.step(action)
        assert not info["gripper_closed"] and info["gripper_switch_count"] == 0
        assert info["reward_action_rate"] == 0.
    finally:
        env.close()


def test_ignored_policy_requests_leave_physics_rewards_and_motion_identical():
    kwargs = dict(robot="nero", scenario_names=("cable_directed_motion_v1",),
                  controller_profile="enhanced7_continuous_v1")
    a, b = VerticalDownRLCableGraspEnv(**kwargs), VerticalDownRLCableGraspEnv(**kwargs)
    try:
        a.reset(seed=20260804)
        b.reset(seed=20260804)
        initial_cable = a.data.xpos[a.base_env.cable_ids].copy()
        close = np.array([.1, -.2, .3, 1., -1.])
        neutral = np.zeros(5)
        for _ in range(20):
            oa, ra, ta, xa, ia = a.step(close)
            ob, rb, tb, xb, ib = b.step(neutral)
            np.testing.assert_array_equal(oa, ob)
            np.testing.assert_array_equal(a.data.qpos, b.data.qpos)
            assert ra == rb and (ta, xa) == (tb, xb)
            assert ia["ready_gripper_open_active"] and ib["ready_gripper_open_active"]
            np.testing.assert_array_equal(ia["effective_policy_action"], neutral)
            np.testing.assert_array_equal(a._desired_hand_rotation, b._desired_hand_rotation)
        assert a.data.time == pytest.approx(.80)
        assert np.max(np.abs(a.data.xpos[a.base_env.cable_ids] - initial_cable)) > 1e-6
        # Identical neutral commands after unlock expose any queued yaw target.
        for _ in range(2):
            oa, ra, ta, xa, ia = a.step(neutral)
            ob, rb, tb, xb, ib = b.step(neutral)
            assert not ia["ready_action_wait_active"] and not ib["ready_action_wait_active"]
            np.testing.assert_array_equal(oa, ob)
            np.testing.assert_array_equal(a.data.qpos, b.data.qpos)
            assert ra == rb and (ta, xa) == (tb, xb)
    finally:
        a.close()
        b.close()


@pytest.mark.parametrize("env_type", (RLCableGraspEnv, VerticalDownRLCableGraspEnv,
                                      JointTargetRLCableGraspEnv))
@pytest.mark.parametrize("profile", ("enhanced7_continuous_v1",))
def test_all_interfaces_honor_scene_delay_and_allow_immediate_control(env_type, profile):
    env = env_type(robot="nero", controller_profile=profile)
    try:
        env.reset(seed=17)
        env.base_env.config = replace(env.base_env.config, motion_mode="static",
                                      motion_regularity=MotionRegularity.NONE,
                                      arm_motion_start_delay=.04)
        action = np.full(env.action_space.shape, .5)
        action[-1] = -1.
        initial_rotation = env._desired_hand_rotation.copy()
        for time in (0., .039999):
            env.data.time = time
            assert env._convert_action(action)[-1] == env.base_env.gripper_open_ctrl
            assert not env._gripper_closed and env._gripper_switch_count == 0
            np.testing.assert_array_equal(env._desired_hand_rotation, initial_rotation)
            np.testing.assert_array_equal(env._last_commanded_world_translation, np.zeros(3))
        env.data.time = .04
        assert env._convert_action(action)[-1] == env.rl_config.gripper_closed_ctrl
        assert env._gripper_closed and env._gripper_switch_count == 1

        env.base_env.config = replace(env.base_env.config, arm_motion_start_delay=0.,
                                      arm_motion_start_immediate=True)
        env.reset(seed=17)
        assert env.data.time == 0.
        _, _, _, _, info = env.step(action)
        assert not info["ready_gripper_open_active"]
        assert info["gripper_closed"] and info["gripper_switch_count"] == 1
        np.testing.assert_array_equal(info["effective_policy_action"], action)
    finally:
        env.close()
