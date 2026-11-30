"""The common entry checks coordinated IK without rewriting its arm target."""
from dataclasses import replace

import numpy as np
import pytest

from panda_cable_grasp.rl.environment import RLConfig, VerticalDownRLCableGraspEnv


def make_env(robot='nero', mode='soft', **kwargs):
    return VerticalDownRLCableGraspEnv(
        robot=robot, controller_profile='enhanced7_continuous_v1',
        scenario_names=('cable_two_wave_deformation_v1',),
        rl_config=RLConfig(arm_acceleration_limits_enabled=True,
                           ik_acceleration_constraints_enabled=True,
                           ik_acceleration_constraint_mode=mode,
                           ik_acceleration_soft_weight=.001), **kwargs)


@pytest.mark.parametrize('robot', ['nero', 'panda'])
@pytest.mark.parametrize('mode', ['soft', 'hard'])
def test_real_step_preserves_ik_target_and_runs_substep_guards(monkeypatch, robot, mode):
    env = make_env(robot, mode, table_execution_guard_enabled=True)
    try:
        env.reset(seed=17)
        base = env.base_env
        base.data.time = 1.
        original = base._limit_robot_action
        accepted = []

        def no_jacobian():
            raise AssertionError('Fourth layer must reuse IK velocities')

        def accept(action, *, ik_command=None):
            assert ik_command is not None
            with monkeypatch.context() as patch:
                patch.setattr(base, '_hand_jacobian', no_jacobian)
                applied = original(action, ik_command=ik_command)
            np.testing.assert_array_equal(applied[:7], action[:7])
            np.testing.assert_array_equal(base._previous_arm_command_velocity,
                                          ik_command.velocity)
            accepted.append(ik_command)
            return applied

        monkeypatch.setattr(base, '_limit_robot_action', accept)
        for action in ([1., 0., 1., 1., -1.], [-1., 1., -1., -1., 1.]):
            obs, reward, terminated, truncated, info = env.step(np.array(action))
            assert np.all(np.isfinite(obs)) and np.isfinite(reward)
            assert info['arm_command_execution_mode'] == 'ik_checked'
            assert not any(info['motion_limit_flags'][name] for name in
                           ('acceleration', 'joint_velocity', 'cartesian_velocity'))
            if terminated or truncated:
                break
        assert len(accepted) >= 1
        if mode == 'soft':
            assert any(np.any(np.abs(c.velocity-c.previous_velocity)
                              > base._arm_acceleration_limits*c.control_dt+1e-7)
                       for c in accepted)
        assert base._table_execution_guard.steps == len(accepted)*base.config.frame_skip
    finally:
        env.close()


@pytest.mark.parametrize('corruption,match', [
    ('stale', 'history'), ('target', 'mismatch'), ('velocity', 'mismatch'),
    ('joint', 'joint position/velocity'), ('cartesian', 'Cartesian'),
    ('period', 'control period'), ('nan', 'Invalid'),
])
def test_invalid_ik_result_is_rejected_without_changing_history(corruption, match):
    env = make_env()
    try:
        env.reset(seed=17)
        base = env.base_env
        base.data.time = 1.
        action = env._convert_action(np.array([1., 0., 1., 1., -1.]))
        command = env._ik_execution_command
        if corruption == 'stale':
            command = replace(command, previous_velocity=command.previous_velocity+.1)
        elif corruption == 'target':
            joint = int(base.arm_actuator_ids[0])
            lo, hi = base.model.actuator_ctrlrange[joint]
            action[0] += .001 if action[0] < (lo + hi) / 2 else -.001
        elif corruption == 'velocity':
            command = replace(command, velocity=command.velocity+.1)
        elif corruption == 'joint':
            velocity = command.velocity.copy()
            midpoint = np.mean(base.model.jnt_range[base.arm_joint_ids[0]])
            direction = 1. if command.previous_target[0] <= midpoint else -1.
            velocity[0] = direction*base._arm_velocity_limits[0]*2.
            target = command.previous_target+command.control_dt*velocity
            action[:7] = target
            command = replace(command, target=target, velocity=velocity)
        elif corruption == 'cartesian':
            command = replace(command, hand_velocity=np.full(6, 100.))
        elif corruption == 'period':
            command = replace(command, control_dt=.01)
        else:
            command = replace(command, velocity=np.full(7, np.nan))
        previous = base._last_applied_action.copy()
        velocity = base._previous_arm_command_velocity.copy()
        time = base.data.time
        with pytest.raises(ValueError, match=match):
            base.step(action, ik_command=command)
        np.testing.assert_array_equal(base._last_applied_action, previous)
        np.testing.assert_array_equal(base._previous_arm_command_velocity, velocity)
        assert base.data.time == time
    finally:
        env.close()


def test_gripper_wait_and_reset_keep_their_existing_behavior():
    env = make_env()
    try:
        env.reset(seed=17)
        base = env.base_env
        action = env._convert_action(np.array([1., 0., 1., 1., -1.]))
        applied = base._limit_robot_action(action, ik_command=env._ik_execution_command)
        np.testing.assert_allclose(applied[:7], base.ready_ctrl[:7], atol=1e-12)
        base.data.time = 1.
        previous_gripper = base._last_applied_action[base.gripper_actuator_id]
        action = env._convert_action(np.array([1., 0., 1., 1., -1.]))
        command = env._ik_execution_command
        applied = base._limit_robot_action(action, ik_command=command)
        max_delta = base.config.gripper_finger_velocity_limit*base.control_dt/base._gripper_ctrl_to_finger_position
        assert abs(applied[base.gripper_actuator_id]-previous_gripper) <= max_delta+1e-12
        assert base._last_motion_limit_flags['gripper_velocity']
        env.reset(seed=18)
        assert env._ik_execution_command is None
        assert base._last_arm_command_execution_mode == 'common_limiter'
        np.testing.assert_array_equal(base._previous_arm_command_velocity, np.zeros(7))
    finally:
        env.close()


def test_optional_target_projection_returns_to_common_limiter(monkeypatch):
    env = make_env(table_finger_collision_filter_enabled=True)
    try:
        env.reset(seed=17)
        env.base_env.data.time = 1.
        monkeypatch.setattr(env, '_project_table_safe_target', lambda target: target+.0001)
        env._convert_action(np.array([1., 0., 1., 1., -1.]))
        assert env._ik_execution_command is None
    finally:
        env.close()
