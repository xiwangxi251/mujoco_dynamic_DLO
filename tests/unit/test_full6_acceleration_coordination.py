"""Acceleration bounds must constrain the executed command, not a proxy twist."""
import numpy as np
import pytest

from panda_cable_grasp.env.control import solve_bounded_full6
from panda_cable_grasp.rl.environment import RLConfig, VerticalDownRLCableGraspEnv


def solve(j, twist, q, previous, velocity, acceleration=None, lo=None, hi=None):
    return solve_bounded_full6(j, twist[:3], twist[3:], q, np.zeros(7),
        np.full(7, 3.), np.full(7, -2.) if lo is None else lo,
        np.full(7, 2.) if hi is None else hi, previous_target=previous,
        previous_velocity=velocity, acceleration_limits=(
            np.full(7, 10.) if acceleration is None else acceleration), control_dt=.02)


def test_command_acceleration_uses_previous_target_not_actual_position():
    j = np.c_[np.eye(6), np.zeros(6)]
    q = np.full(7, -.02)
    previous = np.zeros(7)
    old_velocity = np.full(7, .5)
    _, target, _ = solve(j, np.zeros(6), q, previous, old_velocity)
    command = (target-previous)/.02
    assert np.all(np.abs(command-old_velocity) <= .2+1e-10)
    # The old post-IK interpolation still heads outward here while braking;
    # the optimizer must predict that unavoidable drift, not promise zero twist.
    assert np.all(command >= .3-1e-10)


def test_redundancy_can_preserve_orientation_while_acceleration_is_active():
    j = np.zeros((6, 7))
    j[0, :2] = 1.
    j[3, :2] = [1., -1.]
    old_velocity = np.array([.5, 0., 0., 0., 0., 0., 0.])
    acceleration = np.array([10., 30., 10., 10., 10., 10., 10.])
    _, target, _ = solve(j, np.array([.4, 0., 0., 0., 0., 0.]),
                         np.zeros(7), np.zeros(7), old_velocity, acceleration)
    command = target/.02
    assert abs((j@command)[3]) < .002
    assert np.all(np.abs(command-old_velocity) <= acceleration*.02+1e-10)


def test_cartesian_and_acceleration_bounds_are_simultaneously_satisfied():
    j = np.zeros((6, 7)); j[0, :3] = 1.
    previous = np.zeros(7)
    old_velocity = np.array([.29, .29, .29, 0., 0., 0., 0.])
    _, target, _ = solve(j, np.array([.9, 0., 0., 0., 0., 0.]),
                         np.zeros(7), previous, old_velocity)
    command = (target-previous)/.02
    assert np.linalg.norm(j[:3]@command) <= .9+1e-8
    assert np.all(np.abs(command-old_velocity) <= .2+1e-10)


def test_braking_at_joint_limit_remains_feasible_over_many_steps():
    j = np.c_[np.eye(6), np.zeros(6)]
    previous = np.zeros(7); velocity = np.zeros(7)
    for _ in range(180):
        _, target, _ = solve(j, np.array([.9, 0., 0., 0., 0., 0.]),
                             previous, previous, velocity,
                             lo=np.full(7, -.1), hi=np.full(7, .1))
        command = (target-previous)/.02
        assert np.all(np.abs(command-velocity) <= .2+1e-8)
        assert np.all(np.abs(target) <= .1+1e-10)
        previous, velocity = target, command


def test_ppo_output_survives_common_limiter_without_pose_rewrite():
    env = VerticalDownRLCableGraspEnv(robot='nero',
        controller_profile='enhanced7_continuous_v1',
        scenario_names=('cable_two_wave_deformation_v1',),
        rl_config=RLConfig(arm_acceleration_limits_enabled=True,
                           ik_acceleration_constraints_enabled=True,
                           ik_acceleration_constraint_mode='hard'))
    try:
        env.reset(seed=20260804)
        base = env.base_env
        base.data.time = 1.
        for action in ([1., 0., 1., 1., -1.], [-1., 1., -1., -1., 1.]):
            previous = base._last_applied_action[:7].copy()
            old_velocity = base._previous_arm_command_velocity.copy()
            requested = env._convert_action(np.array(action))
            applied = base._limit_robot_action(requested)
            np.testing.assert_allclose(applied[:7], requested[:7], atol=1e-9, rtol=0)
            command = (applied[:7]-previous)/base.control_dt
            assert np.all(np.abs(command-old_velocity) <= base._arm_acceleration_limits*base.control_dt+1e-9)
            assert not any(base._last_motion_limit_flags[k] for k in
                           ('acceleration', 'joint_velocity', 'cartesian_velocity'))
    finally:
        env.close()


def test_incomplete_command_state_is_rejected():
    with pytest.raises(ValueError, match='command history, control period and velocity limits'):
        solve_bounded_full6(np.zeros((6, 7)), np.zeros(3), np.zeros(3),
            np.zeros(7), np.zeros(7), np.ones(7), -np.ones(7), np.ones(7),
            previous_target=np.zeros(7))
