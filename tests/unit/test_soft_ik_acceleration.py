"""Soft acceleration can yield to hard joint/Cartesian bounds inside IK."""
import numpy as np
import pytest

from panda_cable_grasp.env.control import solve_bounded_full6
from panda_cable_grasp.rl.environment import RLConfig


def solve(twist, previous=None, old_velocity=None, weight=1., mode='soft', upper=None):
    previous = np.zeros(7) if previous is None else previous
    old_velocity = np.zeros(7) if old_velocity is None else old_velocity
    return solve_bounded_full6(np.c_[np.eye(6), np.zeros(6)], twist[:3], twist[3:],
        previous, np.zeros(7), np.full(7, 3.), np.full(7, -2.),
        np.full(7, 2.) if upper is None else upper,
        previous_target=previous, previous_velocity=old_velocity,
        acceleration_limits=np.ones(7), control_dt=.02,
        acceleration_constraint_mode=mode, acceleration_soft_weight=weight)


def test_soft_mode_recovers_when_hard_acceleration_conflicts_with_joint_limit():
    previous = np.zeros(7); previous[0] = .995
    old_velocity = np.zeros(7); old_velocity[0] = 1.
    upper = np.full(7, 2.); upper[0] = 1.
    with pytest.raises(RuntimeError, match='infeasible'):
        solve(np.zeros(6), previous, old_velocity, mode='hard', upper=upper)
    _, target, _ = solve(np.zeros(6), previous, old_velocity, upper=upper)
    command = (target-previous)/.02
    assert np.all(target <= upper+1e-10) and np.all(target >= -2.)
    assert np.all(np.abs(command) <= 3.+1e-10)
    assert command[0] <= .25+1e-8
    assert abs(command[0]-old_velocity[0]) > .02


def test_soft_mode_preserves_cartesian_hard_bound_while_braking():
    old_velocity = np.zeros(7); old_velocity[0] = 1.2
    _, target, _ = solve(np.array([.9, 0., 0., 0., 0., 0.]), old_velocity=old_velocity)
    command = target/.02
    assert np.linalg.norm(command[:3]) <= .9+1e-8
    assert np.linalg.norm(command[3:6]) <= 4.+1e-8
    assert abs(command[0]-1.2) > .02


def test_penalty_weight_changes_excess_without_making_it_a_hard_bound():
    twist = np.array([.9, 0., 0., 0., 0., 0.])
    _, low, _ = solve(twist, weight=.001)
    _, high, _ = solve(twist, weight=10.)
    low_command, high_command = low[0]/.02, high[0]/.02
    assert low_command > high_command > .02
    assert low_command <= .9+1e-8


def test_zero_request_and_zero_history_do_not_move():
    _, target, _ = solve(np.zeros(6))
    np.testing.assert_array_equal(target, np.zeros(7))


@pytest.mark.parametrize('weight', [0., -1., np.inf, np.nan, True])
def test_invalid_soft_weight_is_rejected(weight):
    with pytest.raises(ValueError, match='weight'):
        solve(np.zeros(6), weight=weight)
    with pytest.raises(ValueError, match='weight'):
        RLConfig(ik_acceleration_soft_weight=weight)
