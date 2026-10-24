"""Numerical status cannot replace independent validation of IK commands."""
from types import SimpleNamespace

import numpy as np
import pytest

from panda_cable_grasp.env import control


def solve(diagnostics, **overrides):
    values = dict(jacobian=np.c_[np.eye(6), np.zeros(6)],
        linear_velocity=np.array([.5, 0., 0.]), angular_velocity=np.zeros(3),
        q_current=np.zeros(7), ready_q=np.zeros(7),
        joint_velocity_limits=np.full(7, 3.), joint_lower=np.full(7, -2.),
        joint_upper=np.full(7, 2.), previous_target=np.zeros(7),
        previous_velocity=np.zeros(7), acceleration_limits=np.ones(7),
        control_dt=.02, acceleration_constraint_mode='soft', diagnostics=diagnostics)
    values.update(overrides)
    return control.solve_bounded_full6(**values)


def result(x, success=False):
    return SimpleNamespace(x=np.asarray(x), success=success, message='injected failure')


def assert_hard_bounds(target):
    command = target/.02
    assert np.isfinite(command).all()
    assert np.max(abs(command)) <= 3.+1e-8
    assert np.linalg.norm(command[:3]) <= .9+1e-8
    assert np.linalg.norm(command[3:6]) <= 4.+1e-8
    assert np.max(abs(target)) <= 2.+1e-8


def test_failed_status_with_feasible_nonworsening_iterate_is_accepted(monkeypatch):
    monkeypatch.setattr(control, 'minimize', lambda fun, x0, **kw: result(x0))
    audit = {}
    _, target, _ = solve(audit)
    assert_hard_bounds(target)
    assert audit['status'] == 'accepted_feasible_iterate'
    assert len(audit['attempts']) == 1


@pytest.mark.parametrize('bad', ['nan', 'joint_speed', 'cartesian', 'worse_cost', 'shape'])
def test_unusable_iterate_retries_same_constraints(monkeypatch, bad):
    original = control.minimize
    calls = []

    def optimizer(fun, x0, **kwargs):
        calls.append(kwargs)
        if len(calls) == 2:
            return original(fun, x0, **kwargs)
        value = np.zeros_like(x0)
        if bad == 'nan':
            value[:] = np.nan
        elif bad == 'joint_speed':
            value[0] = 4.
        elif bad == 'cartesian':
            value[0] = 1.
        elif bad == 'worse_cost':
            value[0] = -.02  # Feasible, but worse than the initial zero command.
        else:
            value = value[:-1]
        # Even a successful status must not allow a violated hard bound.
        return result(value, success=bad in ('joint_speed', 'cartesian', 'nan', 'shape'))

    monkeypatch.setattr(control, 'minimize', optimizer)
    audit = {}
    _, target, _ = solve(audit)
    assert_hard_bounds(target)
    assert audit['status'] == 'retry_recovered'
    assert not audit['attempts'][0]['accepted']
    assert calls[0]['bounds'] == calls[1]['bounds']
    assert calls[0]['constraints'] is calls[1]['constraints']


def test_two_invalid_results_use_only_verified_feasible_start(monkeypatch):
    monkeypatch.setattr(control, 'minimize', lambda fun, x0, **kw: result(np.full_like(x0, np.nan)))
    audit = {}
    _, target, _ = solve(audit, previous_velocity=np.full(7, 2.))
    assert_hard_bounds(target)
    assert audit['status'] == 'verified_start_fallback'
    assert len(audit['attempts']) == 2
    # Previous velocity has been recomputed against the current Cartesian norm.
    assert np.max(abs(target/.02)) < 2.


def test_infeasible_box_is_typed_and_contains_replay_inputs():
    audit = {}
    with pytest.raises(control.IKSolveError, match='infeasible') as raised:
        solve(audit, previous_target=np.full(7, 100.))
    assert raised.value.diagnostics is audit
    assert audit['status'] == 'failed'
    assert audit['inputs']['previous_target'] == [100.]*7


def test_fixed_joint_cartesian_conflict_has_no_unchecked_fallback():
    # All joints fixed by intersection of position and speed constraints;
    # their mandatory command violates the Cartesian hard bound.
    with pytest.raises(control.IKSolveError, match='fixed solution'):
        solve({}, previous_target=np.full(7, -2.09375), control_dt=.03125)


def test_free_joint_cartesian_conflict_fails_with_real_solver():
    previous = np.zeros(7)
    previous[0] = -2.03125  # Mandatory u[0] >= 1, but Cartesian limit is .9.
    audit = {}
    with pytest.raises(control.IKSolveError, match='no verified feasible command'):
        solve(audit, previous_target=previous, control_dt=.03125)
    assert len(audit['attempts']) == 2
    assert not any(attempt['accepted'] for attempt in audit['attempts'])


def test_numeric_exception_can_recover_but_programming_error_propagates(monkeypatch):
    def numeric(*args, **kwargs):
        raise FloatingPointError('injected numeric error')
    monkeypatch.setattr(control, 'minimize', numeric)
    audit = {}
    _, target, _ = solve(audit)
    assert_hard_bounds(target)
    assert audit['status'] == 'verified_start_fallback'
    def programming(*args, **kwargs):
        raise TypeError('injected programming error')
    monkeypatch.setattr(control, 'minimize', programming)
    with pytest.raises(TypeError):
        solve({})
