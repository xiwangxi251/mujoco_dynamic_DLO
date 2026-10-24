"""Known empty feasible sets, numeric failures and continuous recovery exits."""
from types import SimpleNamespace
from unittest.mock import patch
import json

import numpy as np
import pytest

from panda_cable_grasp.env.execution_reference import minimum_violation_brake
from panda_cable_grasp.env.recovery import RecoveryLog, RecoverySummary, recovery_log
from tests.unit.test_execution_reference import guard


def test_minimax_residual_has_known_solution():
    A = np.vstack((np.eye(7)[0], -np.eye(7)[0]))
    value, emergency = minimum_violation_brake(np.zeros(7), -np.ones(7), np.ones(7),
                                             A, np.array([.2, .4]))
    assert not emergency
    assert value[0] == pytest.approx(-.1, abs=2e-6)
    assert max(np.array([.2,.4])-A@value) == pytest.approx(.3, abs=2e-6)


def test_position_boundary_conflict_preserves_continuous_braking_and_reports():
    b, g = guard()
    b.data.qpos[0] = 3.
    g.position[0] = 3.
    # At the upper joint bound, positive table correction is impossible.
    for _ in range(8):
        previous, velocity = g.position.copy(), g.velocity.copy()
        target = g.project(np.zeros(8), [(0,.001,np.eye(7)[0],-.2)])
        assert target[0] <= 3.
        assert np.max(abs((g.velocity-velocity)/.002)) <= 10.+1e-5
        assert np.max(abs(target[:7]-previous)) <= .002+1e-9
        b.data.time += .002
    info = recovery_log(b).info()
    assert info['control_recovery_execution_steps'] == 8
    assert info['control_recovery_seconds'] == pytest.approx(.016)
    assert info['control_recovery_max_table_residual_m_s'] > .3
    assert json.loads(info['control_recovery_events_json'])[0]['relaxed_constraints']


def test_solver_failures_use_bounded_deterministic_descent_not_current_q_reset():
    b, g = guard()
    g.position[:] = .05
    g.velocity[:] = .1
    with patch('panda_cable_grasp.env.execution_reference.minimize',
               side_effect=FloatingPointError('numeric failure')), \
         patch('panda_cable_grasp.env.execution_reference.linprog',
               return_value=SimpleNamespace(success=False)):
        previous = g.position.copy()
        target = g.project(np.zeros(8), [(0,.001,np.zeros(7),-.2)])
    assert g.last_recovery_kind == 'execution_emergency'
    assert np.max(abs((g.velocity-.1)/.002)) <= 10.+1e-4
    assert np.min(target[:7]) > .049
    assert np.max(abs(target[:7]-previous)) <= .002


def test_recovery_latches_until_three_feasible_stopped_substeps():
    b, g = guard()
    g.project(np.zeros(8), [(0,.001,np.zeros(7),-.2)])
    for i in range(3):
        b.data.time += .002
        g.project(np.r_[np.ones(7), 0.], [])
        assert g.last_recovery_kind == 'execution_braking'
        assert g.recovering == (i < 2)
        assert np.max(abs(g.position)) < 1e-8
    b.data.time += .002
    g.project(np.r_[np.ones(7), 0.], [])
    assert g.last_recovery_kind is None
    assert np.max(abs(g.velocity)) <= .02+1e-5


def test_overlap_duration_not_double_counted_and_success_denominators_separate():
    log = RecoveryLog()
    log.observe('ik_feasible_backup', 1., 1.02, 'retry')
    for i in range(10):
        log.observe('execution_min_violation', 1.+i*.002, 1.+(i+1)*.002, 'conflict', .2)
    info = log.info()
    assert info['control_recovery_seconds'] == pytest.approx(.02)
    assert info['control_recovery_longest_seconds'] == pytest.approx(.02)
    assert info['control_recovery_ik_steps'] == 1
    assert info['control_recovery_execution_steps'] == 10
    summary = RecoverySummary()
    summary.add(info, True)
    summary.add({}, False)
    result = summary.result()
    assert result['groups']['with_recovery']['success_rate'] == 1.
    assert result['groups']['normal']['success_rate'] == 0.
    assert result['success_rate'] == .5
