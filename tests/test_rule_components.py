import numpy as np
import pytest

from panda_cable_grasp.policies.rule_geometry import clearance, select_target
from panda_cable_grasp.policies.rule_timing import RuleTiming


def line():
    return np.column_stack((np.arange(20) * .02 + .3, np.zeros(20), np.zeros(20)))


def test_clearance_uses_material_distance_not_adjacent_nodes():
    distances = clearance(line())
    np.testing.assert_allclose(distances, .1, atol=1e-12)


def test_selector_hysteresis_and_empty_workspace():
    class Workspace:
        center = np.zeros(2)
        cells = np.array([[.2, 1., -30., 30., 0., 1.]])

    xyz = line()
    tcp = xyz[10].copy()
    assert select_target(xyz, tcp, np.zeros(2), Workspace, 10) == 10
    assert select_target(xyz, xyz[15], np.zeros(2), Workspace, 10) == 15
    Workspace.cells = np.array([[2., 3., -30., 30., 0., 1.]])
    assert select_target(xyz, tcp, np.zeros(2), Workspace, 10) == 10


@pytest.mark.parametrize('dt', [.02, .04])
def test_gate_uses_seconds_for_both_control_rates(dt):
    gate = RuleTiming()
    xyz = line()
    for i in range(round(.16 / dt) + 1):
        gate.observe(i * dt, xyz)
    decision, telemetry = gate.evaluate(.16, 10, True)
    assert decision == 'rule'
    assert telemetry['window_seconds'] >= .1 - 1e-9
    assert telemetry['angular_speed_rad_s'] == pytest.approx(0)


def test_gate_times_out_after_workspace_entry():
    gate = RuleTiming()
    assert gate.evaluate(1., 0, False) == (None, None)
    assert gate.evaluate(2., 0, True) == (None, None)
    assert gate.evaluate(3.99, 0, False) == (None, None)
    assert gate.evaluate(4., 0, False)[0] == 'rule_deadline'
