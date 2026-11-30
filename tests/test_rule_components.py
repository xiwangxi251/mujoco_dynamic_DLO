import numpy as np
import pytest

from panda_cable_grasp.policies.rule_geometry import clearance, select_target
from panda_cable_grasp.policies.rule_timing import RuleTiming
from panda_cable_grasp.policies.base import BasePolicy
from panda_cable_grasp.policies.rule_v2 import RuleV2Policy
from panda_cable_grasp.policies.rule_executor import GraspExecutor
from types import SimpleNamespace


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


def test_executor_time_limits_are_in_seconds():
    for dt in (.02, .04):
        xyz = line()
        data = SimpleNamespace(xpos=xyz, geom_xpos=np.zeros((1, 3)),
                               xmat=np.tile(np.eye(3).ravel(), (20, 1)))
        model = SimpleNamespace(opt=SimpleNamespace(timestep=.002), geom_size=np.zeros((1, 3)))
        base = SimpleNamespace(config=SimpleNamespace(frame_skip=round(dt/.002)),
            table_geom_id=0, finger_aperture=.08, cable_ids=np.arange(20), hand_id=0,
            gripper_closing_axis_local=np.array([0., 1., 0.]),
            body_linear_velocity=lambda _: np.zeros(3), confirmed_grasp_body_ids=lambda: ())
        env = SimpleNamespace(base_env=base, data=data, model=model,
            _grasp_center_position=lambda: np.array([.5, 0., .11]),
            rl_config=SimpleNamespace(translation_delta_scale=.036, yaw_delta_scale=.16))
        executor = GraspExecutor(env)
        executor.set_phase('DESCEND')
        for _ in range(int((1.1 + 1e-9)/dt)):
            executor.action(10)
        assert executor.phase == 'DESCEND'
        executor.action(10)
        assert executor.phase == 'CLOSE'


def test_rule_policy_satisfies_protocol():
    xyz = line()
    base = SimpleNamespace(cable_ids=np.arange(20), config=SimpleNamespace(frame_skip=20),
        table_geom_id=0, finger_aperture=.08, policy_ready=False,
        ready_ctrl=np.arange(8, dtype=float))
    data = SimpleNamespace(time=0., xpos=xyz, geom_xpos=np.zeros((1, 3)))
    base.data = data
    model = SimpleNamespace(opt=SimpleNamespace(timestep=.002), geom_size=np.zeros((1, 3)))
    env = SimpleNamespace(base_env=base, data=data, model=model, _action_workspace=object())
    policy = RuleV2Policy(env)
    assert isinstance(policy, BasePolicy)
    assert base.task_success_filter(True) is True
    assert base.task_success_filter(False) is False
    np.testing.assert_array_equal(policy.action(), base.ready_ctrl)
    assert policy.phase == 'READY'
    assert policy.ik_command is None


def test_gate_prioritizes_passing_rule_on_deadline():
    gate = RuleTiming()
    gate.evaluate(0., 10, True)
    gate.observe(1.88, line())
    gate.observe(2., line())
    assert gate.evaluate(2., 10, True)[0] == 'rule'


@pytest.mark.parametrize('dt', [.02, .04])
def test_executor_close_and_lift_use_time_not_frame_count(dt):
    xyz = line()
    data = SimpleNamespace(xpos=xyz, geom_xpos=np.zeros((1, 3)),
                           xmat=np.tile(np.eye(3).ravel(), (20, 1)))
    model = SimpleNamespace(opt=SimpleNamespace(timestep=.002), geom_size=np.zeros((1, 3)))
    held = [False]
    base = SimpleNamespace(config=SimpleNamespace(frame_skip=round(dt/.002)),
        table_geom_id=0, finger_aperture=.005, cable_ids=np.arange(20), hand_id=0,
        gripper_closing_axis_local=np.array([0., 1., 0.]),
        body_linear_velocity=lambda _: np.zeros(3),
        confirmed_grasp_body_ids=lambda: (10,) if held[0] else ())
    env = SimpleNamespace(base_env=base, data=data, model=model,
        _grasp_center_position=lambda: np.array([.5, 0., .11]),
        rl_config=SimpleNamespace(translation_delta_scale=.036, yaw_delta_scale=.16))
    executor = GraspExecutor(env)
    executor.set_phase('CLOSE')
    for _ in range(round(.08/dt)-1):
        executor.action(10)
        assert executor.phase == 'CLOSE'
    executor.action(10)
    assert executor.phase == 'RECOVER'
    executor.set_phase('CLOSE')
    held[0] = True
    for _ in range(int((.1 + 1e-9)/dt)):
        executor.action(10)
        assert executor.phase == 'CLOSE'
    executor.action(10)
    assert executor.phase == 'LIFT'
    held[0] = False
    for _ in range(round(.16/dt)-1):
        executor.action(10)
        assert executor.phase == 'LIFT'
    executor.action(10)
    assert executor.phase == 'RECOVER'
