import numpy as np
import pytest

from panda_cable_grasp.real_nero.ik import NeroKinematics, KinematicsError, plan_joint_trajectory


@pytest.mark.parametrize('target', [[-.30, .20, .14], [-.29, .22, .16], [-.28, .24, .12]])
def test_topdown_ik(target):
    k = NeroKinematics()
    result = k.solve(k.cfg.ready_pose_q_rad, target, 2.8)
    assert result['position_error_m'] < .002
    assert result['orientation_error_deg'] < 2
    assert np.all(np.asarray(result['q_rad']) >= k.lower)
    assert np.all(np.asarray(result['q_rad']) <= k.upper)


def test_workspace_and_table_clearance_rejected():
    k = NeroKinematics()
    for target in ([0, 0, .1], [-.30, .20, -.009]):
        with pytest.raises(KinematicsError):
            k.solve(k.cfg.ready_pose_q_rad, target, 2.8)


def test_quintic_joint_trajectory():
    start = np.zeros(7); goal = np.linspace(-.3, .3, 7)
    q = plan_joint_trajectory(start, goal)
    assert np.allclose(q[0], start) and np.allclose(q[-1], goal)
    v = np.diff(q, axis=0) / .02
    a = np.diff(v, axis=0) / .02
    assert np.max(np.abs(v)) <= .15
    assert np.max(np.abs(a)) <= .20


def test_synthetic_green_cable():
    import cv2
    from panda_cable_grasp.real_nero.perception_static import detect_cable
    bgr = np.zeros((100, 120, 3), dtype=np.uint8)
    cv2.line(bgr, (25, 50), (95, 50), (0, 255, 0), 5)
    depth = np.full((100, 120), 1000, dtype=np.float32)
    intr = dict(width=120, height=100, fx=400, fy=400, cx=60, cy=50,
                model='none', coeffs=[0]*5)
    transform = np.eye(4); transform[:3, 3] = [-.3, .2, -.98]
    result = detect_cable(bgr, depth, intr, transform, [-.45, -.12, .008], [-.16, .48, .35])
    assert np.linalg.norm(np.asarray(result['point_xyz_m']) - [-.3, .2, .02]) < .005
    assert abs(np.sin(result['tangent_yaw'])) < .1
    assert result['segmentation'] == 'green'
    assert abs(np.cos(result['grasp_yaw'] - result['tangent_yaw'])) < 1e-10


def test_live_grasp_03_ik_from_recorded_seed():
    k = NeroKinematics()
    seed = [-1.3463993448659857, .6672044664523923, 1.2166515682727272,
            1.546937675920134, -.8000240225291608, -.7014827329615609, 1.3165018547793228]
    solution = k.solve(seed, [-.30276411705532924, .20875263659174892, .09747236034457216], -.8422155440155219)
    assert solution['position_error_m'] < .002
    assert solution['orientation_error_deg'] < 2


@pytest.mark.parametrize('case', ['velocity', 'acceleration', 'margin', 'tracking', 'gate'])
def test_trajectory_guard_refuses_unsafe_commands(case, tmp_path, monkeypatch):
    import dataclasses
    import time
    from types import SimpleNamespace
    from panda_cable_grasp.real_nero.config import load_config
    from panda_cable_grasp.real_nero.robot import RealNeroBackend, MockNeroBackend
    from panda_cable_grasp.real_nero.safety import SafetyGovernor, EstopLatch
    cfg = dataclasses.replace(load_config(), read_only=False, calibration_reviewed=case != 'gate')
    latch = EstopLatch(tmp_path/'estop')
    backend = RealNeroBackend(cfg, read_only=False)
    backend.set_governor(SafetyGovernor(cfg, latch))
    state = MockNeroBackend().state()
    q = list(cfg.ready_pose_q_rad)
    state = dataclasses.replace(state, q_rad=q, host_mono_ns=time.perf_counter_ns())
    backend._prepared = True; backend._previous = q.copy(); backend._velocity = [0.]*7
    backend._last_send_ns = time.perf_counter_ns() - 20_000_000
    sent = []
    backend.robot = SimpleNamespace(move_js=lambda target: sent.append(target))
    monkeypatch.setattr(backend, '_checked_state', lambda **kw: state)
    target = q.copy()
    if case == 'velocity': target[0] += .02
    if case == 'acceleration': target[0] += .002
    if case == 'margin': target[0] = cfg.joint_max_rad[0]
    if case == 'tracking': backend._previous[0] += .2
    with pytest.raises(RuntimeError):
        backend.send_move_js_trajectory_point(target)
    assert not sent
    if case == 'tracking': assert latch.latched


@pytest.mark.parametrize('hover', [True, False])
def test_static_grasp_with_fake_hardware(hover, tmp_path, monkeypatch):
    import json
    import dataclasses
    from pathlib import Path
    from panda_cable_grasp.real_nero import static_grasp as sg
    from panda_cable_grasp.real_nero.robot import MockNeroBackend
    from panda_cable_grasp.real_nero.config import load_config
    cfg = dataclasses.replace(load_config(), estop_file=str(tmp_path/'estop'))
    state = MockNeroBackend().state()
    state = dataclasses.replace(state, q_rad=list(cfg.ready_pose_q_rad), motion_status=0)
    q = list(state.q_rad)
    waypoints = {name: {'q_rad': q, 'tcp_xyz_m': [-.3, .2, .1]}
                 for name in ('pre_grasp', 'grasp', 'lift')}
    plan = tmp_path/'plan.json'
    plan.write_text(json.dumps({'executable': True, 'waypoints': waypoints,
                               'target': {'clamped_grasp_xyz_m': [-.3, .2, .01]}}))
    class Backend:
        def __init__(self, cfg, read_only):
            self._prepared = True; self.tx_frames = 0
        def connect(self): pass
        def close(self): pass
        def set_governor(self, governor): pass
        def prepare_streaming(self, *args, **kwargs): return state
        def set_gripper(self, *args): pass
        def send_move_js_trajectory_point(self, target, **kwargs): return state
    class Recorder:
        def __init__(self, *args): self.frames = 0; self.error = None
        def start(self): pass
        def stop(self): pass
    monkeypatch.setattr(sg, 'RealNeroBackend', Backend)
    monkeypatch.setattr(sg, '_TopVideoRecorder', Recorder)
    monkeypatch.setattr(sg, 'read_initial', lambda *args: state)
    monkeypatch.setattr(sg.sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr('builtins.input', lambda *args: 'YES')
    root = 'C:/Users/27642/Desktop/mujoco/outputs/tmp/real_nero_stage4'
    monkeypatch.setattr(sg, 'Path', lambda value: tmp_path if str(value) == root else Path(value))
    result = sg.run_static_grasp(cfg, plan, hover_only=hover)
    assert result['status'] == 'completed'
    rows = [json.loads(line) for line in (Path(result['run_dir'])/'trajectory.jsonl').read_text().splitlines()]
    assert {row['phase'] for row in rows} == ({'pre_grasp'} if hover else {'pre_grasp', 'grasp', 'lift'})
    assert {'t_wall_ns', 'phase', 'target_xyz', 'cmd_q_rad', 'meas_q_rad', 'meas_tcp', 'gripper_width_m'} <= rows[0].keys()
