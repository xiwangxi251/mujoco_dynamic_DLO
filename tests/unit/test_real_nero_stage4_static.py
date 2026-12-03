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


@pytest.mark.parametrize('unsafe', [False, True])
def test_ik_fallback_and_actual_tcp_workspace(monkeypatch, unsafe):
    import mujoco
    from scipy.spatial.transform import Rotation
    k = NeroKinematics()
    target = np.array([-.30, .20, .003])
    desired = np.column_stack(([0., 0., 1.], [0., -1., 0.], [1., 0., 0.]))
    actual_rot = Rotation.from_rotvec([0., 0., np.deg2rad(3.)]).as_matrix() @ desired
    point = target + np.array([.003, 0., -.0025 if unsafe else 0.])
    monkeypatch.setattr(k, 'fk', lambda q: (point.copy(), actual_rot.copy()))
    monkeypatch.setattr(mujoco, 'mj_jac', lambda *args: None)
    if unsafe:
        with pytest.raises(KinematicsError): k.solve(k.cfg.ready_pose_q_rad, target, 0.)
    else:
        result = k.solve(k.cfg.ready_pose_q_rad, target, 0.)
        assert result['position_error_m'] == pytest.approx(.003)
        assert result['orientation_error_deg'] == pytest.approx(3.)
        assert np.all(np.array(result['q_rad']) >= k.lower) and np.all(np.array(result['q_rad']) <= k.upper)


def test_quintic_joint_trajectory():
    start = np.zeros(7); goal = np.linspace(-.3, .3, 7)
    q = plan_joint_trajectory(start, goal)
    assert np.allclose(q[0], start) and np.allclose(q[-1], goal)
    v = np.diff(q, axis=0) / .02
    a = np.diff(v, axis=0) / .02
    assert np.max(np.abs(v)) <= .15
    assert np.max(np.abs(a)) <= .20


def test_ready_pose_fk_and_trajectory_checks():
    from panda_cable_grasp.real_nero.static_grasp import _ready_trajectory
    from panda_cable_grasp.real_nero.safety import SafetyError
    k = NeroKinematics(); cfg = k.cfg
    assert np.allclose(k.fk(cfg.ready_pose_q_rad)[0], [-.380, .283, .386], atol=.002)
    start = np.asarray(cfg.ready_pose_q_rad).copy(); start[0] += .03
    samples = _ready_trajectory(cfg, k, start)
    assert np.allclose(samples[-1], cfg.ready_pose_q_rad)
    assert np.max(np.abs(np.diff(samples, axis=0)/.02)) <= .12
    assert np.max(np.abs(np.diff(samples, n=2, axis=0)/.02**2)) <= .18
    start[0] = k.upper[0] + .01
    with pytest.raises(SafetyError, match='joint margin'): _ready_trajectory(cfg, k, start)
    class UnsafeInterior:
        lower, upper = k.lower, k.upper
        def fk(self, q):
            point, rotation = k.fk(q)
            if .005 < q[0] - cfg.ready_pose_q_rad[0] < .025: point[2] = .651
            return point, rotation
    start[0] = cfg.ready_pose_q_rad[0] + .03
    with pytest.raises(SafetyError, match='workspace'): _ready_trajectory(cfg, UnsafeInterior(), start)


def test_ready_trajectory_allows_intermediate_xy_but_not_endpoints_or_bad_height():
    from panda_cable_grasp.real_nero.static_grasp import _ready_trajectory
    from panda_cable_grasp.real_nero.safety import SafetyError
    k=NeroKinematics(); cfg=k.cfg; start=np.asarray(cfg.ready_pose_q_rad).copy(); start[0]+=.03
    class Interior:
        lower,upper=k.lower,k.upper
        def __init__(self,case): self.case=case
        def fk(self,q):
            point,rotation=k.fk(q)
            if .005 < q[0]-cfg.ready_pose_q_rad[0] < .025:
                if self.case=='xy': point[0]=cfg.workspace_max_m[0]+.10
                if self.case=='low': point[2]=cfg.table_min_z_m-.001
                if self.case=='high': point[2]=.651
            if self.case=='endpoint' and np.allclose(q,start,atol=1e-12,rtol=0):
                point[0]=cfg.workspace_max_m[0]+.10
            return point,rotation
    assert len(_ready_trajectory(cfg,Interior('xy'),start))>2
    for case in ('low','high','endpoint'):
        with pytest.raises(SafetyError): _ready_trajectory(cfg,Interior(case),start)


def test_ready_governor_scopes_xy_relaxation(tmp_path):
    import dataclasses
    from panda_cable_grasp.real_nero.config import load_config
    from panda_cable_grasp.real_nero.robot import MockNeroBackend
    from panda_cable_grasp.real_nero.safety import SafetyGovernor, SafetyError, EstopLatch
    from panda_cable_grasp.real_nero.static_grasp import _ReadySafetyGovernor
    cfg=dataclasses.replace(load_config(),read_only=False); latch=EstopLatch(tmp_path/'estop')
    state=dataclasses.replace(MockNeroBackend().state(),tcp_pose_m_rad=[0.,.2,.1,0.,0.,0.])
    _ReadySafetyGovernor(cfg,latch).check(state,read_only=False)
    with pytest.raises(SafetyError): SafetyGovernor(cfg,latch).check(state,read_only=False)
    for z in (cfg.table_min_z_m-.001,.651):
        with pytest.raises(SafetyError): _ReadySafetyGovernor(cfg,latch).workspace([0.,.2,z,0.,0.,0.])


@pytest.mark.parametrize('open_gripper', [False, True])
def test_go_ready_offline_mock_order(monkeypatch, tmp_path, open_gripper):
    import dataclasses
    from panda_cable_grasp.real_nero import static_grasp as sg, cli
    from panda_cable_grasp.real_nero.robot import MockNeroBackend
    from panda_cable_grasp.real_nero.config import load_config
    cfg = dataclasses.replace(load_config(), estop_file=str(tmp_path/'estop'))
    start = list(cfg.ready_pose_q_rad); start[0] += .02
    state = dataclasses.replace(MockNeroBackend().state(), q_rad=start, motion_status=0)
    events = []
    class Backend:
        def __init__(self, cfg, read_only): self.read_only=read_only; self._prepared=False; self.tx_frames=0
        def connect(self): events.append(('connect',self.read_only))
        def close(self): events.append(('close',self.read_only))
        def set_governor(self, gov): self.gov=gov
        def prepare_streaming(self, q, **kw):
            assert kw['allow_confirmation_drift'] and kw['claim_idle_ethernet']
            self._prepared=True; events.append('prepare'); return state
        def set_gripper(self, width, force): events.append(('gripper',width,force))
        def _checked_state(self): return state
    monkeypatch.setattr(sg, 'RealNeroBackend', Backend)
    monkeypatch.setattr(sg, 'read_initial', lambda _: state)
    monkeypatch.setattr(sg.sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr(cli, 'confirm_operator', lambda _: events.append('confirm'))
    def stream(backend, latch, start_q, goal_q, **kw):
        assert not latch.latched and kw['require_reached']
        assert np.allclose(kw['samples'][0], start_q) and np.allclose(kw['samples'][-1], goal_q)
        events.append(('trajectory',list(goal_q))); return .003
    monkeypatch.setattr(sg, '_stream_segment', stream)
    result = sg.go_ready(cfg, open_gripper=open_gripper, claim_idle_ethernet=True)
    assert result['status']=='completed' and result['max_tracking_error_rad']==.003
    assert events.index('confirm') < events.index(('connect',False)) < events.index('prepare')
    assert ('trajectory',cfg.ready_pose_q_rad) in events
    if open_gripper:
        assert events.index(('gripper',cfg.open_width_m,cfg.gripper_force_n)) < events.index(('trajectory',cfg.ready_pose_q_rad))
    else: assert not any(isinstance(e,tuple) and e[0]=='gripper' for e in events)
    assert events[-1]==('close',False)


def test_go_ready_estop_blocks_connection(monkeypatch, tmp_path):
    import dataclasses
    from panda_cable_grasp.real_nero import static_grasp as sg, cli
    from panda_cable_grasp.real_nero.config import load_config
    from panda_cable_grasp.real_nero.safety import SafetyError
    stop=tmp_path/'stop'; stop.write_text('latched')
    cfg=dataclasses.replace(load_config(),estop_file=str(stop))
    monkeypatch.setattr(sg.sys.stdin,'isatty',lambda: True)
    monkeypatch.setattr(sg,'RealNeroBackend',lambda *a,**k: pytest.fail('must not connect'))
    with pytest.raises(SafetyError,match='estop'): sg.go_ready(cfg)


def test_go_ready_cli_routes_flags(monkeypatch):
    from panda_cable_grasp.real_nero import cli, static_grasp as sg
    calls=[]
    monkeypatch.setattr(cli.sys, 'argv', ['nero', 'go-ready', '--open-gripper', '--claim-idle-ethernet'])
    monkeypatch.setattr(sg, 'go_ready', lambda cfg, **kwargs: calls.append(kwargs))
    cli.main()
    assert calls == [{'open_gripper': True, 'claim_idle_ethernet': True}]


@pytest.mark.parametrize('drift,allowed',[(.009,True),(.020,False)])
def test_go_ready_without_gripper_uses_latest_stationary_seed(monkeypatch,tmp_path,drift,allowed):
    import dataclasses
    from panda_cable_grasp.real_nero import static_grasp as sg
    from panda_cable_grasp.real_nero.config import load_config
    from panda_cable_grasp.real_nero.robot import MockNeroBackend
    from panda_cable_grasp.real_nero.safety import SafetyError
    cfg=dataclasses.replace(load_config(),estop_file=str(tmp_path/'estop'))
    initial=dataclasses.replace(MockNeroBackend().state(),q_rad=list(cfg.ready_pose_q_rad),motion_status=0)
    moved=list(initial.q_rad); moved[0]+=drift
    current=dataclasses.replace(initial,q_rad=moved)
    sent=[]
    class Kin:
        def __init__(self,cfg): pass
        def fk(self,q): return np.array([-.3,.2,.1]),np.eye(3)
    class Backend:
        def __init__(self,cfg,read_only): self.read_only=read_only; self._prepared=False; self.tx_frames=0
        def connect(self): pass
        def close(self): pass
        def set_governor(self,gov): pass
        def prepare_streaming(self,*args,**kwargs): self._prepared=True; return initial
        def try_measured_hold(self): sent.append('hold')
    monkeypatch.setattr(sg,'NeroKinematics',Kin)
    monkeypatch.setattr('panda_cable_grasp.real_nero.ik.NeroKinematics',Kin)
    monkeypatch.setattr(sg,'RealNeroBackend',Backend)
    monkeypatch.setattr(sg,'read_initial',lambda backend:current if backend._prepared else initial)
    monkeypatch.setattr(sg,'_ready_trajectory',lambda cfg,kin,start:np.asarray([start,cfg.ready_pose_q_rad]))
    monkeypatch.setattr(sg,'_stream_segment',lambda backend,latch,start,*args,**kwargs:sent.append(list(start)) or 0.)
    if allowed:
        result=sg.go_ready(cfg,confirm_fn=lambda _:True)
        assert result['status']=='completed' and sent==[moved]
    else:
        with pytest.raises(SafetyError,match='pose drift'): sg.go_ready(cfg,confirm_fn=lambda _:True)
        assert sent==['hold']


@pytest.mark.parametrize('drift,allowed', [(.005, True), (.03, False)])
def test_go_ready_replans_from_released_gripper_pose(monkeypatch, tmp_path, drift, allowed):
    import dataclasses
    from types import SimpleNamespace
    from panda_cable_grasp.real_nero import static_grasp as sg, cli
    from panda_cable_grasp.real_nero.config import load_config
    from panda_cable_grasp.real_nero.robot import MockNeroBackend
    from panda_cable_grasp.real_nero.safety import SafetyError
    cfg = dataclasses.replace(load_config(), estop_file=str(tmp_path/'estop'))
    initial = dataclasses.replace(MockNeroBackend().state(), q_rad=list(cfg.ready_pose_q_rad), motion_status=0)
    released_q = list(initial.q_rad); released_q[0] += drift
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(sg, 'time', SimpleNamespace(monotonic=lambda:clock.now,
        perf_counter_ns=lambda:int(clock.now*1e9), sleep=lambda dt:setattr(clock, 'now', clock.now+dt)))
    events = []
    class Backend:
        def __init__(self, cfg, read_only): self._prepared=False; self.tx_frames=0
        def connect(self): pass
        def close(self): pass
        def set_governor(self, gov): pass
        def prepare_streaming(self, q, **kwargs): self._prepared=True; return initial
        def set_gripper(self, *args): events.append('open')
        def _checked_state(self):
            return dataclasses.replace(initial, q_rad=released_q, motion_status=0 if clock.now >= .6 else 1)
        def try_measured_hold(self): events.append('hold')
    monkeypatch.setattr(sg, 'RealNeroBackend', Backend)
    monkeypatch.setattr(sg, 'read_initial', lambda _:initial)
    monkeypatch.setattr(sg.sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr(cli, 'confirm_operator', lambda _: None)
    def stream(backend, latch, start, goal, **kwargs):
        events.append(('start', list(start)))
        assert np.allclose(kwargs['samples'][0], released_q)
        return 0.
    monkeypatch.setattr(sg, '_stream_segment', stream)
    if allowed:
        result=sg.go_ready(cfg, open_gripper=True)
        assert result['status']=='completed' and ('start', released_q) in events
        assert .6 <= clock.now <= 1.
    else:
        with pytest.raises(SafetyError, match='pose drift'):
            sg.go_ready(cfg, open_gripper=True)
        assert not any(isinstance(e,tuple) and e[0]=='start' for e in events)


@pytest.mark.parametrize('scenario', ['delayed', 'timeout', 'estop'])
def test_stream_settle_wait_and_diagnostics(monkeypatch, scenario):
    import io
    from types import SimpleNamespace
    from panda_cable_grasp.real_nero import static_grasp as sg
    from panda_cable_grasp.real_nero.safety import SafetyError
    clock = SimpleNamespace(now=0.)
    def sleep(seconds): clock.now += seconds
    monkeypatch.setattr(sg, 'time', SimpleNamespace(monotonic=lambda: clock.now,
        perf_counter_ns=lambda: int(clock.now * 1e9), sleep=sleep))
    latch = SimpleNamespace(latched=False)
    calls = []
    class Backend:
        _last_send_ns = 0
        def send_move_js_trajectory_point(self, q, **kwargs):
            calls.append(clock.now)
            assert q == [0.]*7
            near = scenario in ('delayed', 'estop') and clock.now >= .1
            return SimpleNamespace(q_rad=([.005] if near else [.023]) + [0.]*6, motion_status=1)
        def _checked_state(self):
            if scenario == 'estop': latch.latched = True
            near = scenario in ('delayed', 'estop')
            return SimpleNamespace(q_rad=([.005] if near else [.023]) + [0.]*6,
                                   motion_status=0 if scenario == 'delayed' and clock.now >= 1.3 else 1)
    args = dict(phase='go_ready', target_xyz=[0.]*3, max_vel=.12, max_accel=.18,
                traj_file=io.StringIO(), samples=np.zeros((1, 7)), require_reached=True)
    if scenario == 'delayed':
        assert sg._stream_segment(Backend(), latch, [0.]*7, [0.]*7, **args) == pytest.approx(.023)
        assert 1.3 <= clock.now < 1.35
        assert calls[-1] < .15  # No further move_js while waiting for motion_status.
    else:
        with pytest.raises(SafetyError) as error:
            sg._stream_segment(Backend(), latch, [0.]*7, [0.]*7, **args)
        if scenario == 'timeout':
            assert 'max_err_rad=0.023' in str(error.value)
            assert 'motion_status=1' in str(error.value)
            assert 2.5 <= clock.now < 2.55
        else:
            assert 'estop latched' in str(error.value) and clock.now < .2
    assert all(b-a >= .02 - 1e-9 for a,b in zip(calls,calls[1:]))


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
    assert np.linalg.norm(np.asarray(result['point_xyz_m']) - [-.3, .2, .006]) < .005
    assert abs(np.sin(result['tangent_yaw'])) < .1
    assert result['segmentation'] == 'green'
    assert abs(np.cos(result['grasp_yaw'] - result['tangent_yaw'])) < 1e-10


def test_green_cable_with_negative_depth_bias():
    import cv2
    from panda_cable_grasp.real_nero.perception_static import detect_cable
    hsv = np.full((100, 160, 3), (60, 80, 60), dtype=np.uint8)  # dark mat, formerly green
    cv2.line(hsv, (20, 50), (140, 50), (60, 220, 200), 9)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    depth = np.full((100, 160), 988, dtype=np.float32)
    intr = dict(width=160, height=100, fx=400, fy=400, cx=80, cy=50, model='none')
    transform = np.eye(4); transform[:3, 3] = [-.3, .2, -1.]
    result = detect_cable(bgr, depth, intr, transform, [-1, -1, 0], [1, 1, .45])
    assert result['segmentation'] == 'green'
    assert result['mask'][50, 25] and result['mask'][50, 135]
    assert not result['mask'][10, 10]
    assert 75 <= result['pixel_xy'][0] <= 85
    assert result['point_xyz_m'][2] == pytest.approx(.006)


@pytest.mark.parametrize('color', [(0, 255, 0), (0, 100, 255)])
def test_high_object_rejected_for_green_and_foreground(color):
    import cv2
    from panda_cable_grasp.real_nero.perception_static import detect_cable, PerceptionError
    bgr = np.zeros((100, 120, 3), dtype=np.uint8)
    cv2.line(bgr, (25, 50), (95, 50), color, 7)
    intr = dict(width=120, height=100, fx=400, fy=400, cx=60, cy=50, model='none')
    transform = np.eye(4); transform[:3, 3] = [-.3, .2, -.9]
    with pytest.raises(PerceptionError):
        detect_cable(bgr, np.full((100, 120), 1000), intr, transform, [-1, -1, 0], [1, 1, .45])


@pytest.mark.parametrize('model', ['none', 'brown_conrady', 'inverse_brown_conrady'])
def test_vectorized_rays_match_realsense(model):
    import pyrealsense2 as rs
    from panda_cable_grasp.real_nero.perception_static import _camera_rays
    intr = dict(fx=386.58, fy=386.18, cx=324.12, cy=239.06, model=model,
                coeffs=[-.053, .060, -.00048, -.00012, -.019])
    camera = rs.intrinsics()
    camera.width, camera.height = 640, 480
    camera.fx, camera.fy, camera.ppx, camera.ppy = intr['fx'], intr['fy'], intr['cx'], intr['cy']
    camera.model, camera.coeffs = getattr(rs.distortion, model), intr['coeffs']
    xs, ys = np.array([0, 100, 324, 639]), np.array([0, 400, 239, 479])
    expected = [rs.rs2_deproject_pixel_to_point(camera, [float(x), float(y)], 1.) for x, y in zip(xs, ys)]
    assert np.allclose(_camera_rays(xs, ys, intr), expected, atol=2e-6)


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
        def _checked_state(self): return state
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
