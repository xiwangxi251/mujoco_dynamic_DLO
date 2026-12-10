import numpy as np
import pytest

from panda_cable_grasp.real_nero.ik import NeroKinematics, KinematicsError, plan_joint_trajectory


@pytest.mark.parametrize('target', [[-.30, .20, .14], [-.29, .22, .16], [-.28, .24, .12]])
def test_topdown_ik(target):
    k = NeroKinematics()
    result = k.solve(k.cfg.ready_pose_q_rad, target, 2.8)
    assert result['position_error_m'] <= .005
    assert result['orientation_error_deg'] <= 5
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


def test_cubic_joint_trajectory():
    start = np.zeros(7); goal = np.linspace(-.3, .3, 7)
    q = plan_joint_trajectory(start, goal)
    assert np.allclose(q[0], start) and np.allclose(q[-1], goal)
    v = np.diff(q, axis=0) / .02
    a = np.diff(v, axis=0) / .02
    assert np.max(np.abs(v)) <= .15
    assert np.max(np.abs(a)) <= .20


def test_joint_trajectory_stays_within_exact_endpoints_at_float_boundary():
    start=np.array([2.0970656642262875,-.8866459577258584,.6090369957543924,
                    1.875995092817382,-2.175251180390817,.6906238540339369,-.3223471347095366])
    goal=np.array([1.5128080085646505,1.72,.68644673272376,.5868192290510283,
                   -2.1598602167225316,.5360754368753662,1.0016438709572235])
    samples=plan_joint_trajectory(start,goal,max_vel=.5,max_accel=1.)
    assert np.array_equal(samples[0],start) and np.array_equal(samples[-1],goal)
    assert np.all(samples>=np.minimum(start,goal)) and np.all(samples<=np.maximum(start,goal))
    assert np.max(np.abs(np.diff(samples,axis=0)/.02))<=.5+1e-10
    assert np.max(np.abs(np.diff(samples,n=2,axis=0)/.02**2))<=1.+1e-9


@pytest.mark.parametrize('max_vel,max_accel',[(.12,.18),(.095,.15),(.15,.20)])
def test_cubic_large_travel_respects_nominal_limits(max_vel, max_accel):
    start=np.zeros(7); goal=np.array([1.5,-1.5,.75,0.,0.,0.,0.])
    samples=plan_joint_trajectory(start,goal,max_vel=max_vel,max_accel=max_accel)
    assert np.allclose(samples[0],start) and np.allclose(samples[-1],goal)
    assert np.max(np.abs(np.diff(samples,axis=0)/.02)) <= max_vel
    assert np.max(np.abs(np.diff(samples,n=2,axis=0)/.02**2)) <= max_accel


@pytest.mark.parametrize('interval_ns',[12_000_000,19_000_000,20_000_000,23_000_000,180_000_000,350_000_000])
def test_ready_full_trajectory_with_timer_jitter(monkeypatch, tmp_path, interval_ns):
    import dataclasses
    import time
    from types import SimpleNamespace
    from panda_cable_grasp.real_nero import robot as robot_module
    from panda_cable_grasp.real_nero.config import load_config
    from panda_cable_grasp.real_nero.robot import RealNeroBackend, MockNeroBackend
    from panda_cable_grasp.real_nero.safety import EstopLatch
    from panda_cable_grasp.real_nero.static_grasp import _ReadySafetyGovernor
    cfg=dataclasses.replace(load_config(),read_only=False)
    goal=np.asarray(cfg.ready_pose_q_rad); start=goal.copy()
    start[0]=goal[0] + (1.5 if goal[0]+1.5 < cfg.joint_max_rad[0] else -1.5)
    samples=plan_joint_trajectory(start,goal,max_vel=min(.12,cfg.velocity_rad_s),
                                  max_accel=min(.18,cfg.acceleration_rad_s2))
    clock=SimpleNamespace(ns=1_000_000_000)
    monkeypatch.setattr(robot_module,'time',SimpleNamespace(perf_counter_ns=lambda:clock.ns,time_ns=time.time_ns))
    backend=RealNeroBackend(cfg,read_only=False)
    backend.set_governor(_ReadySafetyGovernor(cfg,EstopLatch(tmp_path/'stop')))
    backend._prepared=True; backend._previous=start.tolist(); backend._velocity=[0.]*7
    backend._last_send_ns=clock.ns; sent=[]
    backend.robot=SimpleNamespace(move_js=lambda q:sent.append(q))
    def state(**kwargs):
        return dataclasses.replace(MockNeroBackend().state(),q_rad=backend._previous.copy(),
                                   host_mono_ns=time.perf_counter_ns())
    monkeypatch.setattr(backend,'_checked_state',state)
    for target in samples[1:]:
        clock.ns+=interval_ns
        backend.send_move_js_trajectory_point(target.tolist(),max_vel=.20,max_accel=.30)
    assert len(sent)>715 and np.allclose(sent[-1],goal)
    assert not backend._governor.latch.latched


@pytest.mark.parametrize('late,should_pass',[(.003,True),(.18,True),(.26,False)])
def test_static_stream_waits_after_late_tick(monkeypatch,late,should_pass):
    import io
    from types import SimpleNamespace
    from panda_cable_grasp.real_nero import static_grasp as sg
    clock=SimpleNamespace(now=1., late=True)
    def sleep(dt):
        clock.now+=dt + (late if clock.late else 0.)
        clock.late=False
    monkeypatch.setattr(sg,'time',SimpleNamespace(monotonic=lambda:clock.now,
        perf_counter_ns=lambda:int(clock.now*1e9),time_ns=lambda:int(clock.now*1e9),sleep=sleep))
    class Backend:
        _last_send_ns=1_000_000_000
        def __init__(self): self.calls=[]; self.q=[0.]*7
        def send_move_js_trajectory_point(self,q,**kwargs):
            self.calls.append((clock.now,kwargs)); self._last_send_ns=int(clock.now*1e9); self.q=list(q)
            return SimpleNamespace(q_rad=self.q,tcp_pose_m_rad=[0.]*6,gripper_width_m=.07,motion_status=0)
        def _checked_state(self): return SimpleNamespace(q_rad=self.q,motion_status=0)
    backend=Backend(); samples=np.zeros((4,7)); samples[:,0]=[0.,.0001,.0002,.0003]
    args=dict(phase='test',target_xyz=[0.]*3,max_vel=.12,max_accel=.18,
              traj_file=io.StringIO(),samples=samples,require_reached=True)
    if not should_pass:
        with pytest.raises(sg.SafetyError,match='deadline missed'):
            sg._stream_segment(backend,SimpleNamespace(latched=False),samples[0],samples[-1],**args)
        assert not backend.calls
        return
    sg._stream_segment(backend,SimpleNamespace(latched=False),samples[0],samples[-1],**args)
    times=[x[0] for x in backend.calls[:3]]
    assert all(b-a >= .019-1e-9 for a,b in zip(times,times[1:]))
    assert backend.calls[0][1]['max_vel']==pytest.approx(.20)
    assert backend.calls[0][1]['max_accel']==pytest.approx(.30)


def test_static_stream_relative_timing_does_not_accumulate_drift(monkeypatch):
    import io
    from types import SimpleNamespace
    from panda_cable_grasp.real_nero import static_grasp as sg
    clock=SimpleNamespace(now=1.)
    monkeypatch.setattr(sg,'time',SimpleNamespace(monotonic=lambda:clock.now,
        perf_counter_ns=lambda:int(clock.now*1e9),time_ns=lambda:int(clock.now*1e9),
        sleep=lambda dt:setattr(clock,'now',clock.now+dt)))
    class Backend:
        _last_send_ns=1_000_000_000
        def __init__(self): self.calls=[]; self.q=[0.]*7
        def send_move_js_trajectory_point(self,q,**kwargs):
            self.calls.append(clock.now); self._last_send_ns=int(clock.now*1e9); self.q=list(q)
            clock.now+=.025
            return SimpleNamespace(q_rad=self.q,tcp_pose_m_rad=[0.]*6,gripper_width_m=.07,motion_status=0)
        def _checked_state(self): return SimpleNamespace(q_rad=self.q,motion_status=0)
    backend=Backend(); samples=np.zeros((41,7)); samples[:,0]=np.arange(41)*.0001
    sg._stream_segment(backend,SimpleNamespace(latched=False),samples[0],samples[-1],phase='test',
        target_xyz=[0.]*3,max_vel=.12,max_accel=.18,traj_file=io.StringIO(),samples=samples,require_reached=True)
    assert len(backend.calls)>=40 and backend.calls[39]-backend.calls[0]>1.5


@pytest.mark.parametrize('drift,advance,allowed',[(.009,True,True),(.011,True,False),(0.,False,False)])
def test_stationarity_requires_fresh_feedback_and_small_joint_drift(monkeypatch,drift,advance,allowed):
    import dataclasses
    import itertools
    from types import SimpleNamespace
    from panda_cable_grasp.real_nero import static_grasp as sg
    from panda_cable_grasp.real_nero.robot import MockNeroBackend
    initial=MockNeroBackend().state(); q=initial.q_rad.copy(); q[0]+=drift
    second=dataclasses.replace(initial,q_rad=q,host_mono_ns=initial.host_mono_ns+int(advance),motion_status=1)
    samples=itertools.chain([initial],itertools.repeat(second))
    clock=SimpleNamespace(now=0.)
    monkeypatch.setattr(sg,'time',SimpleNamespace(monotonic=lambda:clock.now,
        sleep=lambda dt:setattr(clock,'now',clock.now+dt)))
    if allowed:
        assert sg._stationary_pair(lambda:next(samples)) is second
    else:
        with pytest.raises(sg.SafetyError,match='stationary'):
            sg._stationary_pair(lambda:next(samples))


def test_stationarity_retries_until_feedback_advances(monkeypatch):
    import dataclasses
    from types import SimpleNamespace
    from panda_cable_grasp.real_nero import static_grasp as sg
    from panda_cable_grasp.real_nero.robot import MockNeroBackend
    first=MockNeroBackend().state()
    fresh=dataclasses.replace(first,host_mono_ns=first.host_mono_ns+1)
    samples=iter([first,first,fresh]); clock=SimpleNamespace(now=0.)
    monkeypatch.setattr(sg,'time',SimpleNamespace(monotonic=lambda:clock.now,
        sleep=lambda dt:setattr(clock,'now',clock.now+dt)))
    assert sg._stationary_pair(lambda:next(samples)) is fresh
    assert clock.now==pytest.approx(.17)


def test_stationarity_uses_joint_packets_and_reports_failure(monkeypatch):
    import dataclasses, itertools
    from types import SimpleNamespace
    from panda_cable_grasp.real_nero import static_grasp as sg
    from panda_cable_grasp.real_nero.robot import MockNeroBackend
    first=dataclasses.replace(MockNeroBackend().state(), joint_mono_ns=100)
    fresh=dataclasses.replace(first, joint_mono_ns=101)
    clock=SimpleNamespace(now=0.)
    monkeypatch.setattr(sg,'time',SimpleNamespace(monotonic=lambda:clock.now,
        sleep=lambda dt:setattr(clock,'now',clock.now+dt)))
    samples=iter([first,fresh])
    assert sg._stationary_pair(lambda:next(samples)) is fresh
    with pytest.raises(sg.SafetyError,match='timeout'):
        sg._stationary_pair(lambda:first)
    moved=dataclasses.replace(fresh,q_rad=[.02]+fresh.q_rad[1:])
    samples=iter([first,moved])
    with pytest.raises(sg.SafetyError,match='max_joint_delta=0.02'):
        sg._stationary_pair(lambda:next(samples))


@pytest.mark.parametrize('side',[-1,1])
def test_ready_recovers_small_limit_overshoot_and_rejects_outward(tmp_path, side):
    from panda_cable_grasp.real_nero.static_grasp import _ready_trajectory, _ReadySafetyGovernor
    from panda_cable_grasp.real_nero.safety import SafetyError, EstopLatch
    from panda_cable_grasp.real_nero.config import load_config
    cfg=load_config()
    class Kin:
        lower=np.asarray(cfg.joint_min_rad)+cfg.joint_margin_rad
        upper=np.asarray(cfg.joint_max_rad)-cfg.joint_margin_rad
        def fk(self,q): return np.array([0.,0.,.2]),np.eye(3)
    start=np.asarray(cfg.ready_pose_q_rad).copy()
    start[0]=(cfg.joint_min_rad[0]-.05 if side<0 else cfg.joint_max_rad[0]+.05)
    samples=_ready_trajectory(cfg,Kin(),start)
    assert np.all(np.diff(samples[:,0])*side <= 1e-12)
    gov=_ReadySafetyGovernor(cfg,EstopLatch(tmp_path/'stop'))
    gov.trajectory_target(samples[1],samples[0])
    outward=start.copy(); outward[0]+=side*.001
    with pytest.raises(SafetyError,match='joint=1.*q_rad=.*limits='):
        gov.trajectory_target(outward,start)
    start[0]+=side*.501
    with pytest.raises(SafetyError,match='joint=1.*q_rad=.*limits='):
        _ready_trajectory(cfg,Kin(),start)


def test_ready_allows_nominal_speed_after_delayed_tick(monkeypatch,tmp_path):
    import dataclasses
    import time
    from types import SimpleNamespace
    from panda_cable_grasp.real_nero.config import load_config
    from panda_cable_grasp.real_nero.robot import RealNeroBackend, MockNeroBackend
    from panda_cable_grasp.real_nero.safety import EstopLatch
    from panda_cable_grasp.real_nero.static_grasp import _ReadySafetyGovernor
    cfg=dataclasses.replace(load_config(),read_only=False)
    backend=RealNeroBackend(cfg,read_only=False)
    backend.set_governor(_ReadySafetyGovernor(cfg,EstopLatch(tmp_path/'stop')))
    start=list(cfg.ready_pose_q_rad); start[0]+=.1
    backend._prepared=True; backend._previous=start.copy(); backend._velocity=[-cfg.velocity_rad_s]+[0.]*6
    backend._last_send_ns=time.perf_counter_ns()-23_000_000
    sent=[]; backend.robot=SimpleNamespace(move_js=lambda q:sent.append(q))
    state=dataclasses.replace(MockNeroBackend().state(),q_rad=start)
    monkeypatch.setattr(backend,'_checked_state',lambda **kwargs:state)
    target=start.copy(); target[0]-=cfg.velocity_rad_s*.02
    backend.send_move_js_trajectory_point(target,max_vel=.2,max_accel=.3)
    assert sent==[target]


@pytest.mark.parametrize('interval_ns,allowed',[(7_000_000,False),(12_000_000,True),
                                               (180_000_000,True),(351_000_000,False)])
def test_trajectory_interval_boundaries_with_fresh_feedback(monkeypatch,tmp_path,interval_ns,allowed):
    import dataclasses
    import time
    from types import SimpleNamespace
    from panda_cable_grasp.real_nero import robot as module
    from panda_cable_grasp.real_nero.config import load_config
    from panda_cable_grasp.real_nero.robot import RealNeroBackend, MockNeroBackend
    from panda_cable_grasp.real_nero.safety import SafetyGovernor, EstopLatch
    cfg=dataclasses.replace(load_config(),read_only=False)
    state=dataclasses.replace(MockNeroBackend().state(),q_rad=list(cfg.ready_pose_q_rad),host_mono_ns=time.perf_counter_ns())
    now=state.host_mono_ns
    monkeypatch.setattr(module,'time',SimpleNamespace(perf_counter_ns=lambda:now))
    backend=RealNeroBackend(cfg,read_only=False); backend.set_governor(SafetyGovernor(cfg,EstopLatch(tmp_path/'stop')))
    backend._prepared=True; backend._previous=state.q_rad.copy(); backend._velocity=[0.]*7
    backend._last_send_ns=now-interval_ns; sent=[]
    backend.robot=SimpleNamespace(move_js=lambda q:sent.append(q))
    monkeypatch.setattr(backend,'_checked_state',lambda **kwargs:state)
    if allowed:
        backend.send_move_js_trajectory_point(state.q_rad)
        assert sent==[state.q_rad]
    else:
        with pytest.raises(RuntimeError,match='invalid streaming interval'):
            backend.send_move_js_trajectory_point(state.q_rad)
        assert not sent


@pytest.mark.parametrize('ready',[False,True])
@pytest.mark.parametrize('error,allowed',[(.24,True),(.26,False)])
def test_trajectory_tracking_threshold(monkeypatch,tmp_path,ready,error,allowed):
    import dataclasses
    import time
    from types import SimpleNamespace
    from panda_cable_grasp.real_nero.config import load_config
    from panda_cable_grasp.real_nero.robot import RealNeroBackend, MockNeroBackend
    from panda_cable_grasp.real_nero.safety import SafetyGovernor, EstopLatch
    from panda_cable_grasp.real_nero.static_grasp import _ReadySafetyGovernor
    cfg=dataclasses.replace(load_config(),read_only=False); latch=EstopLatch(tmp_path/'stop')
    backend=RealNeroBackend(cfg,read_only=False)
    backend.set_governor((_ReadySafetyGovernor if ready else SafetyGovernor)(cfg,latch))
    backend._prepared=True; backend._trajectory_motion_started=True
    backend._previous=list(cfg.ready_pose_q_rad); backend._velocity=[0.]*7
    backend._last_send_ns=time.perf_counter_ns()-20_000_000; sent=[]
    backend.robot=SimpleNamespace(move_js=lambda q:sent.append(q))
    q=backend._previous.copy(); q[0]+=error
    state=dataclasses.replace(MockNeroBackend().state(),q_rad=q)
    monkeypatch.setattr(backend,'_checked_state',lambda **kwargs:state)
    if allowed:
        backend.send_move_js_trajectory_point(backend._previous,tracking_tol=.06)
        assert sent and not latch.latched
    else:
        with pytest.raises(RuntimeError,match='tracking error'):
            backend.send_move_js_trajectory_point(backend._previous,tracking_tol=.06)
        assert not sent and latch.latched


def test_ready_pose_fk_and_trajectory_checks():
    from panda_cable_grasp.real_nero.static_grasp import _ready_trajectory
    from panda_cable_grasp.real_nero.safety import SafetyError
    k = NeroKinematics(); cfg = k.cfg
    point, rotation = k.fk(cfg.ready_pose_q_rad)
    assert np.allclose(point, [-.225, .169, .245], atol=.002)
    assert np.degrees(np.arccos(np.clip(rotation[2, 0], -1., 1.))) < 2.
    assert np.min(np.minimum(np.asarray(cfg.ready_pose_q_rad)-cfg.joint_min_rad,
                             np.asarray(cfg.joint_max_rad)-cfg.ready_pose_q_rad)) >= .15
    start = np.asarray(cfg.ready_pose_q_rad).copy(); start[0] += .03
    samples = _ready_trajectory(cfg, k, start)
    assert np.allclose(samples[-1], cfg.ready_pose_q_rad)
    assert np.max(np.abs(np.diff(samples, axis=0)/.02)) <= .75
    assert np.max(np.abs(np.diff(samples, n=2, axis=0)/.02**2)) <= 1.80
    start[0] = cfg.joint_max_rad[0] + .551
    with pytest.raises(SafetyError, match='physical joint limit'): _ready_trajectory(cfg, k, start)
    class UnsafeInterior:
        lower, upper = k.lower, k.upper
        def fk(self, q):
            point, rotation = k.fk(q)
            if .005 < q[0] - cfg.ready_pose_q_rad[0] < .025: point[2] = cfg.table_min_z_m - .001
            return point, rotation
    start[0] = cfg.ready_pose_q_rad[0] + .03
    with pytest.raises(SafetyError, match='workspace'): _ready_trajectory(cfg, UnsafeInterior(), start)


def test_ready_trajectory_allows_xy_and_high_but_not_bad_height():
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
    for case in ('xy','high','endpoint'):
        assert len(_ready_trajectory(cfg,Interior(case),start))>2
    with pytest.raises(SafetyError): _ready_trajectory(cfg,Interior('low'),start)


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
    _ReadySafetyGovernor(cfg,latch).workspace([0.,.2,.651,0.,0.,0.])
    with pytest.raises(SafetyError): _ReadySafetyGovernor(cfg,latch).workspace([0.,.2,cfg.table_min_z_m-.001,0.,0.,0.])


def test_go_ready_outside_box_near_hardware_limit_uses_backend_checks(monkeypatch, tmp_path):
    import dataclasses
    import time
    from types import SimpleNamespace
    from panda_cable_grasp.real_nero import static_grasp as sg
    from panda_cable_grasp.real_nero.config import load_config
    from panda_cable_grasp.real_nero.robot import RealNeroBackend, MockNeroBackend
    cfg = dataclasses.replace(load_config(), estop_file=str(tmp_path/'estop'))
    start = list(cfg.ready_pose_q_rad); start[0] = cfg.joint_max_rad[0] - .005
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(sg, 'time', SimpleNamespace(monotonic=lambda:clock.now,
        perf_counter_ns=time.perf_counter_ns, sleep=lambda dt:setattr(clock,'now',clock.now+dt)))
    sent = []; opened = []
    class Kin:
        def __init__(self, cfg):
            self.lower=np.asarray(cfg.joint_min_rad)+cfg.joint_margin_rad
            self.upper=np.asarray(cfg.joint_max_rad)-cfg.joint_margin_rad
        def fk(self, q): return np.array([-.08,.55,.70]), np.eye(3)
    class FakeArm:
        def __init__(self, backend): self.backend=backend
        def set_auto_set_motion_mode_enabled(self, value): pass
        def set_speed_percent(self, value): pass
        def set_motion_mode(self, value): pass
        def move_js(self, q): self.backend.q=list(q); sent.append(list(q))
        def disconnect(self): pass
    class FakeEffector:
        def move_gripper_m(self, width, force): opened.append((width,force))
    class Backend(RealNeroBackend):
        def __init__(self, cfg, read_only):
            super().__init__(cfg, read_only); self.q=start.copy()
        def connect(self): self.robot=FakeArm(self); self.effector=FakeEffector()
        def state(self):
            return dataclasses.replace(MockNeroBackend().state(), q_rad=self.q.copy(),
                tcp_pose_m_rad=[-.08,.55,.70,0.,0.,0.], arm_status='NORMAL',
                ctrl_mode='CAN_CTRL', motion_status=1)
    monkeypatch.setattr(sg, 'RealNeroBackend', Backend)
    monkeypatch.setattr('panda_cable_grasp.real_nero.ik.NeroKinematics', Kin)
    monkeypatch.setattr(sg, 'read_initial', lambda backend: backend.state())
    def stream(backend, latch, start_q, goal_q, **kwargs):
        for q in kwargs['samples'][1:]:
            backend._last_send_ns=time.perf_counter_ns()-20_000_000
            backend.send_move_js_trajectory_point(q.tolist(), max_vel=.2, max_accel=.3)
        return 0.
    monkeypatch.setattr(sg, '_stream_segment', stream)
    result=sg.go_ready(cfg, open_gripper=True, confirm_fn=lambda _:True)
    assert result['status']=='completed' and opened
    assert np.allclose(sent[-1],cfg.ready_pose_q_rad)
    assert not (tmp_path/'estop').exists()


def test_ready_low_start_and_physical_limit_rejected(tmp_path):
    import dataclasses
    from panda_cable_grasp.real_nero.static_grasp import _ready_trajectory, _ReadySafetyGovernor
    from panda_cable_grasp.real_nero.safety import SafetyError, EstopLatch
    k=NeroKinematics(); cfg=k.cfg; start=np.asarray(cfg.ready_pose_q_rad).copy(); start[0]+=.03
    class Low:
        lower, upper = k.lower, k.upper
        def fk(self,q):
            return np.array([0.,0.,cfg.table_min_z_m + .005 - .003 * (start[0]-q[0])/.03]),np.eye(3)
    with pytest.raises(SafetyError,match='descends'): _ready_trajectory(cfg,Low(),start)
    governor=_ReadySafetyGovernor(dataclasses.replace(cfg,read_only=False),EstopLatch(tmp_path/'stop'))
    target=start.copy(); target[0]=cfg.joint_max_rad[0]+.001
    with pytest.raises(SafetyError,match='physical joint limit'): governor.trajectory_target(target,start)
    target=start.copy(); target[0]+=.001
    with pytest.raises(SafetyError,match='toward ready'): governor.trajectory_target(target,start)


@pytest.mark.parametrize('motion_started', [False, True])
def test_ready_tracking_failure_latches_only_after_motion(tmp_path, monkeypatch, motion_started):
    import dataclasses
    import time
    from panda_cable_grasp.real_nero.config import load_config
    from panda_cable_grasp.real_nero.robot import RealNeroBackend, MockNeroBackend
    from panda_cable_grasp.real_nero.safety import EstopLatch
    from panda_cable_grasp.real_nero.static_grasp import _ReadySafetyGovernor
    cfg=dataclasses.replace(load_config(), read_only=False)
    latch=EstopLatch(tmp_path/'stop')
    backend=RealNeroBackend(cfg,read_only=False)
    backend.set_governor(_ReadySafetyGovernor(cfg,latch))
    backend._prepared=True; backend._trajectory_motion_started=motion_started
    backend._previous=list(cfg.ready_pose_q_rad); backend._previous[0]+=.3
    backend._velocity=[0.]*7; backend._last_send_ns=time.perf_counter_ns()-20_000_000
    state=dataclasses.replace(MockNeroBackend().state(),q_rad=list(cfg.ready_pose_q_rad))
    monkeypatch.setattr(backend,'_checked_state',lambda **kwargs:state)
    with pytest.raises(RuntimeError,match='tracking error'):
        backend.send_move_js_trajectory_point(backend._previous)
    assert latch.latched is motion_started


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
        def __init__(self, cfg, read_only):
            if not read_only: assert cfg.speed_percent == 55
            self.read_only=read_only; self._prepared=False; self.tx_frames=0; self.q=start.copy()
        def connect(self): events.append(('connect',self.read_only))
        def close(self): events.append(('close',self.read_only))
        def set_governor(self, gov): self.gov=gov
        def prepare_streaming(self, q, **kw):
            assert kw['allow_confirmation_drift'] and kw['claim_idle_ethernet']
            self._prepared=True; events.append('prepare'); return state
        def set_gripper(self, width, force): events.append(('gripper',width,force))
        def _checked_state(self): return dataclasses.replace(state,q_rad=self.q.copy())
    monkeypatch.setattr(sg, 'RealNeroBackend', Backend)
    monkeypatch.setattr(sg, 'read_initial', lambda backend: backend._checked_state())
    monkeypatch.setattr(sg, '_stationary_pair', lambda reader:reader())
    monkeypatch.setattr(sg.sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr(cli, 'confirm_operator', lambda _: events.append('confirm'))
    def stream(backend, latch, start_q, goal_q, **kw):
        assert not latch.latched and kw['require_reached']
        assert np.allclose(kw['samples'][0], start_q) and np.allclose(kw['samples'][-1], goal_q)
        assert kw['max_vel']==.75 and kw['max_accel']==1.8
        backend.q=list(goal_q)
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


@pytest.mark.parametrize('start_z,ik_available,expected',[
        (.02,True,['lift','open','ready']),(.08,True,['open','ready']),
    (.14,True,['open','ready']),(.02,False,['ready','open']),
        (.08,False,['open','ready']),(.08,'second',['open','ready']),
    (.02,'bad_feedback',['lift','hold']),(.02,'servo_error',['lift','open','ready'])])
def test_go_ready_low_lift_release_order_and_speed(monkeypatch,tmp_path,start_z,ik_available,expected):
    import dataclasses
    from types import SimpleNamespace
    from panda_cable_grasp.real_nero import static_grasp as sg
    from panda_cable_grasp.real_nero.config import load_config
    from panda_cable_grasp.real_nero.robot import MockNeroBackend
    from panda_cable_grasp.real_nero.ik import KinematicsError
    cfg=dataclasses.replace(load_config(),estop_file=str(tmp_path/'stop'))
    ready=np.asarray(cfg.ready_pose_q_rad); lift=ready.copy(); lift[0]+=.10
    start=lift.copy(); start[0]+=(.12-start_z)/1.3
    events=[]; clock=SimpleNamespace(now=0.)
    monkeypatch.setattr(sg,'time',SimpleNamespace(monotonic=lambda:clock.now,
        perf_counter_ns=lambda:int(clock.now*1e9),sleep=lambda dt:setattr(clock,'now',clock.now+dt)))
    class Kin:
        def __init__(self,cfg):
            self.lower=np.asarray(cfg.joint_min_rad)+cfg.joint_margin_rad
            self.upper=np.asarray(cfg.joint_max_rad)-cfg.joint_margin_rad
        def fk(self,q): return np.array([-.30,.20,.12-1.3*(q[0]-lift[0])]),np.eye(3)
        def solve(self,q,target,yaw):
            if not ik_available or (ik_available=='second' and abs(yaw)<1e-9): raise KinematicsError('no solution')
            assert target==pytest.approx([-.30,.20,.12])
            return {'q_rad':lift.tolist()}
    class Backend:
        def __init__(self,cfg,read_only):
            self.q=start.tolist(); self._prepared=False; self._trajectory_motion_started=False; self.tx_frames=0
            if not read_only: assert cfg.speed_percent==55
        def connect(self): pass
        def close(self): pass
        def set_governor(self,gov): self.gov=gov
        def state(self):
            xyz=Kin(cfg).fk(self.q)[0]
            if ik_available=='bad_feedback' and np.allclose(self.q,lift): xyz[2]=.099
            if ik_available=='servo_error' and np.allclose(self.q,lift): xyz[2]=.117
            return dataclasses.replace(MockNeroBackend().state(),q_rad=self.q.copy(),
                tcp_pose_m_rad=[*xyz,0.,0.,0.],motion_status=0)
        def _checked_state(self,**kwargs): return self.state()
        def prepare_streaming(self,q,**kwargs): self._prepared=True; return self.state()
        def set_gripper(self,*args): events.append('open')
        def try_measured_hold(self): events.append('hold')
    monkeypatch.setattr(sg,'RealNeroBackend',Backend)
    monkeypatch.setattr('panda_cable_grasp.real_nero.ik.NeroKinematics',Kin)
    monkeypatch.setattr(sg,'read_initial',lambda backend:backend.state())
    monkeypatch.setattr(sg,'_stationary_pair',lambda reader:reader())
    def stream(backend,latch,start_q,goal_q,**kw):
        assert kw['max_vel']==.75 and kw['max_accel']==1.8
        assert all(Kin(cfg).fk(q)[0][2]>=cfg.table_min_z_m for q in kw['samples'])
        previous=np.asarray(start_q)
        for point in kw['samples'][1:]:
            backend.gov.trajectory_target(point,previous); previous=point
        backend.q=list(goal_q)
        backend._trajectory_motion_started=True
        events.append('ready' if np.allclose(goal_q,ready) else 'lift')
        return .002
    monkeypatch.setattr(sg,'_stream_segment',stream)
    if ik_available=='bad_feedback':
        with pytest.raises(sg.SafetyError,match='lift clearance.*fk_z=.*tcp_z='):
            sg.go_ready(cfg,open_gripper=True,confirm_fn=lambda _:True)
        assert events==expected and (tmp_path/'stop').exists()
    else:
        result=sg.go_ready(cfg,open_gripper=True,confirm_fn=lambda _:True)
        assert result['status']=='completed' and events==expected
        assert not (tmp_path/'stop').exists()


def test_low_ready_fallback_rejects_downward_path():
    from panda_cable_grasp.real_nero import static_grasp as sg
    k=NeroKinematics(); cfg=k.cfg; start=np.asarray(cfg.ready_pose_q_rad).copy(); start[0]+=.10
    class Unsafe:
        lower,upper=k.lower,k.upper
        def fk(self,q):
            blend=(start[0]-q[0])/.10
            return np.array([-.3,.2,.04+.15*blend-.08*np.sin(np.pi*blend)]),np.eye(3)
    with pytest.raises(sg.SafetyError,match='ascending'):
        sg._ready_plan(cfg,Unsafe(),start)


def test_real_kinematics_ready_plan_from_low_pose():
    from panda_cable_grasp.real_nero.static_grasp import _ready_plan
    k=NeroKinematics(); cfg=k.cfg
    start=k.solve(cfg.ready_pose_q_rad,[-.30,.20,.08],2.8)['q_rad']
    plan=_ready_plan(cfg,k,start)
    assert len(plan) in (1,2)
    for _,samples in plan:
        assert all(k.fk(q)[0][2]>=cfg.table_min_z_m for q in samples)
    if len(plan)==2:
        assert k.fk(plan[0][0])[0][2]>=.115
    assert np.allclose(plan[-1][0],cfg.ready_pose_q_rad)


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


def test_go_ready_rejects_motion_before_writable_connection(monkeypatch,tmp_path):
    import dataclasses
    from panda_cable_grasp.real_nero import static_grasp as sg
    from panda_cable_grasp.real_nero.config import load_config
    from panda_cable_grasp.real_nero.robot import MockNeroBackend
    cfg=dataclasses.replace(load_config(),estop_file=str(tmp_path/'stop'))
    state=MockNeroBackend().state(); q=state.q_rad.copy(); q[0]+=.011
    states=iter([state,dataclasses.replace(state,q_rad=q,host_mono_ns=state.host_mono_ns+1,motion_status=1)])
    class Backend:
        def __init__(self,cfg,read_only): assert read_only
        def connect(self): pass
        def close(self): pass
    monkeypatch.setattr(sg,'RealNeroBackend',Backend)
    monkeypatch.setattr(sg,'read_initial',lambda _:next(states))
    monkeypatch.setattr(sg.time,'sleep',lambda _:None)
    with pytest.raises(sg.SafetyError,match='stationary'):
        sg.go_ready(cfg,confirm_fn=lambda _:True)
    assert not (tmp_path/'stop').exists()


def test_sticky_ethernet_handoff_requires_explicit_ready_mode(monkeypatch,tmp_path):
    import dataclasses
    from types import SimpleNamespace
    from panda_cable_grasp.real_nero.config import load_config
    from panda_cable_grasp.real_nero.robot import RealNeroBackend, MockNeroBackend
    from panda_cable_grasp.real_nero.safety import EstopLatch
    from panda_cable_grasp.real_nero.static_grasp import _ReadySafetyGovernor
    cfg=dataclasses.replace(load_config(),read_only=False)
    backend=RealNeroBackend(cfg,read_only=False); backend.robot=SimpleNamespace()
    backend.set_governor(_ReadySafetyGovernor(cfg,EstopLatch(tmp_path/'stop')))
    state=dataclasses.replace(MockNeroBackend().state(),q_rad=list(cfg.ready_pose_q_rad),
                              ctrl_mode='ETHERNET_CONTROL_MODE',arm_status='NORMAL',motion_status=1)
    monkeypatch.setattr(backend,'state',lambda:state)
    with pytest.raises(RuntimeError,match='stationary'):
        backend._checked_state(allow_idle_ethernet=True)
    assert backend._checked_state(allow_idle_ethernet=True,allow_sticky_motion_status=True) is state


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
        def _checked_state(self): return dataclasses.replace(current,q_rad=getattr(self,'goal',current.q_rad))
        def try_measured_hold(self): sent.append('hold')
    monkeypatch.setattr(sg,'NeroKinematics',Kin)
    monkeypatch.setattr('panda_cable_grasp.real_nero.ik.NeroKinematics',Kin)
    monkeypatch.setattr(sg,'RealNeroBackend',Backend)
    monkeypatch.setattr(sg,'read_initial',lambda backend:current if backend._prepared else initial)
    monkeypatch.setattr(sg,'_stationary_pair',lambda reader:reader())
    monkeypatch.setattr(sg,'_ready_trajectory',lambda cfg,kin,start,*,goal=None,vertical=False:
                        np.asarray([start,cfg.ready_pose_q_rad if goal is None else goal]))
    def stream(backend,latch,start,goal,**kwargs):
        sent.append(list(start)); backend.goal=list(goal); return 0.
    monkeypatch.setattr(sg,'_stream_segment',stream)
    if allowed:
        result=sg.go_ready(cfg,confirm_fn=lambda _:True)
        assert result['status']=='completed' and sent==[moved]
    else:
        with pytest.raises(SafetyError,match='pose drift'): sg.go_ready(cfg,confirm_fn=lambda _:True)
        assert sent==[] and not (tmp_path/'estop').exists()


@pytest.mark.parametrize('drift,allowed', [(.005, True), (.035, True), (.04, True), (.045, False)])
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
        def __init__(self, cfg, read_only): self._prepared=False; self.tx_frames=0; self.released=False
        def connect(self): pass
        def close(self): pass
        def set_governor(self, gov): pass
        def prepare_streaming(self, q, **kwargs): self._prepared=True; return initial
        def set_gripper(self, *args): self.released=True; events.append('open')
        def _checked_state(self):
            return dataclasses.replace(initial, q_rad=getattr(self,'goal',released_q if self.released else initial.q_rad), motion_status=0 if clock.now >= .6 else 1)
        def try_measured_hold(self): events.append('hold')
    monkeypatch.setattr(sg, 'RealNeroBackend', Backend)
    monkeypatch.setattr(sg, 'read_initial', lambda _:initial)
    monkeypatch.setattr(sg, '_stationary_pair', lambda reader:reader())
    monkeypatch.setattr(sg.sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr(cli, 'confirm_operator', lambda _: None)
    def stream(backend, latch, start, goal, **kwargs):
        events.append(('start', list(start)))
        assert np.allclose(kwargs['samples'][0], released_q)
        backend.goal=list(goal)
        return 0.
    monkeypatch.setattr(sg, '_stream_segment', stream)
    if allowed:
        result=sg.go_ready(cfg, open_gripper=True)
        assert result['status']=='completed' and ('start', released_q) in events
        assert .5 <= clock.now <= 1.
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


def test_ready_settle_accepts_fresh_stationary_sticky_status(monkeypatch):
    import io
    from types import SimpleNamespace
    from panda_cable_grasp.real_nero import static_grasp as sg
    clock=SimpleNamespace(now=1.)
    monkeypatch.setattr(sg,'time',SimpleNamespace(monotonic=lambda:clock.now,
        perf_counter_ns=lambda:int(clock.now*1e9),time_ns=lambda:int(clock.now*1e9),
        sleep=lambda dt:setattr(clock,'now',clock.now+dt)))
    class Backend:
        _last_send_ns=0
        def send_move_js_trajectory_point(self,q,**kwargs):
            return SimpleNamespace(q_rad=list(q),motion_status=1)
        def _checked_state(self):
            return SimpleNamespace(q_rad=[0.]*7,motion_status=1,host_mono_ns=int(clock.now*1e9))
    assert sg._stream_segment(Backend(),SimpleNamespace(latched=False),[0.]*7,[0.]*7,phase='go_ready',
        target_xyz=[0.]*3,max_vel=.35,max_accel=.8,traj_file=io.StringIO(),samples=np.zeros((1,7)),require_reached=True)==0.
    assert clock.now>=1.15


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
    if case == 'velocity': target[0] += .5
    if case == 'acceleration': target[0] += .002
    if case == 'margin': target[0] = cfg.joint_max_rad[0]
    if case == 'tracking': backend._previous[0] += .3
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
