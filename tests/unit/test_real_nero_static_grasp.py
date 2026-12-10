import numpy as np
import pytest
import io
import dataclasses
from types import SimpleNamespace

from panda_cable_grasp.real_nero.config import load_config
from panda_cable_grasp.real_nero.ik import KinematicsError
from panda_cable_grasp.real_nero.safety import SafetyError
from panda_cable_grasp.real_nero.static_grasp import _ready_plan


def fake_kinematics(cfg, start, initial_z, dip):
    class Kin:
        lower=np.asarray(cfg.joint_min_rad)+cfg.joint_margin_rad
        upper=np.asarray(cfg.joint_max_rad)-cfg.joint_margin_rad
        def fk(self,q):
            progress=(start[0]-q[0])/.1
            z=initial_z+.08*progress-dip*np.sin(np.pi*progress)
            return np.array([-.3,.2,z]),np.eye(3)
        def solve(self,*args): raise KinematicsError('vertical lift unreachable')
    return Kin()


def test_high_ready_fallback_allows_safe_arc_if_lift_unreachable():
    cfg=load_config(); start=np.asarray(cfg.ready_pose_q_rad).copy(); start[0]+=.1
    kin=fake_kinematics(cfg,start,.115,.05)
    plan=_ready_plan(cfg,kin,start)
    assert len(plan)==1 and np.allclose(plan[0][0],cfg.ready_pose_q_rad)
    samples=plan[0][1]; heights=[kin.fk(q)[0][2] for q in samples]
    assert min(heights)<.115-.01 and min(heights)>=max(cfg.table_min_z_m+.03,.06)
    assert np.all(np.asarray(samples)>=cfg.joint_min_rad) and np.all(np.asarray(samples)<=cfg.joint_max_rad)


def test_ready_at_eight_centimeters_skips_ik():
    cfg=load_config(); start=np.asarray(cfg.ready_pose_q_rad).copy(); start[0]+=.1
    kin=fake_kinematics(cfg,start,.08,.01)
    def forbidden(*args,**kwargs): pytest.fail('high start must skip IK')
    kin.solve=forbidden
    assert len(_ready_plan(cfg,kin,start))==1


def test_ready_recovers_wrist_from_measured_outside_soft_limit(tmp_path):
    import time
    from panda_cable_grasp.real_nero import static_grasp as sg
    from panda_cable_grasp.real_nero.robot import MockNeroBackend
    from panda_cable_grasp.real_nero.safety import EstopLatch
    cfg=dataclasses.replace(load_config(),read_only=False)
    start=np.asarray(cfg.ready_pose_q_rad).copy(); start[6]=1.70
    class Kin:
        lower=np.asarray(cfg.joint_min_rad)+cfg.joint_margin_rad
        upper=np.asarray(cfg.joint_max_rad)-cfg.joint_margin_rad
        def fk(self,q): return np.array([-.3,.2,.2]),np.eye(3)
    samples=sg._ready_trajectory(cfg,Kin(),start)
    assert np.allclose(sg._ready_plan(cfg,Kin(),start)[0][1],samples)
    assert np.all(np.diff(samples[:,6])<=1e-12)
    assert samples[-1,6]==pytest.approx(cfg.ready_pose_q_rad[6])
    gov=sg._ReadySafetyGovernor(cfg,EstopLatch(tmp_path/'estop'))
    state=dataclasses.replace(MockNeroBackend().state(),q_rad=start.tolist(),host_mono_ns=time.perf_counter_ns())
    gov.check(state,read_only=False)
    for previous,target in zip(samples,samples[1:]):
        gov.trajectory_target(target,previous)
        gov.check(dataclasses.replace(state,q_rad=target.tolist(),host_mono_ns=time.perf_counter_ns()),read_only=False)
    inward=start.copy(); inward[6]-=.02
    outward=inward.copy(); outward[6]+=.001
    with pytest.raises(SafetyError,match='joint=7.*q_rad=.*limits='):
        gov.trajectory_target(outward,inward)
    outside=start.copy(); outside[6]+=.001
    with pytest.raises(SafetyError,match='joint=7.*q_rad=.*limits='):
        gov.check(dataclasses.replace(state,q_rad=outside.tolist(),host_mono_ns=time.perf_counter_ns()),read_only=False)
    too_far=start.copy(); too_far[6]=cfg.joint_max_rad[6]+.551
    with pytest.raises(SafetyError,match='joint=7.*q_rad=.*limits='): sg._ready_plan(cfg,Kin(),too_far)


@pytest.mark.parametrize('fault',['limit_errors','comm_errors'])
def test_ready_recovery_refuses_faulted_feedback(tmp_path,fault):
    import time
    from panda_cable_grasp.real_nero.static_grasp import _ReadySafetyGovernor
    from panda_cable_grasp.real_nero.robot import MockNeroBackend
    from panda_cable_grasp.real_nero.safety import EstopLatch
    cfg=dataclasses.replace(load_config(),read_only=False)
    state=MockNeroBackend().state(); q=list(cfg.ready_pose_q_rad); q[6]=1.70
    errors=[False]*7; errors[6]=True
    state=dataclasses.replace(state,q_rad=q,host_mono_ns=time.perf_counter_ns(),**{fault:errors})
    gov=_ReadySafetyGovernor(cfg,EstopLatch(tmp_path/'estop'))
    with pytest.raises(SafetyError,match='fault'): gov.check(state,read_only=False)
    assert gov.start_q is None


def test_high_ready_fallback_rejects_unsafe_clearance():
    cfg=load_config(); start=np.asarray(cfg.ready_pose_q_rad).copy(); start[0]+=.1
    with pytest.raises(SafetyError,match='high-start clearance'):
        _ready_plan(cfg,fake_kinematics(cfg,start,.115,.14),start)


def test_near_table_ready_fallback_still_rejects_descent():
    cfg=load_config(); start=np.asarray(cfg.ready_pose_q_rad).copy(); start[0]+=.1
    with pytest.raises(SafetyError,match='ascending'):
        _ready_plan(cfg,fake_kinematics(cfg,start,.05,.06),start)


@pytest.mark.parametrize('initial_z,allowed',[(.0599,False),(.06,True)])
def test_direct_ready_fallback_switches_at_six_centimeters(initial_z,allowed):
    cfg=load_config(); start=np.asarray(cfg.ready_pose_q_rad).copy(); start[0]+=.1
    kin=fake_kinematics(cfg,start,initial_z,.04)
    if allowed:
        heights=[kin.fk(q)[0][2] for q in _ready_plan(cfg,kin,start)[0][1]]
        assert min(heights)<initial_z and min(heights)>=max(cfg.table_min_z_m+.03,initial_z-.025)
    else:
        with pytest.raises(SafetyError,match='ascending'): _ready_plan(cfg,kin,start)


@pytest.mark.parametrize('phase,error,allowed',[
    ('go_ready',.031,True),('go_ready',.05,True),('go_ready',.0501,False),
    ('pre_grasp',.0149,True),('pre_grasp',.015,False),('pre_grasp',.031,False)])
def test_stream_arrival_tolerance_is_specific_to_ready(monkeypatch,phase,error,allowed):
    from panda_cable_grasp.real_nero import static_grasp as sg
    clock=SimpleNamespace(now=0.)
    monkeypatch.setattr(sg,'time',SimpleNamespace(monotonic=lambda:clock.now,
        perf_counter_ns=lambda:int(clock.now*1e9),sleep=lambda dt:setattr(clock,'now',clock.now+dt)))
    class Backend:
        _last_send_ns=0
        def send_move_js_trajectory_point(self,q,**kwargs): return self._checked_state()
        def _checked_state(self): return SimpleNamespace(q_rad=[error]+[0.]*6,motion_status=0,host_mono_ns=int(clock.now*1e9))
    args=dict(phase=phase,target_xyz=[0.]*3,max_vel=.2,max_accel=.3,
              traj_file=io.StringIO(),samples=np.zeros((1,7)),require_reached=True)
    if allowed:
        assert sg._stream_segment(Backend(),SimpleNamespace(latched=False),[0.]*7,[0.]*7,**args)==pytest.approx(error)
        assert clock.now<.1
    else:
        with pytest.raises(SafetyError,match='goal not reached'):
            sg._stream_segment(Backend(),SimpleNamespace(latched=False),[0.]*7,[0.]*7,**args)


def test_ready_tolerance_still_requires_stationary_fresh_feedback(monkeypatch):
    from panda_cable_grasp.real_nero import static_grasp as sg
    clock=SimpleNamespace(now=0.)
    monkeypatch.setattr(sg,'time',SimpleNamespace(monotonic=lambda:clock.now,
        perf_counter_ns=lambda:int(clock.now*1e9),sleep=lambda dt:setattr(clock,'now',clock.now+dt)))
    class Backend:
        _last_send_ns=0
        def send_move_js_trajectory_point(self,q,**kwargs): return self._checked_state()
        def _checked_state(self): return SimpleNamespace(q_rad=[.031]+[0.]*6,motion_status=1,host_mono_ns=100)
    with pytest.raises(SafetyError,match='goal not reached'):
        sg._stream_segment(Backend(),SimpleNamespace(latched=False),[0.]*7,[0.]*7,phase='go_ready',
            target_xyz=[0.]*3,max_vel=.2,max_accel=.3,traj_file=io.StringIO(),samples=np.zeros((1,7)),require_reached=True)


def test_ready_tolerance_allows_stable_advancing_feedback_with_sticky_status(monkeypatch):
    from panda_cable_grasp.real_nero import static_grasp as sg
    clock=SimpleNamespace(now=0.)
    monkeypatch.setattr(sg,'time',SimpleNamespace(monotonic=lambda:clock.now,
        perf_counter_ns=lambda:int(clock.now*1e9),sleep=lambda dt:setattr(clock,'now',clock.now+dt)))
    class Backend:
        _last_send_ns=0
        def send_move_js_trajectory_point(self,q,**kwargs): return self._checked_state()
        def _checked_state(self): return SimpleNamespace(q_rad=[.031]+[0.]*6,motion_status=1,host_mono_ns=int(clock.now*1e9))
    result=sg._stream_segment(Backend(),SimpleNamespace(latched=False),[0.]*7,[0.]*7,phase='go_ready',
        target_xyz=[0.]*3,max_vel=.2,max_accel=.3,traj_file=io.StringIO(),samples=np.zeros((1,7)),require_reached=True)
    assert result==pytest.approx(.031) and clock.now>=.15


@pytest.mark.parametrize('error,allowed',[(.031,True),(.049,True),(.051,False)])
def test_go_ready_segment_postcheck_uses_same_tolerance(monkeypatch,tmp_path,error,allowed):
    from panda_cable_grasp.real_nero import static_grasp as sg
    from panda_cable_grasp.real_nero.robot import MockNeroBackend
    cfg=dataclasses.replace(load_config(),estop_file=str(tmp_path/'stop'))
    start=list(cfg.ready_pose_q_rad); start[0]+=.08
    state=dataclasses.replace(MockNeroBackend().state(),q_rad=start,motion_status=0)
    class Kin:
        def __init__(self,cfg):
            self.lower=np.asarray(cfg.joint_min_rad)+cfg.joint_margin_rad
            self.upper=np.asarray(cfg.joint_max_rad)-cfg.joint_margin_rad
        def fk(self,q): return np.array([-.3,.2,.2]),np.eye(3)
    class Backend:
        def __init__(self,cfg,read_only): self.q=start.copy(); self._prepared=False; self._trajectory_motion_started=False; self.tx_frames=0
        def connect(self): pass
        def close(self): pass
        def set_governor(self,gov): pass
        def _checked_state(self,**kwargs): return dataclasses.replace(state,q_rad=self.q.copy())
        def prepare_streaming(self,q,**kwargs): self._prepared=True; return self._checked_state()
    monkeypatch.setattr('panda_cable_grasp.real_nero.ik.NeroKinematics',Kin)
    monkeypatch.setattr(sg,'RealNeroBackend',Backend)
    monkeypatch.setattr(sg,'read_initial',lambda backend:backend._checked_state())
    monkeypatch.setattr(sg,'_stationary_pair',lambda reader:reader())
    monkeypatch.setattr(sg,'_ready_plan',lambda cfg,kin,q:[(np.asarray(cfg.ready_pose_q_rad),np.asarray([q,cfg.ready_pose_q_rad]))])
    def stream(backend,latch,start_q,goal_q,**kwargs):
        backend.q=list(goal_q); backend.q[0]+=error
        return error
    monkeypatch.setattr(sg,'_stream_segment',stream)
    if allowed:
        assert sg.go_ready(cfg,confirm_fn=lambda _:True)['status']=='completed'
    else:
        with pytest.raises(SafetyError,match='ready segment did not reach target'):
            sg.go_ready(cfg,confirm_fn=lambda _:True)


def test_go_ready_reinterpolates_after_small_release_drift(monkeypatch,tmp_path):
    from panda_cable_grasp.real_nero import static_grasp as sg
    from panda_cable_grasp.real_nero.robot import MockNeroBackend
    cfg=dataclasses.replace(load_config(),estop_file=str(tmp_path/'stop'))
    start=list(cfg.ready_pose_q_rad); start[0]+=.08
    drifted=start.copy(); drifted[0]-=.002
    state=dataclasses.replace(MockNeroBackend().state(),q_rad=start,motion_status=0)
    clock=SimpleNamespace(now=0.)
    monkeypatch.setattr(sg,'time',SimpleNamespace(monotonic=lambda:clock.now,
        perf_counter_ns=lambda:int(clock.now*1e9),sleep=lambda dt:setattr(clock,'now',clock.now+dt)))
    class Kin:
        def __init__(self,cfg):
            self.lower=np.asarray(cfg.joint_min_rad)+cfg.joint_margin_rad
            self.upper=np.asarray(cfg.joint_max_rad)-cfg.joint_margin_rad
        def fk(self,q): return np.array([-.3,.2,.2]),np.eye(3)
    class Backend:
        def __init__(self,cfg,read_only):
            self.q=start.copy(); self._prepared=False; self._trajectory_motion_started=False; self.tx_frames=0
        def connect(self): pass
        def close(self): pass
        def set_governor(self,gov): self._governor=gov
        def _checked_state(self,**kwargs): return dataclasses.replace(state,q_rad=self.q.copy())
        def prepare_streaming(self,q,**kwargs): self._prepared=True; return self._checked_state()
        def set_gripper(self,*args): self.q=drifted.copy()
    monkeypatch.setattr('panda_cable_grasp.real_nero.ik.NeroKinematics',Kin)
    monkeypatch.setattr(sg,'RealNeroBackend',Backend)
    monkeypatch.setattr(sg,'read_initial',lambda backend:backend._checked_state())
    monkeypatch.setattr(sg,'_stationary_pair',lambda reader:reader())
    original_plan=sg._ready_plan
    calls=[]
    def plan(cfg,kin,q):
        calls.append(list(q))
        return original_plan(cfg,kin,q)
    monkeypatch.setattr(sg,'_ready_plan',plan)
    def stream(backend,latch,start_q,goal_q,**kwargs):
        samples=kwargs['samples']
        assert np.array_equal(samples[0],drifted)
        previous=start_q
        for target in samples:
            backend._governor.trajectory_target(target,previous)
            previous=target
        backend.q=list(goal_q)
        return 0.
    monkeypatch.setattr(sg,'_stream_segment',stream)
    assert sg.go_ready(cfg,open_gripper=True,confirm_fn=lambda _:True)['status']=='completed'
    assert len(calls)==1
