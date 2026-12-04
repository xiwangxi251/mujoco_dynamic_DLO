import dataclasses
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from panda_cable_grasp.real_nero.config import load_config
from panda_cable_grasp.real_nero.dynamic_grasp import DynamicGraspConfig, solve_incremental, track_preview, run_dynamic_grasp
from panda_cable_grasp.real_nero.tracker_dynamic import DynamicCableTracker


def detection(x, y=.22, yaw=0.):
    return {'point_xyz_m':[x,y,.006], 'grasp_yaw':yaw, 'pixel_xy':[30,40], 'point_count':100,'segmentation':'green'}


def test_tracker_velocity_prediction_yaw_lost_and_annulus():
    tracker=DynamicCableTracker(load_config(),camera=object(),alpha=1.,velocity_alpha=1.)
    first=tracker.update(detection(-.32,yaw=.05),0.)
    second=tracker.update(detection(-.315,yaw=np.pi+.06),.1)
    assert first['target_changed'] and not second['target_changed']
    assert second['vel_xy'][0]==pytest.approx(.05)
    assert second['grasp_yaw']==pytest.approx(.06)
    assert second['in_annulus']
    lost=tracker.update(None,.2)
    assert not lost['detected'] and lost['lost_frames']==1 and lost['raw_xy']==second['raw_xy']
    regained=tracker.update(detection(-.31),.3)
    assert regained['target_changed'] and regained['vel_xy']==[0.,0.]
    jumped=tracker.update(detection(-.28),.31)
    assert jumped['target_changed'] and jumped['vel_xy']==[0.,0.]
    outside=tracker.update(detection(-.45,y=.40),.4)
    assert not outside['in_annulus']
    assert not tracker.update({**detection(-.3),'segmentation':'foreground'},.5)['detected']


def test_tracker_expanded_annulus_and_workspace_margin():
    tracker=DynamicCableTracker(load_config(),camera=object(),alpha=1.,velocity_alpha=1.)
    assert tracker.update(detection(-.28,y=0.),1.)['in_annulus']
    assert tracker.update(detection(-.56*np.cos(np.pi/6),y=.28),2.)['in_annulus']
    assert not tracker.update(detection(-.56,y=0.),3.)['in_annulus']  # 2 cm edge margin
    assert not tracker.update(detection(-.50,y=.30),4.)['in_annulus']


def test_tracker_prediction_capped():
    tracker=DynamicCableTracker(load_config(),camera=object(),alpha=1.,velocity_alpha=1.)
    tracker.update(detection(-.32),0.)
    state=tracker.update(detection(-.307),.001)
    assert np.linalg.norm(np.array(state['pred_xy'])-state['filt_xy'])==pytest.approx(.10)
    tracker=DynamicCableTracker(load_config(),camera=object(),lead_time_s=0.,alpha=1.,velocity_alpha=1.)
    tracker.update(detection(-.32),0.)
    state=tracker.update(detection(-.307),.001)
    assert state['pred_xy']==pytest.approx(state['filt_xy'])


def test_dynamic_config_hard_limits():
    cfg=DynamicGraspConfig()
    assert cfg.grasp_z_m(load_config())==pytest.approx(.005)
    assert cfg.lead_time_s==.05 and cfg.hover_z_m==.09
    assert DynamicGraspConfig(lead_time_s=0).lead_time_s==0
    assert DynamicGraspConfig(lead_time_s=.6).lead_time_s==.6
    assert cfg.max_vel_rad_s==.80 and cfg.max_accel_rad_s2==pytest.approx(2.4) and cfg.effective_speed_percent==36
    assert DynamicGraspConfig(max_vel_rad_s=2.5).effective_speed_percent==100
    assert DynamicGraspConfig(max_vel_rad_s=1.5,speed_percent=22,max_accel_rad_s2=2.).effective_speed_percent==22
    for value in (.40,1.5,2.5):
        assert DynamicGraspConfig(max_vel_rad_s=value).max_vel_rad_s==value
    for kwargs in ({'max_vel_rad_s':2.51},{'max_accel_rad_s2':6.01},{'speed_percent':101},{'speed_percent':9},{'tracking_tol_rad':.451},{'lead_time_s':.61},{'lead_time_s':-.01}):
        with pytest.raises(ValueError): DynamicGraspConfig(**kwargs)


def test_tracking_and_grasp_completion_have_separate_deadlines():
    from panda_cable_grasp.real_nero.dynamic_grasp import _GraspPhaseClock
    from panda_cable_grasp.real_nero.safety import SafetyError
    wait=_GraspPhaseClock(0.,15.)
    wait.check('TRACKING',14.99)
    with pytest.raises(SafetyError,match='tracking timed out'): wait.check('TRACKING',15.)
    grasp=_GraspPhaseClock(0.,15.)
    grasp.check('TRACKING',14.9); grasp.check('DESCEND',14.9)
    grasp.check('DESCEND',15.1); grasp.check('CLOSE',20.); grasp.check('LIFT',24.89)
    with pytest.raises(SafetyError,match='completion timed out'): grasp.check('LIFT',24.91)


def test_window_is_immediate_and_does_not_require_slow_cable():
    from panda_cable_grasp.real_nero.dynamic_grasp import DynamicGraspPlanner
    planner=DynamicGraspPlanner(load_config()); planner.phase='TRACK'
    obs={'detected':True,'in_annulus':True,'pred_xy':[-.31,.22],'grasp_yaw':0.,'speed_m_s':.25}
    assert planner.step(obs,[-.31,.22,.09],0.,0.)['phase']=='DESCEND'


def test_incremental_step_respects_velocity_acceleration_and_workspace(monkeypatch):
    import mujoco
    cfg=dataclasses.replace(load_config(),workspace_min_m=[-1.,-1.,.001],workspace_max_m=[1.,1.,.45],
                            tcp_min=[-1.,-1.,.001],tcp_max=[1.,1.,.45])
    yaw=0.; x=np.array([0.,0.,1.]); z=np.array([1.,0.,0.]); rot=np.column_stack((x,np.cross(z,x),z))
    class Kin:
        lower=np.full(7,-1.); upper=np.full(7,1.); model=SimpleNamespace(nv=7); data=object(); body=0; dofs=list(range(7))
        def __init__(self): self.cfg=cfg
        def fk(self,q): return np.array([q[0],q[1],.1+q[2]]),rot
    def jac(model,data,jp,jr,point,body): jp[:3,:3]=np.eye(3)
    monkeypatch.setattr(mujoco,'mj_jac',jac)
    q=np.zeros(7); nxt,ok=solve_incremental(Kin(),q,[.01,0,.1],yaw,dt=.02,max_vel=.22,max_accel=.45)
    assert ok and np.max(np.abs((nxt-q)/.02)) <= .45*.02 + 1e-9
    assert np.max(np.abs((nxt-q)/.02)) <= .22
    for limit in (.40,.60):
        step,valid=solve_incremental(Kin(),q,[.01,0,.1],yaw,dt=.02,max_vel=limit,max_accel=1.5)
        assert valid and np.max(np.abs((step-q)/.02))<=limit+1e-9
    with pytest.raises(ValueError):
        solve_incremental(Kin(),q,[.01,0,.1],yaw,max_vel=2.51)
    held,ok=solve_incremental(Kin(),q,[2,0,.1],yaw)
    assert not ok and np.array_equal(held,q)
    q_low=q.copy(); q_low[2]=-.045
    _,ok=solve_incremental(Kin(),q_low,[.01,0,.055],yaw,track_only=True)
    assert ok
    held,ok=solve_incremental(Kin(),q_low,[.01,0,.054],yaw,track_only=True)
    assert not ok and np.array_equal(held,q_low)


def test_track_preview_uses_injected_tracker_and_saves_metrics(tmp_path):
    class Fake:
        error=None; frame_count=1
        def __init__(self,cfg,lead_time_s,frame_callback,video_path): assert lead_time_s==.05; self.video_path=video_path
        def start(self): self.video_path.write_bytes(b'fake test video')
        def stop(self): pass
        def snapshot(self): return {'detected':True,'raw_target_xyz':[-.3,.2,.006]}
    out=tmp_path/'track'
    result=track_preview(load_config(),out,duration_s=.11,tracker_factory=Fake)
    assert result['status']=='completed' and result['tx_frames']==0
    assert len((out/'trajectory.jsonl').read_text().splitlines())>=1
    assert json.loads((out/'result.json').read_text())['status']=='completed'



def test_tracker_thread_injected_camera_records_video(tmp_path):
    import cv2
    import threading
    from panda_cable_grasp.real_nero.cameras import CameraFrame
    cfg=load_config(); closed=threading.Event()
    class Camera:
        def start(self): pass
        def read(self):
            time.sleep(.02)
            return CameraFrame(np.zeros((100,120,3),np.uint8),np.ones((100,120),np.float32),
                time.perf_counter_ns(),time.time_ns(),None,1,
                {'fx':100.,'fy':100.,'cx':60.,'cy':50.},'mock',False)
        def close(self): closed.set()
    mask=np.zeros((100,120),np.uint8); mask[45:55,20:100]=255
    def detector(*args): return {**detection(-.32), 'segmentation':'green','mask':mask}
    tracker=DynamicCableTracker(cfg,camera=Camera(),detector=detector,video_path=tmp_path/'top_rgb.mp4')
    tracker.start()
    deadline=time.monotonic()+2
    while tracker.frame_count < 2 and time.monotonic()<deadline: time.sleep(.01)
    tracker.stop()
    assert closed.is_set() and tracker.error is None and tracker.frame_count>=2
    assert tracker.latest_jpeg() and tracker.snapshot()['detected']
    cap=cv2.VideoCapture(str(tmp_path/'top_rgb.mp4'))
    ok,_=cap.read(); cap.release()
    assert ok


def test_offline_planner_timing_descent_and_stop():
    from panda_cable_grasp.real_nero.dynamic_grasp import DynamicGraspPlanner
    cfg=load_config()
    obs={'detected':True,'in_annulus':True,'pred_xy':[-.31,.22], 'grasp_yaw':0.,'speed_m_s':.02}
    planner=DynamicGraspPlanner(cfg)
    pos=np.array([-.31,.22,.1]); seen=[]
    for tick in range(180):
        result=planner.step(obs,pos,0.,tick*.02,gripper_width_m=.020)
        seen.append(result['phase']); pos=np.asarray(result['target_xyz'])
        if planner.phase=='DONE': break
    for phase in ('DESCEND','CLOSE','LIFT','DONE'):
        assert phase in seen
    assert planner.phase=='DONE'
    tracking=DynamicGraspPlanner(cfg,track_only=True)
    pos=np.array([-.31,.22,.1])
    for tick in range(20):
        result=tracking.step(obs,pos,0.,tick*.02)
        pos=np.asarray(result['target_xyz'])
        assert pos[2]>=.09 and result['phase']!='DESCEND'
    assert tracking.step(obs,pos,0.,1.,stop=True)['phase']=='STOPPED'
    with pytest.raises(RuntimeError,match='estop'): tracking.step(obs,pos,0.,1.,estop=True)


@pytest.mark.parametrize('velocity,vertical,lift',[(.15,.22,.16),(.8,.24,.20),(2.5,.45,.35)])
def test_vertical_speed_follows_dynamic_limit(velocity,vertical,lift):
    from panda_cable_grasp.real_nero.dynamic_grasp import DynamicGraspPlanner
    planner=DynamicGraspPlanner(load_config(),DynamicGraspConfig(max_vel_rad_s=velocity))
    obs={'detected':True,'in_annulus':True,'pred_xy':[-.31,.22], 'grasp_yaw':0.,'speed_m_s':0.}
    position=np.array([-.31,.22,.10])
    planner.phase='DESCEND'
    assert planner.step(obs,position,0.,0.)['target_xyz'][2]==pytest.approx(planner.cfg.grasp_z_m(load_config()))
    planner.phase='LIFT'
    assert planner.step(obs,position,0.,0.)['target_xyz'][2]==pytest.approx(planner.cfg.lift_z_m)


def test_descent_landing_flare_and_continuous_xy_tracking():
    from panda_cable_grasp.real_nero.dynamic_grasp import DynamicGraspPlanner
    cfg=load_config(); planner=DynamicGraspPlanner(cfg,DynamicGraspConfig(max_vel_rad_s=2.5))
    planner.phase='DESCEND'
    obs={'detected':True,'in_annulus':True,'pred_xy':[-.27,.25], 'grasp_yaw':0.,'speed_m_s':0.}
    pos=np.array([-.31,.22,.04]); result=planner.step(obs,pos,0.,0.)
    assert result['target_xyz'][:2]==pytest.approx([-.274,.247])
    assert result['target_xyz'][2]==pytest.approx(cfg.table_min_z_m+.004)
    pos=np.array([-.30,.23,.019]); result=planner.step(obs,pos,0.,.02)
    assert result['target_xyz'][:2]==pytest.approx([-.273,.248])
    pos=np.array([-.29,.24,.018]); result=planner.step(obs,pos,0.,.04)
    assert result['target_xyz'][:2]==pytest.approx([-.272,.249])
    obs['pred_xy']=[-.20,.35]
    assert planner.step(obs,pos,0.,.06)['target_xyz'][:2]==pytest.approx([-.209,.339])
    pos[2]=.009
    assert planner.step(obs,pos,0.,.08)['phase']=='CLOSE'
    lost=DynamicGraspPlanner(cfg); lost.phase='DESCEND'
    obs.update(detected=False,pred_xy=None)
    assert lost.step(obs,[-.31,.22,.06],0.,0.)['target_xyz'][:2]==pytest.approx([-.31,.22])
    obs.update(detected=True,pred_xy=[-.25,.3])
    assert lost.step(obs,[-.31,.22,.055],0.,.02)['target_xyz'][:2]==pytest.approx([-.256,.292])


def test_descent_resumes_tracking_after_two_lost_frames():
    from panda_cable_grasp.real_nero.dynamic_grasp import DynamicGraspPlanner
    planner=DynamicGraspPlanner(load_config()); planner.phase='DESCEND'
    pos=[-.31,.22,.05]
    obs={'detected':True,'in_annulus':True,'pred_xy':[-.29,.24],'grasp_yaw':.4,'speed_m_s':0.}
    planner.step(obs,pos,.2,0.)
    for i in (1,2):
        lost={**obs,'detected':False,'pred_xy':None}
        assert planner.step(lost,pos,.2,i*.02)['target_xyz'][:2]==pytest.approx(pos[:2])
        assert planner.locked_xy is None
    obs['pred_xy']=[-.27,.26]
    result=planner.step(obs,pos,.2,.06)
    assert result['target_xyz'][:2]==pytest.approx([-.274,.256])
    assert planner.locked_xy is None


def test_preclose_and_following_during_close():
    from panda_cable_grasp.real_nero.dynamic_grasp import DynamicGraspPlanner
    planner=DynamicGraspPlanner(load_config()); planner.phase='DESCEND'; planner.phase_started=0.
    obs={'detected':True,'in_annulus':True,'pred_xy':[-.30,.22], 'vel_xy':[.1,0.], 'grasp_yaw':0.}
    before=planner.step(obs,[-.31,.22,.013],0.,.18,gripper_width_m=.07)
    assert before['gripper'] is None
    pre=planner.step(obs,[-.31,.22,.012],0.,.20,gripper_width_m=.07)
    assert pre['phase']=='DESCEND' and pre['gripper']=='close' and pre['pre_close']
    assert pre['target_xyz'][0]>-.31
    close=planner.step(obs,[-.31,.22,.009],0.,.22,gripper_width_m=.020)
    assert close['phase']=='CLOSE' and close['gripper'] is None
    following=planner.step(obs,[-.31,.22,.009],.9,.51,gripper_width_m=.020)
    assert following['phase']=='CLOSE' and following['gripper'] is None
    assert following['target_xyz'][0]==pytest.approx(-.31+.60*.01+.90*.1*.02)
    assert following['target_yaw']==pytest.approx(0.)
    grasped=planner.step(obs,[-.309,.22,.009],.8,.62,gripper_width_m=.020)
    assert grasped['phase']=='LIFT' and grasped['target_xyz']==pytest.approx([-.309,.22,.15])


def test_empty_grasp_recovers_and_retries():
    from panda_cable_grasp.real_nero.dynamic_grasp import DynamicGraspPlanner
    planner=DynamicGraspPlanner(load_config()); planner.phase='DESCEND'; planner.phase_started=0.
    obs={'detected':True,'in_annulus':True,'pred_xy':[-.31,.22], 'vel_xy':[0.,0.], 'grasp_yaw':0.}
    close=planner.step(obs,[-.31,.22,.009],0.,0.,gripper_width_m=.07)
    assert close['phase']=='CLOSE' and close['gripper']=='close'
    assert planner.step(obs,[-.31,.22,.009],0.,.41,gripper_width_m=.001)['phase']=='CLOSE'
    recovery=planner.step(obs,[-.31,.22,.009],0.,.52,gripper_width_m=.001)
    assert recovery['phase']=='RECOVER' and recovery['gripper']=='open' and recovery['retries']==1
    assert recovery['target_xyz'][2]==pytest.approx(.09)
    resumed=planner.step(obs,[-.31,.22,.086],0.,.55,gripper_width_m=.07)
    assert resumed['phase']=='TRACK'
    assert planner.step(obs,[-.31,.22,.09],0.,.57,gripper_width_m=.07)['phase']=='DESCEND'


def test_lost_detection_continues_with_decaying_velocity():
    from panda_cable_grasp.real_nero.dynamic_grasp import DynamicGraspPlanner
    planner=DynamicGraspPlanner(load_config()); planner.phase='DESCEND'; planner.phase_started=0.
    obs={'detected':True,'in_annulus':True,'pred_xy':[-.31,.22], 'vel_xy':[.2,0.], 'grasp_yaw':0.}
    planner.step(obs,[-.31,.22,.05],0.,0.)
    lost={**obs,'detected':False,'pred_xy':None}
    first=planner.step(lost,[-.31,.22,.05],0.,.02)
    second=planner.step(lost,[-.31,.22,.05],0.,.04)
    assert 0.<second['target_xyz'][0]+.31<first['target_xyz'][0]+.31


def test_close_width_at_point_four_seconds_and_retries_are_limited():
    from panda_cable_grasp.real_nero.dynamic_grasp import DynamicGraspPlanner
    planner=DynamicGraspPlanner(load_config()); planner.phase='CLOSE'; planner.phase_started=0.
    planner.close_sent_at=0.; planner.locked_yaw=0.
    obs={'detected':False}; pos=[-.31,.22,.015]
    assert planner.step(obs,pos,0.,.39,gripper_width_m=.020)['phase']=='CLOSE'
    assert planner.step(obs,pos,0.,.40,gripper_width_m=.0189)['phase']=='LIFT'
    planner=DynamicGraspPlanner(load_config()); planner.phase='CLOSE'; planner.phase_started=0.
    planner.close_sent_at=0.; planner.locked_yaw=0.
    assert planner.step(obs,pos,0.,.40,gripper_width_m=.006)['phase']=='LIFT'
    planner=DynamicGraspPlanner(load_config()); planner.phase='CLOSE'; planner.phase_started=.2
    planner.close_sent_at=.2; planner.locked_yaw=0.
    assert planner.step(obs,pos,0.,.6,gripper_width_m=.006)['phase']=='LIFT'
    planner=DynamicGraspPlanner(load_config()); planner.phase='CLOSE'; planner.phase_started=0.
    planner.close_sent_at=0.; planner.locked_yaw=0.; planner.retries=2
    assert planner.step(obs,pos,0.,.91,gripper_width_m=.005)['phase']=='FAILED'
    planner=DynamicGraspPlanner(load_config()); planner.phase='CLOSE'; planner.close_sent_at=0.
    with pytest.raises(ValueError,match='gripper width'):
        planner.step(obs,pos,0.,.4,gripper_width_m=float('nan'))
    planner=DynamicGraspPlanner(load_config()); planner.phase='CLOSE'; planner.phase_started=0.
    planner.close_sent_at=0.; planner.locked_yaw=0.
    planner.step(obs,pos,0.,.41,gripper_width_m=.001,can_retry=False)
    failed=planner.step(obs,pos,0.,.52,gripper_width_m=.001,can_retry=False)
    assert failed['phase']=='FAILED' and failed['gripper'] is None


def test_lift_ignores_camera_after_position_and_yaw_locked():
    from panda_cable_grasp.real_nero.dynamic_grasp import DynamicGraspPlanner
    planner=DynamicGraspPlanner(load_config()); planner.phase='DESCEND'
    obs={'detected':True,'in_annulus':True,'pred_xy':[-.27,.25],'grasp_yaw':2.0,'speed_m_s':0.}
    planner.step(obs,[-.31,.22,.018],.37,0.)
    close=planner.step(obs,[-.31,.22,.009],.38,.02)
    assert close['phase']=='CLOSE' and close['target_yaw']==pytest.approx(.38)
    planner.step(obs,[-.31,.22,.009],.38,.40,gripper_width_m=.020)
    assert planner.step(obs,[-.31,.22,.009],.38,.44,gripper_width_m=.020)['phase']=='LIFT'
    for i,detected in enumerate((True,False,True)):
        noisy={**obs,'detected':detected,'pred_xy':None,'grasp_yaw':float('nan'),'speed_m_s':None}
        cmd=planner.step(noisy,[-.30,.24,.04+i*.02],1.8,.46+i*.02)
        assert cmd['target_xyz']==pytest.approx([-.31,.22,planner.cfg.lift_z_m])
        assert cmd['target_yaw']==pytest.approx(.38)
    done=planner.step({'detected':False},[-.30,.24,.135],-1.1,.6)
    assert done['phase']=='DONE' and done['target_yaw']==pytest.approx(.38)


@pytest.mark.parametrize('scenario', ['complete','sticky_a2','sticky_a3','ik_margin_drift','late_trigger','lift_jitter','lift_camera_failure','empty_then_success','follow_close','descent_brake_close','soft_stop','estop','release_jitter','release_excess','brake_low','brake_near_limit'])
def test_injected_full_dynamic_execution(monkeypatch, tmp_path, scenario):
    import cv2
    import threading
    from panda_cable_grasp.real_nero import dynamic_grasp as dg
    from panda_cable_grasp.real_nero.robot import MockNeroBackend
    from panda_cable_grasp.real_nero.safety import SafetyError
    cfg=dataclasses.replace(load_config(),estop_file=str(tmp_path/'estop'))
    stop=threading.Event(); events=[]; backends=[]
    clock=SimpleNamespace(now=10.)
    monkeypatch.setattr(dg,'time',SimpleNamespace(monotonic=lambda:clock.now,perf_counter=lambda:clock.now,
        perf_counter_ns=lambda:int(clock.now*1e9),time_ns=lambda:int(clock.now*1e9),
        sleep=lambda dt:setattr(clock,'now',clock.now+max(0.,dt))))
    from panda_cable_grasp.real_nero import static_grasp as sg
    monkeypatch.setattr(sg,'time',dg.time)
    x=np.array([0.,0.,1.]); z=np.array([1.,0.,0.]); rot=np.column_stack((x,np.cross(z,x),z))
    class Kin:
        lower=np.full(7,-2.); upper=np.full(7,2.)
        def __init__(self,cfg): self.cfg=cfg
        def fk(self,q): return np.array(q[:3]),rot
        def solve(self,q,target,yaw):
            goal=np.array(q,dtype=float); goal[:3]=target
            if scenario=='ik_margin_drift' and backends and not backends[-1].read_only and backends[-1].connected:
                backends[-1].q[3]=2.001
            return {'q_rad':goal.tolist()}
    class Backend:
        def __init__(self,cfg,read_only):
            self.cfg=cfg; self.read_only=read_only; self.tx_frames=0; self._prepared=False; self.connected=False
            self.q=[-.31,.22,.1,0.,0.,0.,0.]; self.width=.07; self.counter=0
            if scenario=='ik_margin_drift': self.q[3]=1.999
            backends.append(self)
            if scenario=='brake_near_limit': self.q[3]=1.78
        def connect(self): self.connected=True; events.append(('connect',self.read_only))
        def close(self): events.append(('close',self.read_only))
        def set_governor(self,gov): self.gov=gov
        def state(self):
            return dataclasses.replace(MockNeroBackend().state(),q_rad=list(self.q),tcp_pose_m_rad=[*self.q[:3],0.,0.,0.],
                gripper_width_m=self.width,arm_status='NORMAL',ctrl_mode='CAN_CTRL',motion_status=1 if scenario in ('sticky_a2','sticky_a3') or scenario=='release_jitter' and self.counter==0 and not self.read_only else 0)
        def _checked_state(self,**kw): return self.state()
        def prepare_streaming(self,q,**kw):
            assert kw['allow_sticky_motion_status'] is True
            checked=kw['before_seed_motion']()
            self._prepared=True; return checked
        def set_gripper(self,width,force):
            self.close_count=getattr(self,'close_count',0)+(width==0)
            self.width=(.001 if scenario=='empty_then_success' and self.close_count==1 else .020) if width==0 else width
            events.append(('gripper',width))
            if width != 0 and scenario in ('release_jitter','release_excess'):
                self.q[0] += .02 if scenario=='release_jitter' else .03
        def send_move_js_trajectory_point(self,q,**kwargs):
            dyn=dg.DynamicGraspConfig()
            assert kwargs['max_vel'] == pytest.approx(dyn.max_vel_rad_s*1.25)
            assert kwargs['max_accel'] == pytest.approx(dyn.max_accel_rad_s2*1.35)
            self.q=list(q); self.counter+=1; self.tx_frames+=1
            if scenario in ('soft_stop','release_jitter','sticky_a2') and self.counter==10: stop.set()
            if scenario=='brake_low' and self.q[2]<=.0641: stop.set()
            if scenario=='brake_near_limit' and self.counter==30: stop.set()
            if scenario=='estop' and self.counter==10: self.gov.latch.trigger()
            return self.state()
        def try_measured_hold(self): events.append('hold')
    class Tracker:
        error=None; frame_count=1
        def __setattr__(self,name,value):
            object.__setattr__(self,name,value)
            if scenario=='lift_camera_failure' and name=='phase' and value=='LIFT':
                object.__setattr__(self,'error','injected camera failure during lift')
        def __init__(self,cfg,camera,lead_time_s,frame_callback,video_path):
            self.video_path=video_path; self.phase=''; self.control_status={}; self.tracking_start=None
        def start(self):
            self.writer=cv2.VideoWriter(str(self.video_path),cv2.VideoWriter_fourcc(*'mp4v'),30.,(64,64))
            assert self.writer.isOpened()
            self.writer.write(np.zeros((64,64,3),np.uint8))
        def snapshot(self):
            if scenario=='lift_camera_failure' and self.phase=='LIFT': pytest.fail('lift must not read camera')
            target_x = -.30 if scenario=='soft_stop' else -.31
            if scenario=='follow_close': target_x=-.31+.01*(clock.now-10.)
            if scenario=='late_trigger' and self.phase=='TRACK' and self.tracking_start is None: self.tracking_start=clock.now
            detected=not (scenario=='late_trigger' and self.phase=='TRACK' and clock.now-self.tracking_start<14.85)
            jitter=scenario=='lift_jitter' and self.phase in ('CLOSE','LIFT')
            if jitter: detected=int(clock.now*50)%2==0
            return {'timestamp_s':clock.now,'detected':detected,'lost_frames':0,'target_changed':False,
                'raw_target_xyz':[target_x,.22,.006],'pred_xy':[target_x,.22],'vel_xy':[.01 if scenario=='follow_close' else 0.,0.],
                'speed_m_s':0.,'grasp_yaw':(1.5 if int(clock.now*50)%2 else -1.5) if jitter else 0.,'in_annulus':True}
        def stop(self):
            self.writer.release(); events.append(('metrics',dict(self.control_status))); events.append('tracker_stop')
    def incremental(kin,q,target,yaw,previous_velocity,dt,max_vel,max_accel,track_only=False):
        if scenario=='lift_jitter' and target[2]>=.14: events.append(('lift_yaw',yaw))
        q=np.array(q); delta=np.array(target)-q[:3]
        if scenario=='brake_low':
            v=np.array(previous_velocity); v[2]=max(v[2]-max_accel*dt,-.2)
            return q+v*dt,True
        if scenario=='brake_near_limit':
            v=np.array(previous_velocity); v[3]=min(v[3]+max_accel*dt,.4)
            return q+v*dt,True
        # Braking-aware mock controller to exercise the execution and logs.
        desired=np.zeros(7); desired[:3]=np.sign(delta)*np.minimum(max_vel,np.sqrt(2*max_accel*np.abs(delta)))
        v=np.clip(desired,previous_velocity-max_accel*dt,previous_velocity+max_accel*dt)
        v=np.clip(v,-max_vel,max_vel)
        return q+v*dt,True
    monkeypatch.setattr(dg,'solve_incremental',incremental)
    if scenario=='descent_brake_close':
        original_preflight=dg._preflight_braking
        def preflight(q,velocity,lower,upper,acceleration,check):
            if not any(e=='injected_brake_precheck' for e in events) and q[2]<=.025 and velocity[2]<0:
                events.append('injected_brake_precheck')
                raise SafetyError('injected unsafe predicted stop')
            return original_preflight(q,velocity,lower,upper,acceleration,check)
        monkeypatch.setattr(dg,'_preflight_braking',preflight)
    out=tmp_path/'run'
    kwargs=dict(track_only=scenario not in ('complete','sticky_a3','late_trigger','lift_jitter','lift_camera_failure','empty_then_success','follow_close','descent_brake_close'),duration_s=15. if scenario=='late_trigger' else 20.,stop_event=stop,confirm_fn=lambda _:True,
        backend_factory=Backend,tracker_factory=Tracker,kinematics_factory=Kin,camera_factory=lambda _:object())
    if scenario=='follow_close': kwargs['dyn_cfg']=DynamicGraspConfig(hover_z_m=.065)
    if scenario in ('estop','release_excess','ik_margin_drift'):
        message='estop' if scenario=='estop' else 'approach start after IK: joint margin: joint=4' if scenario=='ik_margin_drift' else 'arm moved'
        with pytest.raises(SafetyError,match=message): dg.run_dynamic_grasp(cfg,out,**kwargs)
        assert (tmp_path/'estop').exists() and 'hold' in events
    else:
        result=dg.run_dynamic_grasp(cfg,out,**kwargs)
        assert result['status']==('stopped' if scenario in ('soft_stop','release_jitter','sticky_a2','brake_low','brake_near_limit') else 'completed')
        assert not (tmp_path/'estop').exists()
    rows=[json.loads(line) for line in (out/'trajectory.jsonl').read_text().splitlines()]
    fields={'t_wall_ns','phase','detected','raw_target_xyz','pred_target_xyz','target_changed','cable_vel_xy',
            'grasp_yaw','window_ready','cmd_q_rad','meas_q_rad','meas_tcp','gripper_width_m',
            't_mono_ns','target_xyz','target_source','target_yaw','pre_close','previous_phase',
            'gripper_command','retry_count','actual_grasped_point','braking'}
    assert (rows or scenario in ('release_excess','ik_margin_drift')) and all(fields<=row.keys() for row in rows)
    assert all(len(row['target_xyz'])==3 and row['actual_grasped_point'] is None for row in rows)
    assert (out/'top_rgb.mp4').stat().st_size>0 and (out/'result.json').exists()
    assert 'tracker_stop' in events and ('close',False) in events
    if scenario in ('complete','brake_low','brake_near_limit'):
        metrics=next(e[1] for e in events if isinstance(e,tuple) and e[0]=='metrics')
        assert {'raw_xy_err_m','dist_3d_m','yaw_err_deg','tcp_xyz'} <= metrics.keys()
        assert len(metrics['tcp_xyz'])==3
        if scenario=='complete':
            assert metrics['dist_3d_m'] is None and metrics['raw_xy_err_m'] is None
        else:
            tcp=np.asarray(metrics['tcp_xyz']); raw=np.array([-.31,.22,.006])
            assert metrics['raw_xy_err_m']==pytest.approx(np.linalg.norm(tcp[:2]-raw[:2]))
            assert metrics['dist_3d_m']==pytest.approx(np.linalg.norm(tcp-raw))
    if scenario in ('complete','late_trigger','lift_jitter','lift_camera_failure','empty_then_success','follow_close','descent_brake_close'):
        assert {'APPROACH_HOVER','DESCEND','CLOSE','LIFT'} <= {r['phase'] for r in rows}
        assert any(r['phase']=='TRACK' or r['previous_phase']=='TRACK' for r in rows)
        assert ('gripper',0.) in events
        if scenario=='descent_brake_close':
            assert 'injected_brake_precheck' in events
            assert 'CLOSE' in {r['phase'] for r in rows} and not (tmp_path/'estop').exists()
        if scenario=='follow_close':
            pre=[r for r in rows if r.get('gripper_command')=='close' and r.get('pre_close')]
            assert len(pre)==1 and pre[0]['phase'] in ('DESCEND','CLOSE') and pre[0]['meas_tcp'][2]<=.012
            close_rows=[r for r in rows if r['phase']=='CLOSE']
            assert close_rows and all(not r['braking'] for r in close_rows)
            assert max(r['cmd_q_rad'][0] for r in close_rows)-min(r['cmd_q_rad'][0] for r in close_rows)>.001
        if scenario=='empty_then_success':
            assert [e for e in events if e==('gripper',0.)]==[('gripper',0.),('gripper',0.)]
            assert sum(e==('gripper',cfg.open_width_m) for e in events)==2
            assert 'RECOVER' in {r['phase'] for r in rows}
            assert any(r['previous_phase']=='RECOVER' and r['phase']=='TRACK' for r in rows)
            assert result['closed_gripper_width_m']==pytest.approx(.020)
        if scenario=='lift_jitter':
            lift_yaws=[e[1] for e in events if isinstance(e,tuple) and e[0]=='lift_yaw']
            assert lift_yaws and np.allclose(lift_yaws,0.)
        if scenario=='late_trigger':
            tracking=[r['t_wall_ns'] for r in rows if r['phase']=='TRACK']
            lift=[r['t_wall_ns'] for r in rows if r['phase']=='LIFT']
            assert (lift[-1]-tracking[0])/1e9>15.
    if scenario=='soft_stop':
        assert all(r['meas_tcp'][2]>=.055 for r in rows) and ('gripper',0.) not in events
        cmds=np.asarray([r['cmd_q_rad'] for r in rows]); velocity=np.diff(cmds,axis=0)/.02
        assert np.max(np.abs(velocity))>0 and np.max(np.abs(np.diff(velocity,axis=0)))/.02 <= dg.DynamicGraspConfig().max_accel_rad_s2+1e-7
        assert np.allclose(velocity[-1],0.)
    if scenario=='brake_low':
        heights=[r['cmd_q_rad'][2] for r in rows]
        assert min(heights)<.06 and min(heights)>=cfg.table_min_z_m+.015
        assert not (tmp_path/'estop').exists()
    if scenario=='brake_near_limit':
        commands=np.asarray([r['cmd_q_rad'] for r in rows]); velocities=np.diff(commands,axis=0)/.02
        assert np.max(velocities[:,3])==pytest.approx(.4)
        assert np.max(commands[:,3])<=2. and np.allclose(velocities[-1],0.)
        assert np.max(np.abs(np.diff(velocities,axis=0)))/.02<=dg.DynamicGraspConfig().max_accel_rad_s2+1e-7


def test_real_kinematics_moving_target_converges(tmp_path):
    import math
    from panda_cable_grasp.real_nero.ik import NeroKinematics
    k=NeroKinematics(); start=np.array([-.28,.14,.10]); yaw=2.8
    q=np.asarray(k.solve(k.cfg.ready_pose_q_rad,start,yaw)['q_rad']); velocity=np.zeros(7); errors=[]; times=[]
    out=tmp_path/'trace.jsonl'
    with out.open('w',encoding='utf-8') as f:
        for i in range(250):
            t=i*.02
            target=np.array([-.24+.02*math.sin(2*t),.36+.02*(1-math.cos(2*t)),.10])
            before=q.copy(); begin=time.perf_counter_ns()
            q,ok=solve_incremental(k,q,target,yaw+math.pi,previous_velocity=velocity,dt=.02,
                                   max_vel=.25,max_accel=.60,track_only=True)
            times.append((time.perf_counter_ns()-begin)/1e6)
            assert ok
            v=(q-before)/.02
            assert np.max(np.abs(v))<=.25+1e-8
            assert np.max(np.abs(v-velocity))/.02<=.60+1e-7
            assert np.all(q>=k.lower) and np.all(q<=k.upper)
            point,_=k.fk(q)
            assert np.all(point>=k.cfg.workspace_min_m) and np.all(point<=k.cfg.workspace_max_m) and point[2]>=.06
            errors.append(float(np.linalg.norm(point[:2]-target[:2])))
            f.write(json.dumps({'t_s':t,'phase':'TRACKING','target_xyz':target.tolist(),'cmd_q_rad':q.tolist(),
                                'action_delta_q_rad':(q-before).tolist(),'target_changed':False,
                                'actual_grasped_point':None,'tcp_xyz':point.tolist(),'error_m':errors[-1]})+'\n')
            velocity=v
    assert np.linalg.norm(start[:2]-[-.24,.36])>.20
    assert max(errors[-25:])<.02


def test_real_kinematics_high_speed_closes_distance_faster():
    from panda_cable_grasp.real_nero.ik import NeroKinematics
    k=NeroKinematics(); yaw=2.8; target=np.array([-.24,.36,.10])
    initial=np.asarray(k.solve(k.cfg.ready_pose_q_rad,[-.28,.14,.10],yaw)['q_rad'])
    errors=[]
    for max_vel,max_accel in ((.25,.75),(1.5,4.5)):
        q=initial.copy(); velocity=np.zeros(7)
        for i in range(8):
            before=q.copy()
            moving_target=target+np.array([.002*i,0.,0.])
            q,ok=solve_incremental(k,q,moving_target,yaw,previous_velocity=velocity,
                                   max_vel=max_vel,max_accel=max_accel,track_only=True)
            assert ok
            next_velocity=(q-before)/.02
            assert np.max(np.abs(next_velocity))<=max_vel+1e-8
            assert np.max(np.abs(next_velocity-velocity))/.02<=max_accel+1e-7
            assert np.all(q>=k.lower) and np.all(q<=k.upper)
            point,_=k.fk(q)
            assert point[2]>=k.cfg.table_min_z_m
            velocity=next_velocity
        errors.append(np.linalg.norm(k.fk(q)[0]-moving_target))
    assert errors[1]<errors[0]


@pytest.mark.parametrize('track_only',[False,True])
@pytest.mark.parametrize('failure',['moving','stale'])
def test_dynamic_rejects_moving_or_stale_preview(monkeypatch,tmp_path,track_only,failure):
    from panda_cable_grasp.real_nero import dynamic_grasp as dg, static_grasp as sg
    from panda_cable_grasp.real_nero.robot import MockNeroBackend
    from panda_cable_grasp.real_nero.safety import SafetyError
    cfg=dataclasses.replace(load_config(),estop_file=str(tmp_path/'stop'))
    clock=SimpleNamespace(now=0.); calls=[]
    original_time=time.perf_counter_ns()
    monkeypatch.setattr(sg,'time',SimpleNamespace(monotonic=lambda:clock.now,
        sleep=lambda dt:setattr(clock,'now',clock.now+dt)))
    class Backend:
        def __init__(self,cfg,read_only): self.cfg=cfg; self.read_only=read_only; self.tx_frames=0
        def connect(self): calls.append(('connect',self.read_only))
        def close(self): calls.append(('close',self.read_only))
        def state(self):
            state=MockNeroBackend().state(); q=list(cfg.ready_pose_q_rad)
            if failure=='moving' and clock.now>=.15: q[0]+=.011
            return dataclasses.replace(state,q_rad=q,motion_status=1,
                host_mono_ns=original_time if failure=='stale' else state.host_mono_ns)
    with pytest.raises(SafetyError,match='stationary'):
        dg.run_dynamic_grasp(cfg,tmp_path/'run',track_only=track_only,confirm_fn=lambda _:True,backend_factory=Backend)
    assert calls==[('connect',True),('close',True)] and not (tmp_path/'stop').exists()


def test_pre_motion_approach_failure_does_not_latch(monkeypatch,tmp_path):
    from panda_cable_grasp.real_nero import dynamic_grasp as dg
    from panda_cable_grasp.real_nero.robot import MockNeroBackend
    from panda_cable_grasp.real_nero.safety import SafetyError
    cfg=dataclasses.replace(load_config(),estop_file=str(tmp_path/'estop')); events=[]
    class Kin:
        lower=np.full(7,-3.); upper=np.full(7,3.)
        def __init__(self,cfg): pass
        def fk(self,q): return np.array([-.3,.2,.1]),np.eye(3)
        def solve(self,*args): raise ValueError('unreachable')
    class Backend:
        def __init__(self,cfg,read_only): self.cfg=cfg;self.read_only=read_only;self.tx_frames=0;self._prepared=False
        def connect(self): events.append(('connect',self.read_only))
        def close(self): events.append(('close',self.read_only))
        def state(self): return dataclasses.replace(MockNeroBackend().state(),q_rad=list(cfg.ready_pose_q_rad),
            arm_status='NORMAL',ctrl_mode='CAN_CTRL',motion_status=0)
        def set_governor(self,gov): pass
        def try_measured_hold(self): events.append('hold')
    class Tracker:
        frame_count=1;error=None
        def __init__(self,*args,**kwargs): pass
        def start(self): pass
        def stop(self): events.append('tracker_stop')
        def snapshot(self): return {'timestamp_s':time.perf_counter(),'detected':False}
    with pytest.raises(SafetyError,match='initial approach IK failed'):
        dg.run_dynamic_grasp(cfg,tmp_path/'run',confirm_fn=lambda _:True,backend_factory=Backend,
            tracker_factory=Tracker,kinematics_factory=Kin,camera_factory=lambda _:object())
    assert ('connect',True) in events and ('connect',False) not in events
    assert 'hold' not in events and not (tmp_path/'estop').exists()


def test_tracker_draws_measured_tcp_and_distance(monkeypatch):
    import cv2
    from panda_cable_grasp.real_nero import tracker_dynamic as module
    tracker=DynamicCableTracker(load_config(),camera=object())
    frame=SimpleNamespace(bgr=np.zeros((100,120,3),dtype=np.uint8),intrinsics={})
    mask=np.zeros((100,120),np.uint8); mask[45:55,20:100]=255
    result={**detection(-.32), 'mask':mask}
    snap={'pred_xy':[-.32,.22], 'raw_xy':[-.32,.22], 'vel_xy':[0.,0.], 'grasp_yaw':0.,
          'tcp_xyz':[-.3,.2,.1], 'raw_xy_err_m':.028, 'in_annulus':True}
    monkeypatch.setattr(module,'_project_base_point',lambda point,*args: (70,60) if point[2]>.05 else (20,50))
    circles=[]; texts=[]; original_circle=cv2.circle; original_text=cv2.putText
    def circle(img,center,radius,color,*args,**kwargs):
        circles.append((center,color)); return original_circle(img,center,radius,color,*args,**kwargs)
    def put_text(img,text,*args,**kwargs):
        texts.append(text); return original_text(img,text,*args,**kwargs)
    monkeypatch.setattr(cv2,'circle',circle); monkeypatch.setattr(cv2,'putText',put_text)
    tracker._render(frame,result,snap,30.)
    assert ((70,60),(255,0,220)) in circles
    assert 'd=2.8cm' in texts


@pytest.mark.parametrize('direction',[-1,1])
def test_feasible_joint_braking_stays_inside_and_obeys_acceleration(direction):
    from panda_cable_grasp.real_nero.dynamic_grasp import _braking_trajectory
    lo=np.full(7,-1.); hi=np.full(7,1.); q=np.zeros(7); v=np.zeros(7)
    q[0]=direction*.90; v[0]=direction*.40
    points=_braking_trajectory(q,v,lo,hi,1.0)
    assert points
    for point in points:
        actual=(point-q)/.02
        assert np.all(point>=lo) and np.all(point<=hi)
        assert np.max(np.abs(actual-v))/.02<=1.+1e-7
        q=point; v=actual
    assert np.allclose(v,0.)


def test_impossible_joint_braking_is_rejected_before_sending():
    from panda_cable_grasp.real_nero.dynamic_grasp import _braking_trajectory
    from panda_cable_grasp.real_nero.safety import SafetyError
    lo=np.full(7,-1.); hi=np.full(7,1.); q=np.zeros(7); v=np.zeros(7)
    q[0]=.99; v[0]=.40
    with pytest.raises(SafetyError,match='braking infeasible'):
        _braking_trajectory(q,v,lo,hi,1.5)
    assert q[0]==.99 and v[0]==.40


def test_high_speed_braking_respects_joint_limits():
    from panda_cable_grasp.real_nero.dynamic_grasp import _braking_trajectory
    from panda_cable_grasp.real_nero.safety import SafetyError
    lo=np.full(7,-1.); hi=np.full(7,1.); q=np.zeros(7); q[0]=.4
    velocity=np.zeros(7); velocity[0]=2.5
    for point in _braking_trajectory(q,velocity,lo,hi,6.):
        next_velocity=(point-q)/.02
        assert np.all(point>=lo) and np.all(point<=hi)
        assert np.max(np.abs(next_velocity-velocity))/.02<=6.+1e-7
        q=point; velocity=next_velocity
    assert np.allclose(velocity,0.)
    q[0]=.99; velocity[0]=2.5
    with pytest.raises(SafetyError,match='braking infeasible'):
        _braking_trajectory(q,velocity,lo,hi,6.)


def test_braking_preflight_rejects_path_crossing_table():
    from panda_cable_grasp.real_nero.dynamic_grasp import _preflight_braking
    from panda_cable_grasp.real_nero.safety import SafetyError
    lower=np.full(7,-1.); upper=np.full(7,1.); q=np.zeros(7); q[2]=.006
    velocity=np.zeros(7); velocity[2]=-.2
    def check(point,*,braking):
        assert braking
        if point[2]<.001: raise SafetyError('below table')
    with pytest.raises(SafetyError,match='below table'):
        _preflight_braking(q,velocity,lower,upper,1.,check)
    assert q[2]==.006 and velocity[2]==-.2
    q[2]=.08
    assert _preflight_braking(q,velocity,lower,upper,1.,check)


def test_lift_braking_from_near_table_stays_above_table():
    from panda_cable_grasp.real_nero.dynamic_grasp import _preflight_braking
    from panda_cable_grasp.real_nero.safety import SafetyError
    lower=np.full(7,-1.); upper=np.full(7,1.); q=np.zeros(7); q[2]=.009
    velocity=np.zeros(7); velocity[2]=.2
    def check(point,*,braking):
        if point[2]<.001: raise SafetyError('below table')
    points=_preflight_braking(q,velocity,lower,upper,1.,check)
    assert points and all(point[2]>=.009 for point in points)


def test_incremental_rejects_irrecoverable_joint_speed(monkeypatch):
    import mujoco
    from panda_cable_grasp.real_nero.dynamic_grasp import solve_incremental
    cfg=dataclasses.replace(load_config(),workspace_min_m=[-1.,-1.,.001],workspace_max_m=[1.,1.,.45],
                            tcp_min=[-1.,-1.,.001],tcp_max=[1.,1.,.45])
    x=np.array([0.,0.,1.]); z=np.array([1.,0.,0.]); rot=np.column_stack((x,np.cross(z,x),z))
    class Kin:
        lower=np.full(7,-1.); upper=np.full(7,1.); model=SimpleNamespace(nv=7); data=object(); body=0; dofs=list(range(7))
        def __init__(self): self.cfg=cfg
        def fk(self,q): return np.array([q[0],q[1],.1+q[2]]),rot
    monkeypatch.setattr(mujoco,'mj_jac',lambda model,data,jp,jr,point,body:jp.__setitem__((slice(None),slice(0,3)),np.eye(3)))
    q=np.zeros(7); q[0]=.99; velocity=np.zeros(7); velocity[0]=.4
    new,ok=solve_incremental(Kin(),q,[.999,0,.1],0.,previous_velocity=velocity,max_vel=.6,max_accel=1.5)
    assert not ok and np.array_equal(new,q)


def test_incremental_reserves_discrete_stopping_distance(monkeypatch):
    import mujoco
    from panda_cable_grasp.real_nero.dynamic_grasp import solve_incremental, _braking_trajectory
    cfg=dataclasses.replace(load_config(),workspace_min_m=[-1.,-1.,.001],workspace_max_m=[1.,1.,.45],
                            tcp_min=[-1.,-1.,.001],tcp_max=[1.,1.,.45])
    x=np.array([0.,0.,1.]); z=np.array([1.,0.,0.]); rot=np.column_stack((x,np.cross(z,x),z))
    class Kin:
        lower=np.full(7,-1.); upper=np.full(7,1.); model=SimpleNamespace(nv=7); data=object(); body=0; dofs=list(range(7))
        def __init__(self): self.cfg=cfg
        def fk(self,q): return np.array([q[0],q[1],.1+q[2]]),rot
    monkeypatch.setattr(mujoco,'mj_jac',lambda model,data,jp,jr,point,body:jp.__setitem__((slice(None),slice(0,3)),np.eye(3)))
    kin=Kin(); q=np.zeros(7); q[0]=.8; v=np.zeros(7); v[0]=.4; advanced=False
    for _ in range(100):
        new,ok=solve_incremental(kin,q,[.999,0,.1],0.,previous_velocity=v,max_vel=.6,max_accel=1.)
        if not ok: break
        next_v=(new-q)/.02
        assert np.max(np.abs(next_v-v))/.02<=1.+1e-7
        _braking_trajectory(new,next_v,kin.lower,kin.upper,1.)
        advanced |= new[0]>q[0]; q=new; v=next_v
    assert advanced
