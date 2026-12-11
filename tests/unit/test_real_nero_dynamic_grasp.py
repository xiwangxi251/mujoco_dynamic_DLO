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
    assert not regained['target_changed'] and regained['vel_xy'][0]==pytest.approx(.025)
    jumped=tracker.update(detection(-.22),.31)
    assert jumped['occlusion_extrapolated'] and not jumped['target_changed'] and not jumped['in_annulus']
    outside=tracker.update(detection(-.45,y=.40),.4)
    assert not outside['in_annulus']
    assert not tracker.update({**detection(-.3),'segmentation':'foreground'},.5)['detected']


def test_tracker_expanded_annulus_and_workspace_margin():
    def once(x,y): return DynamicCableTracker(load_config(),camera=object(),alpha=1.,velocity_alpha=1.).update(detection(x,y=y),1.)
    assert once(-.28,0.)['in_annulus']
    assert once(-.56*np.cos(np.pi/6),.28)['in_annulus']
    assert not once(-.56,0.)['in_annulus']  # 2 cm edge margin
    assert not once(-.50,.30)['in_annulus']


def test_tracker_prediction_capped():
    tracker=DynamicCableTracker(load_config(),camera=object(),alpha=1.,velocity_alpha=1.)
    assert tracker.lead_time_s==pytest.approx(.14)
    tracker.update(detection(-.32),0.)
    state=tracker.update(detection(-.307),.001)
    assert np.linalg.norm(np.array(state['pred_xy'])-state['filt_xy'])==pytest.approx(.06)
    tracker=DynamicCableTracker(load_config(),camera=object(),lead_time_s=0.,alpha=1.,velocity_alpha=1.)
    tracker.update(detection(-.32),0.)
    state=tracker.update(detection(-.307),.001)
    assert state['pred_xy']==pytest.approx(state['filt_xy'])


def test_planner_feedforward_and_raw_window_are_safely_gated():
    from panda_cable_grasp.real_nero.dynamic_grasp import DynamicGraspPlanner
    cfg=load_config(); pos=[-.35,.30,.09]
    obs={'detected':True,'in_annulus':True,'pred_xy':[-.30,.30],'raw_xy':[-.35,.30],
         'vel_xy':[.4,0.],'grasp_yaw':0.}
    planner=DynamicGraspPlanner(cfg)
    command=planner.step(obs,pos,0.,0.)
    assert command['window_ready'] and command['phase']=='DESCEND'
    assert command['raw_xy_err_m']==pytest.approx(0.) and command['xy_err_m']>.035
    assert command['target_vel_xy']==pytest.approx([.35,0.])
    for changed in ({'detected':False},{'occlusion_extrapolated':True},
                    {'pred_xy':[cfg.workspace_max_m[0]+.01,.30]},
                    {'raw_xy':[cfg.workspace_min_m[0]-.01,.30]}):
        other=DynamicGraspPlanner(cfg,track_only=True)
        got=other.step({**obs,**changed},pos,0.,0.)
        if 'raw_xy' in changed: assert not got['window_ready']
        else: assert got['target_vel_xy']==pytest.approx([0.,0.])
    close=DynamicGraspPlanner(cfg); close.phase='CLOSE'; close.close_sent_at=0.; close.locked_yaw=0.
    assert close.step(obs,pos,0.,.1,gripper_width_m=.02)['target_vel_xy']==pytest.approx([.315,0.])
    lift=DynamicGraspPlanner(cfg); lift.phase='LIFT'; lift.locked_yaw=0.
    assert lift.step(obs,pos,0.,0.,gripper_width_m=.02)['target_vel_xy']==pytest.approx([0.,0.])


def test_constant_speed_tracking_with_feedforward_and_moving_descent(monkeypatch,tmp_path):
    import mujoco
    from panda_cable_grasp.real_nero import dynamic_grasp as dg
    cfg=load_config(); dt=.02; speed=.20
    x=np.array([0.,0.,1.]); z=np.array([1.,0.,0.]); rot=np.column_stack((x,np.cross(z,x),z))
    class Kin:
        lower=np.full(7,-2.); upper=np.full(7,2.); model=SimpleNamespace(nv=7); data=object(); body=0; dofs=list(range(7))
        def __init__(self): self.cfg=cfg
        def fk(self,q): return np.array(q[:3]),rot
    monkeypatch.setattr(mujoco,'mj_jac',lambda model,data,jp,jr,point,body:jp.__setitem__((slice(None),slice(0,3)),np.eye(3)))
    def run(feedforward):
        planner=dg.DynamicGraspPlanner(cfg); kin=Kin()
        q=np.array([-.50,.30,.09,0.,0.,0.,0.]); measured=q.copy(); velocity=np.zeros(7)
        errors=[]; rows=[]; trigger=None
        for i in range(62):
            t=i*dt; raw=np.array([-.45+speed*t,.30]); observed=raw-np.array([speed*.04,0.]); pred=observed+np.array([speed*.14,0.])
            obs={'detected':True,'in_annulus':True,'pred_xy':pred,'raw_xy':observed,'raw_target_xyz':[*observed,.006],
                 'vel_xy':[speed,0.],'grasp_yaw':0.}
            command=planner.step(obs,measured[:3],0.,t,allow_descent=i>=55)
            if command['phase']=='DESCEND' and trigger is None: trigger=(i,speed,command['window_ready'])
            if i<55: errors.append(float(np.linalg.norm(measured[:2]-raw)))
            before=q.copy()
            q,valid=dg.solve_incremental(kin,q,command['target_xyz'],command['target_yaw'],
                previous_velocity=velocity,max_vel=2.,max_accel=6.,phase=command['phase'],
                target_vel_xy=command['target_vel_xy'] if feedforward else None)
            assert valid
            velocity=(q-before)/dt
            measured+=.2*(q-measured)
            row={'t_s':t,'phase':command['phase'],'target_xyz':command['target_xyz'],
                 'target_changed':i==0,'actual_grasped_point':None,'action_delta_q_rad':(q-before).tolist(),
                 'raw_target_xyz':obs['raw_target_xyz'],'actual_target_xyz':[*raw,.006],'measured_q_rad':measured.tolist(),
                 'target_vel_xy':command['target_vel_xy'],'window_ready':command['window_ready']}
            if not rows: assert {'t_s','phase','target_xyz','target_changed','actual_grasped_point','action_delta_q_rad'}<=row.keys()
            rows.append(row)
        (tmp_path/('with_ff.jsonl' if feedforward else 'without_ff.jsonl')).write_text(
            ''.join(json.dumps(row)+'\n' for row in rows),encoding='utf-8')
        return float(np.mean(errors[-15:])),trigger
    baseline,_=run(False)
    actual,trigger=run(True)
    print(f'constant-speed steady raw XY error: feedforward={actual*1000:.3f} mm, baseline={baseline*1000:.3f} mm')
    assert actual<.020 and actual<baseline*.8
    assert trigger is not None and trigger[1]==pytest.approx(.2) and trigger[2]


def test_dynamic_config_hard_limits():
    cfg=DynamicGraspConfig()
    assert cfg.grasp_z_m(load_config())==pytest.approx(.005)
    assert cfg.lead_time_s==.14 and cfg.hover_z_m==.09
    assert DynamicGraspConfig(lead_time_s=0).lead_time_s==0
    assert DynamicGraspConfig(lead_time_s=.6).lead_time_s==.6
    assert cfg.max_vel_rad_s==.80 and cfg.max_accel_rad_s2==pytest.approx(2.4) and cfg.effective_speed_percent==65
    assert DynamicGraspConfig(max_vel_rad_s=2.5).effective_speed_percent==100
    assert DynamicGraspConfig(max_vel_rad_s=2.5).tracking_tol_rad==pytest.approx(.53)
    assert DynamicGraspConfig(max_vel_rad_s=1.5,speed_percent=22,max_accel_rad_s2=2.).effective_speed_percent==22
    for value in (.40,1.5,2.5):
        assert DynamicGraspConfig(max_vel_rad_s=value).max_vel_rad_s==value
    for kwargs in ({'max_vel_rad_s':2.51},{'max_accel_rad_s2':6.01},{'speed_percent':101},{'speed_percent':9},{'tracking_tol_rad':.601},{'lead_time_s':.61},{'lead_time_s':-.01}):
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


@pytest.mark.parametrize('previous',['DESCEND','RECOVER'])
def test_return_to_tracking_resets_committed_phase_clock(previous):
    from panda_cable_grasp.real_nero.dynamic_grasp import _GraspPhaseClock
    clock=_GraspPhaseClock(0.,25.)
    clock.check('DESCEND',1.)
    assert clock.committed_at==1.
    clock.transition(previous,'TRACK')
    assert clock.committed_at is None
    clock.check('TRACK',11.1)
    clock.check('DESCEND',11.2)
    assert clock.committed_at==pytest.approx(11.2)


def test_window_is_immediate_and_does_not_require_slow_cable():
    from panda_cable_grasp.real_nero.dynamic_grasp import DynamicGraspPlanner
    planner=DynamicGraspPlanner(load_config()); planner.phase='TRACK'
    obs={'detected':True,'in_annulus':True,'pred_xy':[-.31,.22],'grasp_yaw':0.,'speed_m_s':.25}
    assert planner.step(obs,[-.31,.22,.09],0.,0.)['phase']=='DESCEND'


def test_occlusion_continues_committed_descent_but_cannot_start_it():
    from panda_cable_grasp.real_nero.dynamic_grasp import DynamicGraspPlanner
    cfg=load_config()
    obs={'detected':True,'in_annulus':False,'occlusion_extrapolated':True,
         'pred_xy':[-.30,.22],'vel_xy':[.02,0.],'grasp_yaw':0.}
    tracking=DynamicGraspPlanner(cfg)
    assert tracking.step({**obs,'in_annulus':True},[-.30,.22,.09],0.,0.)['phase']=='TRACK'
    planner=DynamicGraspPlanner(cfg); planner.phase='DESCEND'; planner.phase_started=0.
    result=planner.step(obs,[-.314,.22,.04],0.,.2,gripper_width_m=.07)
    assert result['phase']=='DESCEND' and result['target_xyz'][2]<.04 and result['gripper'] is None
    assert result['target_xyz'][0]==pytest.approx(-.30+.02*.02)
    still_inside=planner.step({**obs,'occlusion_extrapolated':False},[-.30,.22,.03],0.,.3,gripper_width_m=.07)
    assert still_inside['phase']=='DESCEND'
    close=planner.step(obs,[-.30,.22,.009],0.,.4,gripper_width_m=.07)
    assert close['phase']=='CLOSE' and close['gripper']=='close'


def test_outside_extrapolation_holds_descent_and_real_outside_returns_tracking():
    from panda_cable_grasp.real_nero.dynamic_grasp import DynamicGraspPlanner
    cfg=load_config(); planner=DynamicGraspPlanner(cfg); planner.phase='DESCEND'; planner.phase_started=0.
    obs={'detected':True,'in_annulus':False,'occlusion_extrapolated':True,
         'pred_xy':[cfg.workspace_min_m[0]-.1,.22],'vel_xy':[0.,0.],'grasp_yaw':0.}
    held=planner.step(obs,[-.31,.22,.04],0.,.2,gripper_width_m=.07)
    assert held['phase']=='DESCEND' and held['target_xyz'][2]==pytest.approx(.04) and held['gripper'] is None
    assert held['extrapolation_safe'] is False
    real=planner.step({**obs,'occlusion_extrapolated':False},[-.31,.22,.04],0.,.3,gripper_width_m=.07)
    assert real['phase']=='TRACK' and real['target_xyz'][2]==pytest.approx(planner.cfg.hover_z_m)
    planner.phase='DESCEND'; planner.phase_started=.3
    real=planner.step({**obs,'occlusion_extrapolated':False,'pred_xy':[-.30,.22],
                       'raw_target_xyz':[cfg.workspace_min_m[0]-.1,.22,.006]},[-.31,.22,.04],0.,.4,gripper_width_m=.07)
    assert real['phase']=='TRACK'


def test_workspace_projection_nearest_points_and_invalid_inputs():
    from panda_cable_grasp.real_nero.dynamic_grasp import _project_xy_to_workspace, _valid_dynamic_target
    cfg=dataclasses.replace(load_config(),workspace_min_m=[-.6,-.6,.001],workspace_max_m=[.6,.6,.45],
                            tcp_min=[-.6,-.6,.001],tcp_max=[.6,.6,.45])
    for source,expected in [([.35,.1],[.35,.1]),([.8,0.],[.55,0.]),([.1,0.],[.29,0.]),([0.,0.],[.29,0.])]:
        result=_project_xy_to_workspace(cfg,source)
        assert result==pytest.approx(expected)
        assert _valid_dynamic_target(cfg,[*result,.09])
    narrow=dataclasses.replace(cfg,workspace_min_m=[-.5,.30,.001],workspace_max_m=[-.2,.50,.45],
                              tcp_min=[-.5,.30,.001],tcp_max=[-.2,.50,.45])
    result=_project_xy_to_workspace(narrow,[-.7,2.])
    assert result==pytest.approx([-(.55**2-.49**2)**.5,.49])
    assert _valid_dynamic_target(narrow,[*result,.09])
    with pytest.raises(ValueError): _project_xy_to_workspace(cfg,[float('nan'),0.])
    empty=dataclasses.replace(cfg,workspace_min_m=[.01,.01,.001],workspace_max_m=[.1,.1,.45],
                              tcp_min=[.01,.01,.001],tcp_max=[.1,.1,.45])
    with pytest.raises(ValueError,match='empty workspace'): _project_xy_to_workspace(empty,[0.,0.])


def test_outside_target_tracks_projection_without_grasp_then_transitions():
    from panda_cable_grasp.real_nero.dynamic_grasp import DynamicGraspPlanner, _project_xy_to_workspace
    cfg=load_config(); planner=DynamicGraspPlanner(cfg)
    outside=[cfg.workspace_min_m[0]-.03,.22]
    edge=_project_xy_to_workspace(cfg,outside)
    obs={'detected':True,'in_annulus':True,'pred_xy':outside,'grasp_yaw':.3,'vel_xy':[0.,0.]}
    pos=[*edge,.09]
    result=planner.step(obs,pos,.3,0.)
    assert result['phase']=='TRACK' and not result['window_ready'] and result['gripper'] is None
    assert result['target_xyz'][:2]==pytest.approx(edge)
    assert result['target_yaw']==pytest.approx(.3)
    obs['pred_xy']=edge.tolist()
    result=planner.step(obs,pos,.3,.02)
    assert result['phase']=='DESCEND' and result['window_ready']
    obs['pred_xy']=outside
    result=planner.step(obs,[*edge,.02],.3,.04,gripper_width_m=.07)
    assert result['phase']=='TRACK' and result['gripper'] is None and result['target_xyz'][2]==pytest.approx(.09)


@pytest.mark.parametrize('phase',['TRACK','DESCEND','CLOSE'])
def test_projected_control_target_stays_in_workspace_with_feedforward(phase):
    from panda_cable_grasp.real_nero.dynamic_grasp import DynamicGraspPlanner, _valid_dynamic_target
    cfg=load_config(); planner=DynamicGraspPlanner(cfg); planner.phase=phase
    obs={'detected':True,'in_annulus':False,'pred_xy':[cfg.workspace_min_m[0]-.10,.22],
         'grasp_yaw':0.,'vel_xy':[-5.,0.]}
    command=planner.step(obs,[-.31,.22,.09],0.,0.,gripper_width_m=.07)
    assert _valid_dynamic_target(cfg,command['target_xyz'])
    assert not command['window_ready']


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
    q_low[2]=-.05
    recovered,ok=solve_incremental(Kin(),q_low,[.01,0,.09],yaw,track_only=True)
    assert ok and recovered[2]>q_low[2]


def test_track_only_low_at_joint_limit_prioritizes_lift(monkeypatch):
    import mujoco
    cfg=dataclasses.replace(load_config(),workspace_min_m=[-1.,-1.,.001],workspace_max_m=[1.,1.,.45],tcp_min=[-1.,-1.,.001],tcp_max=[1.,1.,.45])
    rot=np.column_stack(([0.,0.,1.],[0.,-1.,0.],[1.,0.,0.]))
    class Kin:
        lower=np.full(7,-1.); upper=np.full(7,1.); model=SimpleNamespace(nv=7); data=object(); body=0; dofs=list(range(7))
        def __init__(self): self.cfg=cfg
        def fk(self,q): return np.array([q[0],q[1],.1+q[2]]),rot
    def jac(model,data,jp,jr,point,body):
        jp[:3,:3]=np.eye(3); jp[2,0]=-.5
        jr[2,2]=1.; jr[2,6]=2.
    monkeypatch.setattr(mujoco,'mj_jac',jac)
    q=np.zeros(7); q[2]=-.048; q[6]=1.
    step,valid=solve_incremental(Kin(),q,[.14,0.,.09],1.2,track_only=True,phase='TRACK',max_vel=.8,max_accel=2.4)
    assert valid and Kin().fk(step)[0][2] > Kin().fk(q)[0][2]
    assert np.all(step>=Kin.lower) and np.all(step<=Kin.upper)


def test_track_preview_uses_injected_tracker_and_saves_metrics(tmp_path):
    class Fake:
        error=None; frame_count=1
        def __init__(self,cfg,lead_time_s,frame_callback,video_path): assert lead_time_s==.14; self.video_path=video_path
        def start(self): self.video_path.write_bytes(b'fake test video')
        def stop(self): pass
        def snapshot(self): return {'detected':True,'raw_target_xyz':[-.3,.2,.006]}
    out=tmp_path/'track'
    result=track_preview(load_config(),out,duration_s=.11,tracker_factory=Fake)
    assert result['status']=='completed' and result['tx_frames']==0
    assert len((out/'trajectory.jsonl').read_text().splitlines())>=1
    assert json.loads((out/'result.json').read_text())['status']=='completed'


def test_track_preview_wrist_fusion_is_read_only_and_records_alignment(tmp_path):
    import time
    events=[]; poses=[]; wrist=object()
    class Backend:
        tx_frames=0
        def __init__(self,cfg,read_only): assert read_only is True; events.append('backend')
        def connect(self): events.append('connect')
        def close(self): events.append('close')
        def state(self):
            now=time.perf_counter_ns()
            return SimpleNamespace(host_mono_ns=now,flange_mono_ns=now,flange_pose_m_rad=[1,2,3,0,0,0],tcp_pose_m_rad=[1,2,.07,0,0,0])
    class Tracker:
        error=None; frame_count=2
        def __init__(self,cfg,**kwargs):
            assert kwargs['use_wrist_fusion'] and kwargs['wrist_camera'] is wrist
            self.path=kwargs['video_path']
        def start(self): self.path.write_bytes(b'fake video')
        def stop(self): events.append('tracker_stop')
        def update_robot_pose(self,flange,tcp,stamp): poses.append((flange,tcp,stamp))
        def snapshot(self): return {'timestamp_s':1.,'detected':True,'detection_source':'fused','top_raw_xy':[-.3,.2],'wrist_raw_xy':[-.297,.204]}
    out=tmp_path/'fusion'
    result=track_preview(load_config(),out,duration_s=.08,tracker_factory=Tracker,use_wrist_fusion=True,
                         backend_factory=Backend,wrist_camera_factory=lambda cfg:wrist)
    assert events==['backend','connect','tracker_stop','close'] and len(poses)>=2
    assert poses[0][1]==[1,2,.07] and result['tx_frames']==0
    assert result['top_wrist_diff_mm']['median']==pytest.approx(5.)
    rows=[json.loads(row) for row in (out/'trajectory.jsonl').read_text().splitlines()]
    assert rows[0]['detection_source']=='fused' and rows[0]['wrist_raw_xy']==[-.297,.204]
    assert not (out/'wrist_rgb.mp4').exists()


def test_track_preview_closes_and_reports_nonzero_transmissions(tmp_path):
    events=[]
    class Backend:
        tx_frames=1
        def __init__(self,cfg,read_only): assert read_only
        def connect(self): pass
        def close(self): events.append('closed')
        def state(self): return None
    class Tracker:
        error=None; frame_count=1
        def __init__(self,cfg,**kwargs): pass
        def start(self): pass
        def stop(self): events.append('stopped')
        def snapshot(self): return {}
    out=tmp_path/'violation'
    with pytest.raises(RuntimeError,match='CAN transmission violation'):
        track_preview(load_config(),out,duration_s=.01,use_wrist_fusion=True,backend_factory=Backend,tracker_factory=Tracker)
    assert events==['stopped','closed']
    assert json.loads((out/'result.json').read_text())['status']=='error'


def test_track_preview_does_not_feed_stale_flange_pose(tmp_path):
    class Backend:
        tx_frames=0
        def __init__(self,cfg,read_only): assert read_only
        def connect(self): pass
        def close(self): pass
        def state(self):
            now=time.perf_counter_ns()
            return SimpleNamespace(host_mono_ns=now,flange_mono_ns=now-151_000_000,
                                   flange_pose_m_rad=[0]*6,tcp_pose_m_rad=[0]*6)
    class Tracker:
        error=None; frame_count=1
        def __init__(self,cfg,**kwargs): pass
        def start(self): pass
        def stop(self): pass
        def update_robot_pose(self,*args): pytest.fail('stale flange pose must not be used')
        def snapshot(self): return {}
    track_preview(load_config(),tmp_path/'stale',duration_s=.03,use_wrist_fusion=True,
                  backend_factory=Backend,tracker_factory=Tracker)


def test_track_preview_single_camera_never_constructs_readonly_backend(tmp_path):
    def forbidden(*args,**kwargs): pytest.fail('single camera must not access hardware backend or wrist camera')
    class Tracker:
        error=None; frame_count=1
        def __init__(self,cfg,**kwargs): assert 'wrist_camera' not in kwargs
        def start(self): pass
        def stop(self): pass
        def snapshot(self): return {}
    track_preview(load_config(),tmp_path/'single',duration_s=.01,tracker_factory=Tracker,
                  backend_factory=forbidden,wrist_camera_factory=forbidden)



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
    assert planner.step(obs,position,0.,0.)['target_xyz'][2]==pytest.approx(.065)
    planner.phase='LIFT'
    assert planner.step(obs,position,0.,0.,gripper_width_m=.020)['target_xyz'][2]==pytest.approx(planner.cfg.lift_z_m)


def test_descent_landing_flare_and_continuous_xy_tracking():
    from panda_cable_grasp.real_nero.dynamic_grasp import DynamicGraspPlanner
    cfg=load_config(); planner=DynamicGraspPlanner(cfg,DynamicGraspConfig(max_vel_rad_s=2.5))
    planner.phase='DESCEND'
    obs={'detected':True,'in_annulus':True,'pred_xy':[-.27,.25], 'grasp_yaw':0.,'speed_m_s':0.}
    pos=np.array([-.31,.22,.04]); result=planner.step(obs,pos,0.,0.)
    assert result['target_xyz'][:2]==pytest.approx([-.27,.25])
    assert result['target_xyz'][2]==pytest.approx(.028)
    pos=np.array([-.30,.23,.019]); result=planner.step(obs,pos,0.,.02)
    assert result['target_xyz'][:2]==pytest.approx([-.27,.25])
    pos=np.array([-.29,.24,.018]); result=planner.step(obs,pos,0.,.04)
    assert result['target_xyz'][:2]==pytest.approx([-.27,.25])
    obs['pred_xy']=[-.20,.35]
    assert planner.step(obs,pos,0.,.06)['target_xyz'][:2]==pytest.approx([-.20,.35])
    pos[2]=.009
    assert planner.step(obs,pos,0.,.08)['phase']=='CLOSE'
    lost=DynamicGraspPlanner(cfg); lost.phase='DESCEND'
    obs.update(detected=False,pred_xy=None)
    assert lost.step(obs,[-.31,.22,.06],0.,0.)['target_xyz'][:2]==pytest.approx([-.31,.22])
    obs.update(detected=True,pred_xy=[-.25,.3])
    assert lost.step(obs,[-.31,.22,.055],0.,.02)['target_xyz'][:2]==pytest.approx([-.25,.30])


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
    assert result['target_xyz'][:2]==pytest.approx([-.27,.26])
    assert planner.locked_xy is None


@pytest.mark.parametrize('error,step',[(.0349,.035),(.0351,.012)])
def test_descent_carrot_and_live_xy_prediction(error,step):
    from panda_cable_grasp.real_nero.dynamic_grasp import DynamicGraspPlanner
    planner=DynamicGraspPlanner(load_config()); planner.phase='DESCEND'
    obs={'detected':True,'in_annulus':True,'pred_xy':[-.31+error,.22],
         'vel_xy':[.05,0.],'grasp_yaw':0.}
    cmd=planner.step(obs,[-.31,.22,.10],0.,0.)
    assert cmd['target_xyz'][:2]==pytest.approx([-.31+error+.001,.22])
    assert cmd['target_xyz'][2]==pytest.approx(.10-step)
    cmd=planner.step(obs,[-.31,.22,.010],0.,.02)
    assert cmd['target_xyz'][2]>=planner.cfg.grasp_z_m(planner.site_cfg)


def test_real_kinematics_descent_step_corrects_moving_xy():
    from panda_cable_grasp.real_nero.dynamic_grasp import DynamicGraspPlanner
    from panda_cable_grasp.real_nero.ik import NeroKinematics
    kin=NeroKinematics(); q=np.asarray(kin.solve(kin.cfg.ready_pose_q_rad,[-.30,.20,.10],2.8)['q_rad'])
    pos,rot=kin.fk(q); yaw=float(np.arctan2(rot[1,2],rot[0,2]))
    planner=DynamicGraspPlanner(kin.cfg); planner.phase='DESCEND'
    obs={'detected':True,'in_annulus':True,'pred_xy':[pos[0]+.02,pos[1]],'vel_xy':[.05,0.],'grasp_yaw':yaw}
    command=planner.step(obs,pos,yaw,0.)
    result,valid=solve_incremental(kin,q,command['target_xyz'],yaw,max_vel=.8,max_accel=2.4,phase='DESCEND')
    point,_=kin.fk(result)
    assert valid and point[0]-pos[0]>1e-5 and point[2]<pos[2]
    assert np.max(np.abs((result-q)/.02))<=2.4*.02+1e-8
    assert np.all(result>=kin.lower) and np.all(result<=kin.upper) and point[2]>=kin.cfg.table_min_z_m


def test_incremental_weighted_progress_accepts_xy_priority(monkeypatch):
    import mujoco
    cfg=dataclasses.replace(load_config(),workspace_min_m=[-1.,-1.,.001],workspace_max_m=[1.,1.,.45],
                            tcp_min=[-1.,-1.,.001],tcp_max=[1.,1.,.45])
    x=np.array([0.,0.,1.]); z=np.array([1.,0.,0.]); rot=np.column_stack((x,np.cross(z,x),z))
    class Kin:
        lower=np.full(7,-1.); upper=np.full(7,1.); model=SimpleNamespace(nv=7); data=object(); body=0; dofs=list(range(7))
        def __init__(self): self.cfg=cfg
        def fk(self,q): return np.array([q[0],0.,.1+q[0]]),rot
    def jac(model,data,jp,jr,point,body): jp[0,0]=jp[2,0]=1.
    monkeypatch.setattr(mujoco,'mj_jac',jac)
    q=np.zeros(7); target=np.array([.025,0.,.065])
    result,valid=solve_incremental(Kin(),q,target,0.,max_vel=.8,max_accel=2.4,phase='DESCEND')
    assert valid and result[0]>1e-4
    balanced,valid=solve_incremental(Kin(),q,target,0.,max_vel=.8,max_accel=2.4)
    assert valid and balanced[0]<0
    before=np.linalg.norm(target-Kin().fk(q)[0]); after=np.linalg.norm(target-Kin().fk(result)[0])
    assert after>before  # XY-weighted improvement can initially increase ordinary distance.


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
    assert following['target_xyz'][0]==pytest.approx(-.30+.90*.1*.02)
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
        cmd=planner.step(noisy,[-.30,.24,.04+i*.02],1.8,.46+i*.02,gripper_width_m=.020)
        assert cmd['target_xyz']==pytest.approx([-.31,.22,planner.cfg.lift_z_m])
        assert cmd['target_yaw']==pytest.approx(.38)
    done=planner.step({'detected':False},[-.30,.24,.135],-1.1,.6,gripper_width_m=.020)
    assert done['phase']=='DONE' and done['target_yaw']==pytest.approx(.38)


@pytest.mark.parametrize('retries,can_retry,expected',[(0,True,'RECOVER'),(2,True,'FAILED'),(0,False,'FAILED')])
def test_lift_slip_debounce_prevents_false_completion(retries,can_retry,expected):
    from panda_cable_grasp.real_nero.dynamic_grasp import DynamicGraspPlanner
    planner=DynamicGraspPlanner(load_config()); planner.phase='LIFT'; planner.retries=retries
    planner.locked_xy=np.array([-.31,.22]); planner.locked_yaw=0.
    obs={'detected':False}; pos=[-.31,.22,.14]
    assert planner.step(obs,pos,0.,1.,gripper_width_m=.003,can_retry=can_retry)['phase']=='LIFT'
    assert planner.step(obs,pos,0.,1.159,gripper_width_m=.003,can_retry=can_retry)['phase']=='LIFT'
    slipped=planner.step(obs,pos,0.,1.16,gripper_width_m=.003,can_retry=can_retry)
    assert slipped['phase']==expected and slipped['slip_count']==1
    assert slipped['gripper']==('open' if expected=='RECOVER' else None)
    assert slipped['retries']==retries+(expected=='RECOVER')


def test_lift_transient_narrow_width_resets_slip_timer():
    from panda_cable_grasp.real_nero.dynamic_grasp import DynamicGraspPlanner
    planner=DynamicGraspPlanner(load_config()); planner.phase='LIFT'
    obs={'detected':False}; pos=[-.31,.22,.10]
    planner.step(obs,pos,0.,0.,gripper_width_m=.003)
    planner.step(obs,pos,0.,.1,gripper_width_m=.005)
    assert planner.step(obs,pos,0.,.2,gripper_width_m=.003)['phase']=='LIFT'
    assert planner.step(obs,pos,0.,.35,gripper_width_m=.003)['phase']=='LIFT'
    assert planner.step(obs,pos,0.,.36,gripper_width_m=.003)['phase']=='RECOVER'


def test_edge_lift_finishes_after_wait_only_with_secure_width():
    from panda_cable_grasp.real_nero.dynamic_grasp import DynamicGraspPlanner
    planner=DynamicGraspPlanner(load_config()); planner.phase='LIFT'; planner.phase_started=1.
    obs={'detected':False}; pos=[-.31,.22,.11]
    assert planner.step(obs,pos,0.,2.49,gripper_width_m=.006)['phase']=='LIFT'
    assert planner.step(obs,pos,0.,2.5,gripper_width_m=.006)['phase']=='DONE'
    planner=DynamicGraspPlanner(load_config()); planner.phase='LIFT'; planner.phase_started=1.
    assert planner.step(obs,pos,0.,2.5,gripper_width_m=.005)['phase']=='LIFT'
    assert planner.step(obs,[-.31,.22,.094],0.,2.6,gripper_width_m=.02)['phase']=='LIFT'
    assert planner.step(obs,[-.31,.22,.135],0.,2.61,gripper_width_m=.02)['phase']=='DONE'


def test_recover_tracks_only_after_safe_height():
    from panda_cable_grasp.real_nero.dynamic_grasp import DynamicGraspPlanner, _project_xy_to_workspace
    planner=DynamicGraspPlanner(load_config()); planner.phase='RECOVER'
    planner.locked_xy=np.array([-.31,.22]); planner.locked_yaw=0.
    obs={'detected':True,'pred_xy':[-.28,.24],'grasp_yaw':.3,'vel_xy':[.1,0.]}
    below=planner.step(obs,[-.31,.22,.054],0.,0.)
    assert below['target_xyz'][:2]==pytest.approx(planner.locked_xy)
    above=planner.step(obs,[-.31,.22,.055],0.,.02)
    assert above['target_xyz'][:2]==pytest.approx(_project_xy_to_workspace(planner.site_cfg,[-.28+.8*.1*.02,.24]))
    assert above['target_xyz'][2]==pytest.approx(planner.cfg.hover_z_m)
    lost=planner.step({'detected':False},[-.31,.22,.06],0.,.04)
    assert lost['target_xyz'][:2]==pytest.approx(planner.locked_xy)


def test_track_waits_for_height_and_detection():
    from panda_cable_grasp.real_nero.dynamic_grasp import DynamicGraspPlanner
    planner=DynamicGraspPlanner(load_config())
    obs={'detected':True,'in_annulus':True,'pred_xy':[-.31,.22],'grasp_yaw':0.,'vel_xy':[0.,0.]}
    high=planner.step(obs,[-.31,.22,.24],0.,0.)
    assert high['phase']=='TRACK' and not high['window_ready'] and high['target_xyz'][2]==pytest.approx(.09)
    missing=planner.step({'detected':False},[-.31,.22,.24],0.,.02)
    assert missing['phase']=='TRACK' and missing['target_xyz']==pytest.approx([-.31,.22,.24])
    low=planner.step(obs,[-.31,.22,.13],0.,.04)
    assert low['phase']=='DESCEND' and low['window_ready']


@pytest.mark.parametrize('outside_xy',[False,True])
def test_ready_start_tracks_with_real_bounded_solver(monkeypatch,tmp_path,outside_xy):
    import threading
    from scipy.spatial.transform import Rotation
    from panda_cable_grasp.real_nero import dynamic_grasp as dg, static_grasp as sg
    from panda_cable_grasp.real_nero.ik import NeroKinematics
    from panda_cable_grasp.real_nero.robot import MockNeroBackend
    cfg=dataclasses.replace(load_config(),estop_file=str(tmp_path/'stop'))
    if outside_xy:
        hi=list(cfg.workspace_max_m); hi[0]=-.24
        cfg=dataclasses.replace(cfg,workspace_max_m=hi,tcp_max=hi)
    kin=NeroKinematics(cfg); start=np.asarray(cfg.ready_pose_q_rad,dtype=float)
    start_xyz,start_rot=kin.fk(start)
    assert start_xyz[2]==pytest.approx(.245,abs=.001)
    if outside_xy: assert start_xyz[0]>cfg.workspace_max_m[0]
    yaw=float(np.arctan2(start_rot[1,2],start_rot[0,2]))
    clock=SimpleNamespace(now=10.)
    monkeypatch.setattr(dg,'time',SimpleNamespace(monotonic=lambda:clock.now,perf_counter=lambda:clock.now,
        perf_counter_ns=lambda:int(clock.now*1e9),time_ns=lambda:int(clock.now*1e9),
        sleep=lambda dt:setattr(clock,'now',clock.now+max(0.,dt))))
    monkeypatch.setattr(sg,'time',dg.time)
    monkeypatch.setattr(kin,'solve',lambda *a,**k:pytest.fail('global IK must not run'))
    calls=[]; bounded=dg.solve_bounded_full6
    def counted(*args,**kwargs): calls.append(1); return bounded(*args,**kwargs)
    monkeypatch.setattr(dg,'solve_bounded_full6',counted)
    class Backend:
        def __init__(self,cfg,read_only):
            self.cfg=cfg; self.read_only=read_only; self.q=start.copy(); self.width=cfg.open_width_m
            self.tx_frames=0; self._prepared=False
        def connect(self): pass
        def close(self): pass
        def set_governor(self,gov): self.gov=gov
        def state(self):
            xyz,rot=kin.fk(self.q)
            return dataclasses.replace(MockNeroBackend().state(),q_rad=self.q.tolist(),
                tcp_pose_m_rad=[*xyz,*Rotation.from_matrix(rot).as_euler('xyz')],gripper_width_m=self.width,
                arm_status='NORMAL',ctrl_mode='CAN_CTRL',motion_status=0)
        def _checked_state(self,**kwargs): return self.state()
        def prepare_streaming(self,q,**kwargs):
            state=kwargs['before_seed_motion'](); self._prepared=True; return state
        def set_gripper(self,width,force): self.width=.02 if width==0 else width
        def send_move_js_trajectory_point(self,q,**kwargs):
            self.q=np.asarray(q); self.tx_frames+=1; self.gov.check(self.state(),kind='trajectory',read_only=False)
            return self.state()
        def try_measured_hold(self): pass
    class Tracker:
        frame_count=1; error=None
        def __init__(self,cfg,camera,lead_time_s,frame_callback,video_path):
            self.video_path=video_path; self.phase=''; self.control_status={}
        def start(self): self.video_path.write_bytes(b'mock video'); self.started=clock.now
        def stop(self): pass
        def snapshot(self):
            return {'timestamp_s':clock.now,'detected':clock.now-self.started>=.50,'in_annulus':True,'pred_xy':[-.31,.22],
                    'raw_target_xyz':[-.31,.22,.006],'vel_xy':[0.,0.],'grasp_yaw':yaw}
    out=tmp_path/'run'
    result=dg.run_dynamic_grasp(cfg,out,duration_s=20.,confirm_fn=lambda _:True,
        stop_event=threading.Event(),backend_factory=Backend,kinematics_factory=lambda _:kin,
        tracker_factory=Tracker,camera_factory=lambda _:object())
    rows=[json.loads(line) for line in (out/'trajectory.jsonl').read_text().splitlines()]
    assert calls and result['status']=='completed' and rows[0]['phase']=='TRACK'
    missing=[r for r in rows if not r['detected'] and r['phase']=='TRACK']
    assert missing and all(np.allclose(r['cmd_q_rad'],start) for r in missing)
    assert {'TRACK','DESCEND','CLOSE','LIFT'} <= {r['phase'] for r in rows}
    assert np.linalg.norm(np.asarray(rows[-1]['meas_tcp'][:2])-[-.31,.22]) < np.linalg.norm(start_xyz[:2]-[-.31,.22])
    assert min(r['meas_tcp'][2] for r in rows)>=cfg.table_min_z_m
    q=np.asarray([start]+[r['cmd_q_rad'] for r in rows]); v=np.diff(q,axis=0)/.02
    assert np.max(np.abs(v))<=dg.DynamicGraspConfig().max_vel_rad_s+1e-7
    assert np.max(np.abs(np.diff(v,axis=0)))/.02<=dg.DynamicGraspConfig().max_accel_rad_s2+1e-6


@pytest.mark.parametrize('scenario', ['complete','sticky_a2','sticky_a3','late_trigger','lift_jitter','lift_camera_failure','empty_then_success','lift_slip_retry','follow_close','descent_brake_close','descent_brake_half','descent_brake_retry','soft_stop','estop','release_jitter','release_excess','brake_low','brake_recover','brake_near_limit','brake_xy_edge','approach_edge','approach_edge_fallback','reuse_solution','already_open','target_moved','send_latency'])
def test_injected_full_dynamic_execution(monkeypatch, tmp_path, scenario):
    import cv2
    import threading
    from panda_cable_grasp.real_nero import dynamic_grasp as dg
    from panda_cable_grasp.real_nero.robot import MockNeroBackend
    from panda_cable_grasp.real_nero.safety import SafetyError
    cfg=dataclasses.replace(load_config(),estop_file=str(tmp_path/'estop'))
    if scenario=='brake_xy_edge':
        hi=list(cfg.workspace_max_m); hi[0]=-.29
        cfg=dataclasses.replace(cfg,workspace_max_m=hi,tcp_max=hi)
    stop=threading.Event(); events=[]; backends=[]; trackers=[]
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
        def solve(self,*args): pytest.fail('global IK must not run')
    class Backend:
        def __init__(self,cfg,read_only):
            self.cfg=cfg; self.read_only=read_only; self.tx_frames=0; self._prepared=False; self.connected=False
            self.q=[-.31,.22,.1,0.,0.,0.,0.]; self.width=cfg.open_width_m if scenario=='already_open' else .01; self.counter=0
            backends.append(self)
            if scenario=='brake_near_limit': self.q[3]=1.78
        def connect(self): self.connected=True; events.append(('connect',self.read_only))
        def close(self): events.append(('close',self.read_only))
        def set_governor(self,gov): self.gov=gov
        def state(self):
            width=.001 if scenario=='lift_slip_retry' and getattr(self,'close_count',0)==1 and trackers and trackers[-1].phase=='LIFT' else self.width
            return dataclasses.replace(MockNeroBackend().state(),q_rad=list(self.q),tcp_pose_m_rad=[*self.q[:3],0.,0.,0.],
                gripper_width_m=width,arm_status='NORMAL',ctrl_mode='CAN_CTRL',motion_status=1 if scenario in ('sticky_a2','sticky_a3') or scenario=='release_jitter' and self.counter==0 and not self.read_only else 0)
        def _checked_state(self,**kw): return self.state()
        def prepare_streaming(self,q,**kw):
            assert kw['allow_sticky_motion_status'] is True
            checked=kw['before_seed_motion']()
            events.append(('prepared',clock.now))
            self._prepared=True; return checked
        def set_gripper(self,width,force):
            self.close_count=getattr(self,'close_count',0)+(width==0)
            self.width=(.001 if scenario=='empty_then_success' and self.close_count==1 else .020) if width==0 else width
            events.append(('gripper',width))
            if width != 0 and scenario in ('release_jitter','release_excess'):
                self.q[0] += .02 if scenario=='release_jitter' else .03
        def send_move_js_trajectory_point(self,q,**kwargs):
            if scenario=='send_latency':
                events.append(('send_time',clock.now)); self._last_send_ns=int(clock.now*1e9)
                clock.now+=.011
            if self.counter==0: events.append(('first_send',clock.now))
            dyn=dg.DynamicGraspConfig()
            assert kwargs['max_vel'] == pytest.approx(dyn.max_vel_rad_s*1.25)
            assert kwargs['max_accel'] == pytest.approx(dyn.max_accel_rad_s2*1.35)
            self.q=list(q); self.counter+=1; self.tx_frames+=1
            if scenario=='brake_xy_edge': self.gov.workspace(self.state().tcp_pose_m_rad)
            if scenario in ('soft_stop','release_jitter','sticky_a2','approach_edge','approach_edge_fallback','reuse_solution','already_open','target_moved','send_latency') and self.counter==10: stop.set()
            if scenario=='brake_low' and self.q[2]<=.0641: stop.set()
            if scenario=='brake_recover' and 'recovering_low' in events and self.q[2]>.058: stop.set()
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
            trackers.append(self)
        def start(self):
            self.writer=cv2.VideoWriter(str(self.video_path),cv2.VideoWriter_fourcc(*'mp4v'),30.,(64,64))
            assert self.writer.isOpened()
            self.writer.write(np.zeros((64,64,3),np.uint8))
        def snapshot(self):
            if scenario=='lift_camera_failure' and self.phase=='LIFT': pytest.fail('lift must not read camera')
            target_x = -.30 if scenario=='soft_stop' else -.31
            if scenario=='reuse_solution' and backends and backends[-1].connected and not backends[-1].read_only:
                target_x=-.29
            if scenario in ('target_moved','ik_margin_drift') and backends and backends[-1].connected and not backends[-1].read_only:
                target_x=-.27
            if scenario in ('approach_edge','approach_edge_fallback'): target_x=cfg.workspace_min_m[0]-.03
            if scenario=='follow_close': target_x=-.31+.01*(clock.now-10.)
            if scenario=='late_trigger' and self.phase=='TRACK' and self.tracking_start is None: self.tracking_start=clock.now
            detected=not (scenario=='late_trigger' and self.phase=='TRACK' and clock.now-self.tracking_start<14.85)
            jitter=scenario=='lift_jitter' and self.phase in ('CLOSE','LIFT')
            if jitter: detected=int(clock.now*50)%2==0
            return {'timestamp_s':clock.now,'detected':detected,'lost_frames':0,'target_changed':False,
                'detection_source':'union','top_raw_xy':[target_x,.22],'wrist_raw_xy':[target_x,.221],'top_wrist_diff_mm':1.,
                'raw_target_xyz':[target_x,.22,.006],'pred_xy':[target_x,.22],'vel_xy':[.01 if scenario=='follow_close' else 0.,0.],
                'speed_m_s':0.,'grasp_yaw':(1.5 if int(clock.now*50)%2 else -1.5) if jitter else 0.,'in_annulus':scenario not in ('approach_edge','approach_edge_fallback')}
        def stop(self):
            self.writer.release(); events.append(('metrics',dict(self.control_status))); events.append('tracker_stop')
    def incremental(kin,q,target,yaw,previous_velocity,dt,max_vel,max_accel,track_only=False,phase='TRACK',target_vel_xy=None,measured_q=None,max_lead_rad=None):
        if scenario=='lift_jitter' and target[2]>=.14: events.append(('lift_yaw',yaw))
        q=np.array(q); delta=np.array(target)-q[:3]
        if scenario=='brake_xy_edge':
            if 'edge_braked' in events:
                assert q[0]>cfg.workspace_max_m[0]
                stop.set()
                return q.copy(),True
            if q[0]>=cfg.workspace_max_m[0]-.002:
                events.append('edge_braked')
                return q.copy(),False
            v=np.array(previous_velocity); v[0]=min(v[0]+max_accel*dt,.4)
            return q+v*dt,True
        if scenario=='brake_low':
            v=np.array(previous_velocity); v[2]=max(v[2]-max_accel*dt,-.2)
            return q+v*dt,True
        if scenario=='brake_recover':
            if 'low_brake' not in events:
                if q[2]<=.060:
                    events.append('low_brake'); return q.copy(),False
                v=np.array(previous_velocity); v[2]=max(v[2]-max_accel*dt,-.2)
                return q+v*dt,True
            if q[2]<.055 and 'recovering_low' not in events: events.append('recovering_low')
        if scenario=='brake_near_limit':
            v=np.array(previous_velocity); v[3]=min(v[3]+max_accel*dt,.4,dg._stopping_speed(2.-q[3],max_accel,dt))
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
    if scenario in ('descent_brake_half','descent_brake_retry'):
        original_preflight=dg._preflight_braking
        def preflight(q,velocity,lower,upper,acceleration,check):
            count=sum(e=='injected_high_brake' for e in events)
            limit=1 if scenario=='descent_brake_half' else 2
            if count<limit and q[2]>.05 and velocity[2]<0:
                events.append('injected_high_brake')
                raise SafetyError('injected unsafe predicted stop')
            if count==limit and not any(e=='retry_preflight_passed' for e in events): events.append('retry_preflight_passed')
            return original_preflight(q,velocity,lower,upper,acceleration,check)
        monkeypatch.setattr(dg,'_preflight_braking',preflight)
    out=tmp_path/'run'
    kwargs=dict(track_only=scenario not in ('complete','sticky_a3','late_trigger','lift_jitter','lift_camera_failure','empty_then_success','lift_slip_retry','follow_close','descent_brake_close','descent_brake_half','descent_brake_retry'),duration_s=15. if scenario=='late_trigger' else 20.,stop_event=stop,confirm_fn=lambda _:True,
        backend_factory=Backend,tracker_factory=Tracker,kinematics_factory=Kin,camera_factory=lambda _:object())
    if scenario=='follow_close': kwargs['dyn_cfg']=DynamicGraspConfig(hover_z_m=.065)
    if scenario in ('estop','release_excess'):
        message='estop' if scenario=='estop' else 'arm moved'
        with pytest.raises(SafetyError,match=message): dg.run_dynamic_grasp(cfg,out,**kwargs)
        assert (tmp_path/'estop').exists() and 'hold' in events
    else:
        result=dg.run_dynamic_grasp(cfg,out,**kwargs)
        assert result['status']==('stopped' if scenario in ('soft_stop','release_jitter','sticky_a2','brake_low','brake_recover','brake_near_limit','brake_xy_edge','approach_edge','approach_edge_fallback','reuse_solution','already_open','target_moved','send_latency') else 'completed')
        assert not (tmp_path/'estop').exists()
    if scenario in ('reuse_solution','already_open','target_moved'):
        assert not any(isinstance(e,tuple) and e[0]=='ik' for e in events)
        start=next(e[1] for e in events if isinstance(e,tuple) and e[0]=='prepared')
        sent=next(e[1] for e in events if isinstance(e,tuple) and e[0]=='first_send')
        if scenario=='already_open':
            assert ('gripper',cfg.open_width_m) not in events
            assert sent-start < .15
        else:
            assert ('gripper',cfg.open_width_m) in events and sent-start >= .55
    if scenario=='send_latency':
        stamps=[e[1] for e in events if isinstance(e,tuple) and e[0]=='send_time']
        intervals=np.diff(stamps)
        assert len(intervals)>=9 and np.all(intervals>=.02-1e-8) and np.all(intervals<.021)
    rows=[json.loads(line) for line in (out/'trajectory.jsonl').read_text().splitlines()]
    assert not any(r['phase']=='APPROACH_HOVER' for r in rows)
    if rows: assert rows[0]['phase']=='TRACK'
    fields={'t_wall_ns','phase','detected','raw_target_xyz','pred_target_xyz','target_changed','cable_vel_xy',
            'grasp_yaw','window_ready','cmd_q_rad','meas_q_rad','meas_tcp','gripper_width_m',
            't_mono_ns','target_xyz','target_source','target_yaw','pre_close','previous_phase',
            'gripper_command','retry_count','actual_grasped_point','braking',
            'detection_source','top_raw_xy','wrist_raw_xy'}
    assert (rows or scenario in ('release_excess','ik_margin_drift')) and all(fields<=row.keys() for row in rows)
    assert all(row['detection_source']=='union' and row['top_raw_xy'] is not None and row['wrist_raw_xy'] is not None and row['top_wrist_diff_mm']==1. for row in rows if row['detected'])
    if any(row['detected'] for row in rows):
        stats=json.loads((out/'result.json').read_text())['top_wrist_diff_mm']
        assert stats['count']>=1 and stats['min']==stats['median']==stats['p90']==1.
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
    if scenario in ('complete','late_trigger','lift_jitter','lift_camera_failure','empty_then_success','lift_slip_retry','follow_close','descent_brake_close','descent_brake_half','descent_brake_retry'):
        assert {'TRACK','DESCEND','CLOSE','LIFT'} <= {r['phase'] for r in rows}
        assert any(r['phase']=='TRACK' or r['previous_phase']=='TRACK' for r in rows)
        assert ('gripper',0.) in events
        if scenario=='descent_brake_close':
            assert 'injected_brake_precheck' in events
            assert 'CLOSE' in {r['phase'] for r in rows} and not (tmp_path/'estop').exists()
        if scenario in ('descent_brake_half','descent_brake_retry'):
            assert sum(e=='injected_high_brake' for e in events)==(1 if scenario=='descent_brake_half' else 2)
            assert 'retry_preflight_passed' in events and result['status']=='completed'
            commands=np.asarray([r['cmd_q_rad'] for r in rows]); velocities=np.diff(commands,axis=0)/.02
            assert np.max(np.abs(np.diff(velocities,axis=0)))/.02 <= dg.DynamicGraspConfig().max_accel_rad_s2+1e-7
        if scenario=='lift_slip_retry':
            assert result['slip_count']==1 and result['retry_count']==1
            assert any(r['slip_count']==1 and r['phase']=='RECOVER' for r in rows)
            assert [e for e in events if e==('gripper',0.)]==[('gripper',0.),('gripper',0.)]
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
    if scenario=='brake_recover':
        braking=[r['cmd_q_rad'][2] for r in rows if r['braking']]
        assert braking and min(braking)<.055 and min(braking)>=cfg.table_min_z_m+.015
        assert 'recovering_low' in events and rows[-1]['cmd_q_rad'][2]>.055
        assert not (tmp_path/'estop').exists()
    if scenario=='brake_near_limit':
        commands=np.asarray([r['cmd_q_rad'] for r in rows]); velocities=np.diff(commands,axis=0)/.02
        assert np.max(velocities[:,3])==pytest.approx(.4)
        assert np.max(commands[:,3])<=2. and np.allclose(velocities[-1],0.)
        assert np.max(np.abs(np.diff(velocities,axis=0)))/.02<=dg.DynamicGraspConfig().max_accel_rad_s2+1e-7
    if scenario=='brake_xy_edge':
        braking=[r for r in rows if r['phase']=='TRACK' and r['braking']]
        assert braking and 'edge_braked' in events
        assert cfg.workspace_max_m[0]+.01 < max(r['cmd_q_rad'][0] for r in braking) < cfg.workspace_max_m[0]+.08
        velocities=np.diff(np.asarray([r['cmd_q_rad'] for r in rows]),axis=0)/.02
        assert np.max(np.abs(np.diff(velocities,axis=0)))/.02<=dg.DynamicGraspConfig().max_accel_rad_s2+1e-7
    if scenario in ('approach_edge','approach_edge_fallback'):
        assert not any(r['phase']=='DESCEND' for r in rows)
        assert all(r['pred_target_xyz'][0]==pytest.approx(cfg.workspace_min_m[0]-.03) for r in rows if r['detected'])
        assert rows[0]['phase']=='TRACK' and all(r['target_source']=='planner' for r in rows if not r['braking'])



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


def test_real_full6_short_yaw_and_wrist_margin(tmp_path):
    import math
    from panda_cable_grasp.real_nero.ik import NeroKinematics
    k=NeroKinematics(); q=np.asarray(k.cfg.ready_pose_q_rad).copy()
    q[5:7]=k.upper[5:7]-.03
    target,rot=k.fk(q); yaw=math.atan2(rot[1,2],rot[0,2]); initial=q.copy()
    same,ok=solve_incremental(k,q,target,yaw,max_vel=.8,max_accel=2.4)
    equivalent,ok2=solve_incremental(k,q,target,yaw+math.pi,max_vel=.8,max_accel=2.4)
    assert ok and ok2 and np.allclose(same,equivalent,atol=1e-10)
    velocity=np.zeros(7); times=[]; trajectory=[]
    for i in range(100):
        wanted_yaw=yaw+.1*math.sin(i/30.)
        before=q.copy(); start=time.perf_counter_ns()
        q,ok=solve_incremental(k,q,target,wanted_yaw,previous_velocity=velocity,max_vel=.8,max_accel=2.4)
        times.append((time.perf_counter_ns()-start)/1e6)
        assert ok
        next_velocity=(q-before)/.02
        assert np.max(np.abs(next_velocity))<=.8+1e-8
        assert np.max(np.abs(next_velocity-velocity))/.02<=2.4+1e-7
        point,_=k.fk(q)
        assert np.all(q>=k.lower) and np.all(q<=k.upper) and point[2]>=target[2]-.01
        assert np.all(k.upper[5:7]-q[5:7]>=.03-1e-8)
        trajectory.append({'t_s':i*.02,'phase':'TRACK','target_xyz':target.tolist(),'target_yaw':wanted_yaw,
            'cmd_q_rad':q.tolist(),'action_delta_q_rad':(q-before).tolist(),'tcp_xyz':point.tolist(),
            'target_changed':False,'actual_grasped_point':None})
        velocity=next_velocity
    (tmp_path/'full6_trace.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in trajectory),encoding='utf-8')
    assert np.min(k.upper[5:7]-q[5:7])>=np.min(k.upper[5:7]-initial[5:7])
    assert np.median(times)<3.


def test_approach_tries_two_symmetric_yaws_and_selects_lower_cost():
    from panda_cable_grasp.real_nero.dynamic_grasp import _best_approach_candidate
    calls=[]
    class Kin:
        lower=np.full(7,-1.); upper=np.full(7,1.)
        def solve(self,seed,hover,yaw):
            calls.append(yaw)
            return {'q_rad':np.full(7,.8 if len(calls)==1 else .2)}
    solution,yaw=_best_approach_candidate(Kin(),np.zeros(7),np.zeros(3),.4)
    assert calls==pytest.approx([.4,.4+np.pi])
    assert yaw==pytest.approx(.4+np.pi)
    assert solution['q_rad']==pytest.approx(np.full(7,.2))


def test_approach_prefers_nearby_ready_pose_to_high_margin_wrist_flip():
    from panda_cable_grasp.real_nero.dynamic_grasp import _best_approach_candidate
    seed=np.asarray(load_config().ready_pose_q_rad,dtype=float)
    near=seed.copy(); near[0]+=.01
    flipped=seed.copy(); flipped[0]+=.04; flipped[4]-=2.
    class Kin:
        lower=seed-3.; upper=seed+3.
        lower[0]=seed[0]-.10
        def solve(self,q,hover,yaw):
            return {'q_rad':near if yaw==0. else flipped}
    kin=Kin()
    assert np.min(np.minimum(flipped-kin.lower,kin.upper-flipped)) == pytest.approx(.14)
    assert np.min(np.minimum(near-kin.lower,kin.upper-near)) == pytest.approx(.11)
    solution,yaw=_best_approach_candidate(kin,seed,[-.3,.2,.09],0.)
    assert abs(flipped[4]-seed[4])>np.deg2rad(100.)
    assert np.array_equal(solution['q_rad'],near) and yaw==0.


def test_solve_returns_on_first_seed_within_accepted_tolerance():
    import time
    from panda_cable_grasp.real_nero.ik import NeroKinematics
    kin=NeroKinematics()
    yaw=2.8
    q=np.asarray(kin.solve(kin.cfg.ready_pose_q_rad,[-.30,.20,.10],yaw)['q_rad'])
    point,_=kin.fk(q)
    target=point+np.array([.003,0.,0.])
    trace=[]
    start=time.perf_counter()
    result=kin.solve(q,target,yaw,trace_fn=trace.append)
    elapsed=time.perf_counter()-start
    assert len(trace)==1 and trace[0]['seed_index']==0
    assert result['q_rad']==pytest.approx(q) and result['position_error_m']==pytest.approx(.003)
    assert result['orientation_error_deg']<=5. and elapsed<1.


def test_real_approach_has_safe_joint_margin():
    import math
    from panda_cable_grasp.real_nero.ik import NeroKinematics
    from panda_cable_grasp.real_nero.dynamic_grasp import _best_approach_candidate
    kin=NeroKinematics(); hover=np.array([-.3,.2,.09])
    solution,yaw=_best_approach_candidate(kin,kin.cfg.ready_pose_q_rad,hover,0.)
    q=np.asarray(solution['q_rad']); margin=np.minimum(q-kin.lower,kin.upper-q)
    assert any(yaw==pytest.approx(x) for x in (0.,math.pi)) and min(margin)>=0.


def test_full6_failure_decelerates_without_discarding_safe_motion(monkeypatch):
    from panda_cable_grasp.real_nero import dynamic_grasp as dg
    from panda_cable_grasp.real_nero.ik import NeroKinematics
    k=NeroKinematics(); q=np.asarray(k.cfg.ready_pose_q_rad).copy(); point,rot=k.fk(q)
    velocity=np.zeros(7); velocity[0]=.2
    def failure(*args,**kwargs): raise dg.IKSolveError('synthetic failure',{})
    monkeypatch.setattr(dg,'solve_bounded_full6',failure)
    target=np.clip(point,k.cfg.workspace_min_m,k.cfg.workspace_max_m)
    result,valid=dg.solve_incremental(k,q,target,float(np.arctan2(rot[1,2],rot[0,2])),previous_velocity=velocity,max_vel=.8,max_accel=2.4)
    v=(result-q)/.02
    assert valid and 0 < v[0] < velocity[0] and np.max(np.abs(v-velocity))/.02<=2.4+1e-7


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


def test_camera_start_failure_does_not_latch(monkeypatch,tmp_path):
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
        frame_count=0;error='camera failure'
        def __init__(self,*args,**kwargs): pass
        def start(self): pass
        def stop(self): events.append('tracker_stop')
        def snapshot(self): return {'timestamp_s':time.perf_counter(),'detected':False}
    with pytest.raises(RuntimeError,match='camera tracker failed'):
        dg.run_dynamic_grasp(cfg,tmp_path/'run',confirm_fn=lambda _:True,backend_factory=Backend,
            tracker_factory=Tracker,kinematics_factory=Kin,camera_factory=lambda _:object())
    assert ('connect',True) in events and ('connect',False) not in events
    assert 'hold' not in events and not (tmp_path/'estop').exists()


@pytest.mark.parametrize('track_only',[False,True])
def test_approach_preflight_allows_start_outside_xy(monkeypatch,tmp_path,track_only):
    from panda_cable_grasp.real_nero import dynamic_grasp as dg, static_grasp as sg
    from panda_cable_grasp.real_nero.robot import MockNeroBackend
    cfg=dataclasses.replace(load_config(),estop_file=str(tmp_path/'stop'))
    start=np.asarray(cfg.ready_pose_q_rad,dtype=float)
    goal=start.copy(); goal[0]+=.1
    x0=cfg.workspace_max_m[0]+.05
    x1=(cfg.workspace_min_m[0]+cfg.workspace_max_m[0])/2
    class Kin:
        lower=np.full(7,-10.); upper=np.full(7,10.)
        def __init__(self,cfg): pass
        def fk(self,q): return np.array([x0+(x1-x0)*(q[0]-start[0])/.1,.2,.10]),np.eye(3)
        def solve(self,*args): return {'q_rad':goal.tolist()}
    class Backend:
        def __init__(self,cfg,read_only): self.cfg=cfg; self.read_only=read_only; self.tx_frames=0; self._prepared=False
        def connect(self):
            if not self.read_only: raise RuntimeError('preflight completed')
        def close(self): pass
        def state(self): return dataclasses.replace(MockNeroBackend().state(),q_rad=start.tolist(),
            tcp_pose_m_rad=[x0,.2,.10,0.,0.,0.],arm_status='NORMAL',ctrl_mode='CAN_CTRL',motion_status=0)
        def set_governor(self,gov): pass
    class Tracker:
        frame_count=1; error=None
        def __init__(self,*args,**kwargs): pass
        def start(self): pass
        def stop(self): pass
        def snapshot(self): return {'timestamp_s':time.perf_counter(),'detected':False}
    monkeypatch.setattr(sg,'_stationary_pair',lambda reader:reader())
    with pytest.raises(RuntimeError,match='preflight completed'):
        dg.run_dynamic_grasp(cfg,tmp_path/'run',track_only=track_only,confirm_fn=lambda _:True,
            backend_factory=Backend,tracker_factory=Tracker,kinematics_factory=Kin,camera_factory=lambda _:object())


def test_tracker_draws_measured_tcp_and_distance(monkeypatch):
    import cv2
    from panda_cable_grasp.real_nero import tracker_dynamic as module
    tracker=DynamicCableTracker(load_config(),camera=object())
    frame=SimpleNamespace(bgr=np.zeros((100,120,3),dtype=np.uint8),intrinsics={})
    mask=np.zeros((100,120),np.uint8); mask[45:55,20:100]=255
    result={**detection(-.32), 'mask':mask}
    snap={'detected':True, 'pred_xy':[-.32,.22], 'raw_xy':[-.32,.22], 'vel_xy':[0.,0.], 'grasp_yaw':0.,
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
    assert texts==[]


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


@pytest.mark.parametrize('target_x',[.002,-.02])
def test_incremental_high_speed_keeps_safe_inertial_steps(monkeypatch,target_x):
    import mujoco
    from panda_cable_grasp.real_nero.dynamic_grasp import _braking_trajectory
    cfg=dataclasses.replace(load_config(),workspace_min_m=[-1.,-1.,.001],workspace_max_m=[1.,1.,.45],
                            tcp_min=[-1.,-1.,.001],tcp_max=[1.,1.,.45])
    x=np.array([0.,0.,1.]); z=np.array([1.,0.,0.]); rot=np.column_stack((x,np.cross(z,x),z))
    class Kin:
        lower=np.full(7,-2.); upper=np.full(7,2.); model=SimpleNamespace(nv=7); data=object(); body=0; dofs=list(range(7))
        def __init__(self): self.cfg=cfg
        def fk(self,q): return np.array([q[0],q[1],.1+q[2]]),rot
    monkeypatch.setattr(mujoco,'mj_jac',lambda model,data,jp,jr,point,body:jp.__setitem__((slice(None),slice(0,3)),np.eye(3)))
    kin=Kin(); q=np.zeros(7); velocity=np.zeros(7); velocity[0]=2.
    first_distance=abs(target_x-q[0]); turned=False
    for index in range(40):
        result,valid=solve_incremental(kin,q,[target_x,0.,.1],0.,previous_velocity=velocity,max_vel=2.5,max_accel=6.)
        assert valid
        next_velocity=(result-q)/.02
        assert np.max(np.abs(next_velocity))<=2.5+1e-8
        assert np.max(np.abs(next_velocity-velocity))/.02<=6.+1e-7
        assert np.all(result>=kin.lower) and np.all(result<=kin.upper)
        _braking_trajectory(result,next_velocity,kin.lower,kin.upper,6.)
        if index==0:
            assert abs(target_x-result[0])>first_distance and 0<next_velocity[0]<velocity[0]
        turned |= next_velocity[0]<0
        q=result; velocity=next_velocity
    assert turned


@pytest.mark.parametrize('distance',[.01,.02])
def test_incremental_near_target_uses_linear_speed_envelope(monkeypatch,distance):
    import mujoco
    cfg=dataclasses.replace(load_config(),workspace_min_m=[-1.,-1.,.001],workspace_max_m=[1.,1.,.45],
                            tcp_min=[-1.,-1.,.001],tcp_max=[1.,1.,.45])
    x=np.array([0.,0.,1.]); z=np.array([1.,0.,0.]); rot=np.column_stack((x,np.cross(z,x),z))
    class Kin:
        lower=np.full(7,-2.); upper=np.full(7,2.); model=SimpleNamespace(nv=7); data=object(); body=0; dofs=list(range(7))
        def __init__(self): self.cfg=cfg
        def fk(self,q): return np.array([q[0],q[1],.1+q[2]]),rot
    monkeypatch.setattr(mujoco,'mj_jac',lambda model,data,jp,jr,point,body:jp.__setitem__((slice(None),slice(0,3)),np.eye(3)))
    q=np.zeros(7); velocity=np.zeros(7); velocity[:2]=[.1,.05]
    result,valid=solve_incremental(Kin(),q,[distance,distance/2,.1],0.,previous_velocity=velocity,max_vel=2.5,max_accel=6.)
    assert valid
    actual=(result-q)/.02
    assert 0 < actual[0] <= 8.*distance
    assert actual[1]/actual[0]==pytest.approx(.5,rel=.001)
    assert np.max(np.abs(actual-velocity))/.02<=6.+1e-7


@pytest.mark.parametrize('max_vel,expected',[(.5,.30),(2.,.72),(2.5,.90)])
def test_incremental_linear_velocity_cap_scales_with_joint_speed(monkeypatch,max_vel,expected):
    import mujoco
    from panda_cable_grasp.real_nero import dynamic_grasp as dg
    cfg=dataclasses.replace(load_config(),workspace_min_m=[-1.,-1.,.001],workspace_max_m=[1.,1.,.45],
                            tcp_min=[-1.,-1.,.001],tcp_max=[1.,1.,.45])
    x=np.array([0.,0.,1.]); z=np.array([1.,0.,0.]); rot=np.column_stack((x,np.cross(z,x),z))
    class Kin:
        lower=np.full(7,-2.); upper=np.full(7,2.); model=SimpleNamespace(nv=7); data=object(); body=0; dofs=list(range(7))
        def __init__(self): self.cfg=cfg
        def fk(self,q): return np.array([q[0],q[1],.1+q[2]]),rot
    monkeypatch.setattr(mujoco,'mj_jac',lambda model,data,jp,jr,point,body:jp.__setitem__((slice(None),slice(0,3)),np.eye(3)))
    requested=[]
    def capture(jac,linear,angular,q,*args):
        requested.append(linear/np.array([1.5,1.5,2.5]))
        return None,q.copy(),None
    monkeypatch.setattr(dg,'solve_bounded_full6',capture)
    dg.solve_incremental(Kin(),np.zeros(7),[.5,0.,.1],0.,max_vel=max_vel,max_accel=6.)
    assert np.linalg.norm(requested[0])==pytest.approx(expected)


def test_incremental_feedforward_is_limited_and_disabled_during_low_lift(monkeypatch):
    import mujoco
    from panda_cable_grasp.real_nero import dynamic_grasp as dg
    cfg=dataclasses.replace(load_config(),workspace_min_m=[-1.,-1.,.001],workspace_max_m=[1.,1.,.45],
                            tcp_min=[-1.,-1.,.001],tcp_max=[1.,1.,.45])
    x=np.array([0.,0.,1.]); z=np.array([1.,0.,0.]); rot=np.column_stack((x,np.cross(z,x),z))
    class Kin:
        lower=np.full(7,-2.); upper=np.full(7,2.); model=SimpleNamespace(nv=7); data=object(); body=0; dofs=list(range(7))
        def __init__(self): self.cfg=cfg
        def fk(self,q): return np.array([q[0],q[1],.1+q[2]]),rot
    monkeypatch.setattr(mujoco,'mj_jac',lambda model,data,jp,jr,point,body:jp.__setitem__((slice(None),slice(0,3)),np.eye(3)))
    requested=[]
    def capture(jac,linear,angular,q,*args): requested.append(linear.copy()); return None,q.copy(),None
    monkeypatch.setattr(dg,'solve_bounded_full6',capture)
    dg.solve_incremental(Kin(),np.zeros(7),[0.,0.,.1],0.,target_vel_xy=[1.,0.],max_vel=2.,max_accel=6.)
    assert requested[-1][:2]==pytest.approx([1.5*.35,0.])
    q=np.zeros(7); q[2]=-.05
    dg.solve_incremental(Kin(),q,[.1,0.,.09],0.,target_vel_xy=[.2,0.],track_only=True,max_vel=2.,max_accel=6.)
    assert requested[-1][:2]==pytest.approx([0.,0.])
    for invalid in ([float('nan'),0.],[.1], [0.,0.,0.]):
        with pytest.raises(ValueError): dg.solve_incremental(Kin(),np.zeros(7),[0.,0.,.1],0.,target_vel_xy=invalid)


def test_incremental_stationary_approach_converges_without_command_overshoot(monkeypatch):
    import mujoco
    cfg=dataclasses.replace(load_config(),workspace_min_m=[-1.,-1.,.001],workspace_max_m=[1.,1.,.45],
                            tcp_min=[-1.,-1.,.001],tcp_max=[1.,1.,.45])
    x=np.array([0.,0.,1.]); z=np.array([1.,0.,0.]); rot=np.column_stack((x,np.cross(z,x),z))
    class Kin:
        lower=np.full(7,-2.); upper=np.full(7,2.); model=SimpleNamespace(nv=7); data=object(); body=0; dofs=list(range(7))
        def __init__(self): self.cfg=cfg
        def fk(self,q): return np.array([q[0],q[1],.1+q[2]]),rot
    monkeypatch.setattr(mujoco,'mj_jac',lambda model,data,jp,jr,point,body:jp.__setitem__((slice(None),slice(0,3)),np.eye(3)))
    q=np.zeros(7); velocity=np.zeros(7); target=.04
    for _ in range(80):
        result,valid=solve_incremental(Kin(),q,[target,0.,.1],0.,previous_velocity=velocity,max_vel=2.5,max_accel=6.)
        assert valid and q[0]-1e-10<=result[0]<=target+1e-10
        next_velocity=(result-q)/.02
        assert np.max(np.abs(next_velocity-velocity))/.02<=6.+1e-7
        q=result; velocity=next_velocity
    assert abs(target-q[0])<1e-5


def test_incremental_moving_does_not_bypass_workspace_or_table(monkeypatch):
    import mujoco
    cfg=dataclasses.replace(load_config(),workspace_min_m=[-1.,-1.,.001],workspace_max_m=[1.,1.,.45],
                            tcp_min=[-1.,-1.,.001],tcp_max=[1.,1.,.45])
    x=np.array([0.,0.,1.]); z=np.array([1.,0.,0.]); rot=np.column_stack((x,np.cross(z,x),z))
    class Kin:
        lower=np.full(7,-2.); upper=np.full(7,2.); model=SimpleNamespace(nv=7); data=object(); body=0; dofs=list(range(7))
        def __init__(self): self.cfg=cfg
        def fk(self,q): return np.array([q[0],q[1],.1+q[2]]),rot
    monkeypatch.setattr(mujoco,'mj_jac',lambda model,data,jp,jr,point,body:jp.__setitem__((slice(None),slice(0,3)),np.eye(3)))
    q=np.zeros(7); q[0]=1.075; velocity=np.zeros(7); velocity[0]=2.
    result,valid=solve_incremental(Kin(),q,[.99,0.,.1],0.,previous_velocity=velocity,max_vel=2.5,max_accel=6.)
    assert not valid and np.array_equal(result,q)
    q=np.zeros(7); q[2]=cfg.table_min_z_m+.005-.1; velocity=np.zeros(7); velocity[2]=-1.
    result,valid=solve_incremental(Kin(),q,[0.,0.,.1],0.,previous_velocity=velocity,max_vel=2.5,max_accel=6.)
    assert not valid and np.array_equal(result,q)


def test_incremental_moving_rejects_nonfinite_result_rotation(monkeypatch):
    import mujoco
    cfg=dataclasses.replace(load_config(),workspace_min_m=[-1.,-1.,.001],workspace_max_m=[1.,1.,.45],
                            tcp_min=[-1.,-1.,.001],tcp_max=[1.,1.,.45])
    x=np.array([0.,0.,1.]); z=np.array([1.,0.,0.]); rot=np.column_stack((x,np.cross(z,x),z))
    class Kin:
        lower=np.full(7,-2.); upper=np.full(7,2.); model=SimpleNamespace(nv=7); data=object(); body=0; dofs=list(range(7))
        def __init__(self): self.cfg=cfg
        def fk(self,q):
            return np.array([q[0],q[1],.1+q[2]]), (np.full((3,3),np.nan) if q[0]>.03 else rot)
    monkeypatch.setattr(mujoco,'mj_jac',lambda model,data,jp,jr,point,body:jp.__setitem__((slice(None),slice(0,3)),np.eye(3)))
    q=np.zeros(7); velocity=np.zeros(7); velocity[0]=2.
    result,valid=solve_incremental(Kin(),q,[.01,0.,.1],0.,previous_velocity=velocity,max_vel=2.5,max_accel=6.)
    assert not valid and np.array_equal(result,q)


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


@pytest.mark.parametrize('offset',[.01,.03,.05])
def test_incremental_returns_from_xy_buffer(monkeypatch,offset):
    import mujoco
    cfg=dataclasses.replace(load_config(),workspace_min_m=[-1.,-1.,.001],workspace_max_m=[1.,1.,.45],
                            tcp_min=[-1.,-1.,.001],tcp_max=[1.,1.,.45])
    x=np.array([0.,0.,1.]); z=np.array([1.,0.,0.]); rot=np.column_stack((x,np.cross(z,x),z))
    class Kin:
        lower=np.full(7,-2.); upper=np.full(7,2.); model=SimpleNamespace(nv=7); data=object(); body=0; dofs=list(range(7))
        def __init__(self): self.cfg=cfg
        def fk(self,q): return np.array([q[0],q[1],.1+q[2]]),rot
    monkeypatch.setattr(mujoco,'mj_jac',lambda model,data,jp,jr,point,body:jp.__setitem__((slice(None),slice(0,3)),np.eye(3)))
    q=np.zeros(7); q[0]=1.+offset
    result,valid=solve_incremental(Kin(),q,[.95,0,.1],0.,max_vel=.6,max_accel=1.)
    assert valid and 1. < result[0] < q[0]
    assert abs((result[0]-q[0])/.02)/.02 <= 1.+1e-7
    q[0]=1.081
    assert not solve_incremental(Kin(),q,[.95,0,.1],0.)[1]
    q[0]=1.03
    assert not solve_incremental(Kin(),q,[1.001,0,.1],0.)[1]


def test_motion_buffer_bounds_and_target_are_distinct():
    from panda_cable_grasp.real_nero.dynamic_grasp import _check_motion_xyz, _valid_dynamic_target
    from panda_cable_grasp.real_nero.safety import SafetyError
    cfg=load_config(); lo=np.array(cfg.workspace_min_m); hi=np.array(cfg.workspace_max_m)
    point=np.array([hi[0]+.05, (lo[1]+hi[1])/2, .10])
    _check_motion_xyz(cfg,point,context='trajectory FK outside workspace')
    for bad in ([hi[0]+.081,point[1],.1], [point[0],point[1],cfg.table_min_z_m-.001],
                [point[0],point[1],hi[2]+.051]):
        with pytest.raises(SafetyError,match='xyz=.*bounds_min=.*bounds_max='):
            _check_motion_xyz(cfg,bad,context='trajectory FK outside workspace')
    assert not _valid_dynamic_target(cfg,point)
    assert not _valid_dynamic_target(cfg,[0.,0.,.1])
    assert _valid_dynamic_target(cfg,[-.31,.22,.1])
