"""Dynamic tracking and supervised 50 Hz grasp execution."""
import dataclasses
import json
import math
import threading
import time
from pathlib import Path

import numpy as np

from .tracker_dynamic import DynamicCableTracker


@dataclasses.dataclass(frozen=True)
class DynamicGraspConfig:
    speed_percent: int = 40
    max_vel_rad_s: float = .40
    max_accel_rad_s2: float = 1.00
    tracking_tol_rad: float = .16
    hover_z_m: float = .10
    lift_z_m: float = .15
    xy_tol_m: float = .025
    yaw_tol_rad: float = .26
    max_grasp_speed_m_s: float = .15
    stable_ticks: int = 5
    lead_time_s: float = .15
    timeout_s: float = 25.

    def __post_init__(self):
        if type(self.speed_percent) is not int or not 1 <= self.speed_percent <= 50:
            raise ValueError('speed_percent outside 1..50')
        limits = {'max_vel_rad_s': .60, 'max_accel_rad_s2': 1.50, 'tracking_tol_rad': .22,
                  'hover_z_m': .45, 'lift_z_m': .45, 'xy_tol_m': .1, 'yaw_tol_rad': math.pi,
                  'max_grasp_speed_m_s': .3, 'lead_time_s': 1., 'timeout_s': 120.}
        for key, upper in limits.items():
            val=getattr(self,key)
            if not isinstance(val,(int,float)) or isinstance(val,bool) or not math.isfinite(val) or not 0 < val <= upper:
                raise ValueError(f'invalid {key}')
        if type(self.stable_ticks) is not int or not 1 <= self.stable_ticks <= 100:
            raise ValueError('invalid stable_ticks')

    def grasp_z_m(self, cfg):
        return max(float(cfg.table_min_z_m)+.002,.003)

    @property
    def effective_speed_percent(self):
        return max(self.speed_percent, min(50, max(35, math.ceil(self.max_vel_rad_s*100))))


class DynamicGraspPlanner:
    """Pure task-space timing planner; it does not send robot commands."""
    def __init__(self, site_cfg, dyn_cfg=None, *, track_only=False):
        self.site_cfg = site_cfg
        self.cfg = dyn_cfg or DynamicGraspConfig()
        self.track_only = track_only
        self.phase = 'APPROACH_HOVER'
        self.stable = 0
        self.locked_xy = None
        self.close_started = None

    def step(self, observation, tcp_xyz, actual_yaw, now, dt=.02, *, stop=False, estop=False):
        if estop: raise RuntimeError('estop latched')
        pos = np.asarray(tcp_xyz, dtype=float)
        if pos.shape != (3,) or not np.isfinite(pos).all() or not math.isfinite(actual_yaw) or not 0 < dt <= .1:
            raise ValueError('invalid planner feedback')
        if stop:
            self.phase = 'STOPPED'
            return {'phase': self.phase, 'target_xyz': pos.tolist(), 'gripper': None, 'window_ready': False}
        cfg = self.cfg
        detected = bool(observation.get('detected'))
        pred = np.asarray(observation.get('pred_xy', pos[:2]), dtype=float)
        if pred.shape != (2,) or not np.isfinite(pred).all(): raise ValueError('invalid target')
        yaw = float(observation.get('grasp_yaw', actual_yaw))
        if not math.isfinite(yaw): raise ValueError('invalid target yaw')
        yaw_err = abs((actual_yaw-yaw+math.pi/2) % math.pi-math.pi/2)
        xy_err = float(np.linalg.norm(pos[:2]-pred))
        eligible = (detected and bool(observation.get('in_annulus')) and xy_err <= cfg.xy_tol_m and
                    yaw_err <= cfg.yaw_tol_rad and float(observation.get('speed_m_s',float('inf'))) <= cfg.max_grasp_speed_m_s)
        target = pos.copy(); gripper = None; window = False
        if self.phase == 'APPROACH_HOVER':
            target = np.array([*(pred if detected else [-.31,.22]), cfg.hover_z_m])
            gripper = 'open'
            if np.linalg.norm(pos-target) <= .01: self.phase = 'TRACKING'
        elif self.phase == 'TRACKING':
            target = np.array([*(pred if detected else pos[:2]), cfg.hover_z_m])
            self.stable = self.stable+1 if eligible else 0
            window = self.stable >= cfg.stable_ticks
            if window and not self.track_only:
                self.phase = 'DESCEND'
        elif self.phase == 'DESCEND':
            if pos[2] > .04 and detected:
                delta = np.clip(pred-pos[:2], -.002, .002)
                target[:2] = pos[:2]+delta
            elif self.locked_xy is None:
                self.locked_xy = pos[:2].copy()
            if self.locked_xy is not None: target[:2] = self.locked_xy
            target[2] = max(cfg.grasp_z_m(self.site_cfg), pos[2]-.12*dt)
            if pos[2] <= cfg.grasp_z_m(self.site_cfg)+.002:
                self.phase = 'CLOSE'; self.close_started = float(now)
        elif self.phase == 'CLOSE':
            gripper = 'close'
            if float(now)-self.close_started >= .45: self.phase = 'LIFT'
        elif self.phase == 'LIFT':
            target[2] = min(cfg.lift_z_m, pos[2]+.12*dt)
            if pos[2] >= cfg.lift_z_m-.002: self.phase = 'DONE'
        return {'phase': self.phase, 'target_xyz': target.tolist(), 'gripper': gripper,
                'window_ready': window, 'xy_err_m': xy_err, 'yaw_err_rad': yaw_err}


def _stopping_speed(distance, acceleration, dt):
    """Maximum next speed whose discrete deceleration fits in distance."""
    distance = np.maximum(np.asarray(distance, dtype=float), 0.)
    steps = np.maximum(1., np.ceil((np.sqrt(1. + 8.*distance/(acceleration*dt*dt))-1.)/2.))
    return (distance/dt + acceleration*dt*steps*(steps-1.)/2.)/steps


def _braking_trajectory(q, velocity, lower, upper, acceleration, dt=.02):
    """Preflight every braking point without violating speed-change limits."""
    from .safety import SafetyError
    q=np.asarray(q,dtype=float).copy(); v=np.asarray(velocity,dtype=float).copy()
    lower=np.asarray(lower,dtype=float); upper=np.asarray(upper,dtype=float)
    if any(a.shape != (7,) or not np.isfinite(a).all() for a in (q,v,lower,upper)) or not 0<acceleration<=1.5 or not 0<dt<=.1:
        raise SafetyError('invalid braking state')
    if np.any(q<lower) or np.any(q>upper): raise SafetyError('joint margin')
    # Preflight the entire discrete stopping path before sending any sample.
    remaining=np.where(v>=0,upper-q,q-lower)
    n=np.maximum(0.,np.ceil(np.abs(v)/(acceleration*dt)-1e-12)-1.)
    stop_distance=dt*(n*np.abs(v)-acceleration*dt*n*(n+1.)/2.)
    if np.any(stop_distance>remaining+1e-10):
        raise SafetyError('joint braking infeasible within acceleration and margin limits')
    if np.max(n)>10000: raise SafetyError('joint braking trajectory too long')
    points=[]
    while np.max(np.abs(v))>1e-9:
        next_v=np.sign(v)*np.maximum(np.abs(v)-acceleration*dt,0.)
        next_q=np.clip(q+next_v*dt,lower,upper)
        actual_v=(next_q-q)/dt
        if np.any(np.abs(actual_v-v)>acceleration*dt+1e-8):
            raise SafetyError('joint braking infeasible within acceleration and margin limits')
        points.append(next_q.copy()); q=next_q; v=actual_v
    return points


def solve_incremental(kinematics, q_seed, target_xyz, grasp_yaw, *, previous_velocity=None,
                      dt=.02, max_vel=.40, max_accel=1., max_iters=15, track_only=False):
    """Bounded local-carrot DLS step; invalid or unsafe steps fail closed."""
    import mujoco
    from scipy.spatial.transform import Rotation
    q=np.asarray(q_seed,dtype=float); target=np.asarray(target_xyz,dtype=float)
    velocity=np.zeros(7) if previous_velocity is None else np.asarray(previous_velocity,dtype=float)
    if (q.shape!=(7,) or target.shape!=(3,) or velocity.shape!=(7,) or not np.isfinite(q).all() or
            not np.isfinite(target).all() or not np.isfinite(velocity).all() or not math.isfinite(grasp_yaw) or
            not 0<dt<=.1 or not 0<max_vel<=.60 or not 0<max_accel<=1.50 or
            type(max_iters) is not int or not 1<=max_iters<=15 or type(track_only) is not bool):
        raise ValueError('invalid incremental IK inputs')
    cfg=kinematics.cfg
    if np.any(q<kinematics.lower) or np.any(q>kinematics.upper): raise ValueError('unsafe joint seed')
    if np.any(np.abs(velocity)>max_vel+1e-9): raise ValueError('previous velocity exceeds limit')
    floor=max(float(cfg.table_min_z_m), .06 if track_only else float(cfg.table_min_z_m))
    if np.any(target<cfg.workspace_min_m) or np.any(target>cfg.workspace_max_m) or target[2]<floor:
        return q.copy(),False
    point, rot=kinematics.fk(q)
    if not np.isfinite(point).all() or np.any(point<cfg.workspace_min_m) or np.any(point>cfg.workspace_max_m) or point[2]<floor:
        return q.copy(),False
    x=np.array([0.,0.,1.])
    def orientation(yaw):
        z=np.array([math.cos(yaw),math.sin(yaw),0.]); return np.column_stack((x,np.cross(z,x),z))
    choices=[orientation(grasp_yaw+d) for d in (0.,math.pi,-math.pi)]
    desired=min(choices,key=lambda r:np.linalg.norm(Rotation.from_matrix(r@rot.T).as_rotvec()))
    initial_dp=target-point; initial_dr=Rotation.from_matrix(desired@rot.T).as_rotvec()
    dp_norm=np.linalg.norm(initial_dp)
    carrot=point + initial_dp * min(1., .03/max(dp_norm,1e-12))
    initial_cost=dp_norm+.15*np.linalg.norm(initial_dr)
    candidate=q.copy()
    for _ in range(min(5,max_iters)):
        p,r=kinematics.fk(candidate)
        dp=carrot-p; dr=Rotation.from_matrix(desired@r.T).as_rotvec()
        dr_norm=np.linalg.norm(dr)
        if dr_norm>.30: dr=dr*(.30/dr_norm)
        jp=np.zeros((3,kinematics.model.nv)); jr=np.zeros_like(jp)
        mujoco.mj_jac(kinematics.model,kinematics.data,jp,jr,p,kinematics.body)
        weights=np.array([1.,1.,2.])
        jac=np.vstack((weights[:,None]*jp[:,kinematics.dofs],.3*jr[:,kinematics.dofs])); err=np.r_[weights*dp,.3*dr]
        step=jac.T@np.linalg.solve(jac@jac.T+.02**2*np.eye(6),err)
        blocked = ((candidate >= kinematics.upper-1e-8) & (step > 0)) | ((candidate <= kinematics.lower+1e-8) & (step < 0))
        if np.any(blocked):
            active_jac = jac.copy(); active_jac[:,blocked] = 0.
            step=active_jac.T@np.linalg.solve(active_jac@active_jac.T+.02**2*np.eye(6),err)
        norm=np.linalg.norm(step)
        if norm>.12: step*=.12/norm
        candidate=np.clip(candidate+step,kinematics.lower,kinematics.upper)
    desired_v=(candidate-q)/dt
    peak=float(np.max(np.abs(desired_v)))
    if peak>max_vel: desired_v*=max_vel/peak
    # Intersect continuous and discrete stopping envelopes with acceleration,
    # speed and next-position constraints. Never hide an infeasible state by
    # clipping away the acceleration limit.
    v_upper=np.sqrt(2.*max_accel*np.maximum(0.,kinematics.upper-q))
    v_lower=-np.sqrt(2.*max_accel*np.maximum(0.,q-kinematics.lower))
    desired_v=np.clip(desired_v,v_lower,v_upper)
    lower=np.maximum.reduce((-np.full(7,max_vel),velocity-max_accel*dt,
                             (kinematics.lower-q)/dt,-_stopping_speed(q-kinematics.lower,max_accel,dt),v_lower))
    upper=np.minimum.reduce((np.full(7,max_vel),velocity+max_accel*dt,
                             (kinematics.upper-q)/dt,_stopping_speed(kinematics.upper-q,max_accel,dt),v_upper))
    if np.any(lower>upper+1e-9): return q.copy(),False
    bounded_v=np.clip(desired_v,lower,np.maximum(lower,upper))
    result=q+bounded_v*dt
    if np.any(result<kinematics.lower) or np.any(result>kinematics.upper): return q.copy(),False
    p_new,r_new=kinematics.fk(result)
    if (not np.isfinite(p_new).all() or np.any(p_new<cfg.workspace_min_m) or
            np.any(p_new>cfg.workspace_max_m) or p_new[2]<floor):
        return q.copy(),False
    remaining=float(np.linalg.norm(target-p_new))
    angle=float(np.linalg.norm(Rotation.from_matrix(desired@r_new.T).as_rotvec()))
    cost=remaining+.15*angle
    close=remaining<.003 and angle<np.deg2rad(3.)
    progress=np.linalg.norm(result-q)>1e-10
    if not close and (not progress or cost>initial_cost+0.0002): return q.copy(),False
    return result,True


def track_preview(cfg, out_dir, duration_s=10., stop_event=None, frame_callback=None, *, tracker_factory=DynamicCableTracker):
    if not math.isfinite(duration_s) or not 0<duration_s<=120: raise ValueError('invalid duration')
    out=Path(out_dir); out.mkdir(parents=True, exist_ok=False)
    stop_event=stop_event or threading.Event()
    tracker=tracker_factory(cfg,frame_callback=frame_callback,video_path=out/'top_rgb.mp4')
    result={'status':'started','frames':0,'samples':0,'tx_frames':0}
    try:
        tracker.start(); end=time.monotonic()+duration_s
        with (out/'trajectory.jsonl').open('w',encoding='utf-8') as f:
            while time.monotonic()<end and not stop_event.is_set():
                if tracker.error: raise RuntimeError(tracker.error)
                snap=tracker.snapshot()
                f.write(json.dumps({'t_wall_ns':time.time_ns(), **snap},ensure_ascii=False)+'\n'); f.flush()
                result['samples']+=1
                stop_event.wait(.1)
        result['frames'] = tracker.frame_count
        if not result['frames'] and not stop_event.is_set():
            raise RuntimeError('no camera frames received')
        result['status']='stopped' if stop_event.is_set() else 'completed'
        return result
    except BaseException as exc:
        result.update(status='error',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        try: tracker.stop()
        finally: (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')


def run_dynamic_grasp(cfg, out_dir, *, track_only=False, duration_s=20., dyn_cfg=None,
                      claim_idle_ethernet=True, confirm_fn=None, stop_event=None, frame_callback=None,
                      backend_factory=None, camera_factory=None, tracker_factory=DynamicCableTracker,
                      kinematics_factory=None):
    """Supervised dynamic motion. Injectable factories are intended for offline tests."""
    import ctypes
    import os
    import sys
    from scipy.spatial.transform import Rotation
    from .cli import confirm_operator
    from .ik import NeroKinematics, plan_joint_trajectory
    from .operations import read_initial
    from .robot import RealNeroBackend
    from .safety import EstopLatch, SafetyError, SafetyGovernor

    if type(track_only) is not bool or type(claim_idle_ethernet) is not bool:
        raise ValueError('explicit boolean arguments required')
    if not math.isfinite(duration_s) or not 0 < duration_s <= 120: raise ValueError('invalid duration')
    if confirm_fn is None and not sys.stdin.isatty(): raise RuntimeError('interactive TTY confirmation required')
    dyn = dyn_cfg or DynamicGraspConfig()
    if not isinstance(dyn, DynamicGraspConfig): raise TypeError('DynamicGraspConfig required')
    cfg_exec = dataclasses.replace(cfg, read_only=False, speed_percent=dyn.effective_speed_percent,
        velocity_rad_s=dyn.max_vel_rad_s, acceleration_rad_s2=dyn.max_accel_rad_s2,
        tracking_tol_rad=dyn.tracking_tol_rad)
    backend_factory = backend_factory or RealNeroBackend
    kinematics_factory = kinematics_factory or NeroKinematics
    stop_event = stop_event or threading.Event()
    latch = EstopLatch(cfg.estop_file)
    if latch.latched: raise SafetyError('estop latched')
    preview = backend_factory(cfg, read_only=True)
    try:
        preview.connect(); initial = read_initial(preview)
        if getattr(preview, 'tx_frames', 0): raise SafetyError('read-only CAN transmission violation')
    finally: preview.close()
    governor = SafetyGovernor(cfg_exec, latch)
    governor.check(initial, kind='trajectory', read_only=False)
    if initial.motion_status != 0: raise SafetyError('stationary initial state required')
    kin = kinematics_factory(cfg_exec)
    q0 = np.asarray(initial.q_rad, dtype=float)
    if q0.shape != (7,) or not np.isfinite(q0).all() or np.any(q0 < kin.lower) or np.any(q0 > kin.upper):
        raise SafetyError('initial joint margin')
    start_xyz, _ = kin.fk(q0)
    if np.any(start_xyz < cfg.workspace_min_m) or np.any(start_xyz > cfg.workspace_max_m) or start_xyz[2] < cfg.table_min_z_m:
        raise SafetyError('initial FK outside workspace')
    if track_only and start_xyz[2] < .06:
        raise SafetyError('track-only requires initial TCP at or above 0.06 m')
    summary = json.dumps({'operation':'dynamic-grasp', 'track_only':track_only, 'duration_s':duration_s,
        'initial_q_rad':initial.q_rad, 'initial_tcp_xyz_m':start_xyz.tolist(),
        'dynamic_config':dataclasses.asdict(dyn), 'claim_idle_ethernet':claim_idle_ethernet}, ensure_ascii=False)
    if confirm_fn is None: confirm_operator(summary)
    elif confirm_fn(summary) is not True: raise RuntimeError('operator did not confirm')
    if stop_event.is_set(): return {'status':'stopped','tx_frames':0}
    if latch.latched: raise SafetyError('estop latched')

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    result = {'status':'started','track_only':track_only,'tx_frames':0,'max_tracking_error_rad':0.,
              'phase_max_tracking_error_rad':{},'artifact_dir':str(out)}
    backend = backend_factory(cfg_exec, read_only=False)
    backend.set_governor(governor)
    tracker = None; trajectory = None; motion_active = False
    winmm = ctypes.windll.winmm if os.name == 'nt' else None
    q_cmd = None; velocity = np.zeros(7); latest = {}; phase = 'APPROACH_HOVER'; last_change_ts = None
    next_tick = time.monotonic()

    def check_pose(q, *, braking=False):
        if np.any(q < kin.lower) or np.any(q > kin.upper): raise SafetyError('joint margin')
        xyz, _ = kin.fk(q)
        if not np.isfinite(xyz).all() or np.any(xyz < cfg.workspace_min_m) or np.any(xyz > cfg.workspace_max_m) or xyz[2] < cfg.table_min_z_m:
            raise SafetyError('trajectory FK outside workspace')
        if track_only and braking and xyz[2] < cfg.table_min_z_m + .015:
            raise SafetyError('braking below table clearance')
        if track_only and not braking and xyz[2] < .06:
            raise SafetyError('track-only below hover height')
        return xyz

    def current_observation():
        nonlocal latest
        if tracker.error: raise SafetyError('camera tracker failed: '+tracker.error)
        latest = tracker.snapshot()
        age = time.perf_counter() - latest.get('timestamp_s', 0.)
        if not 0 <= age <= .2:
            latest = {**latest, 'detected':False, 'in_annulus':False}
        return latest

    def send(q, obs, label, window=False, *, braking=False):
        nonlocal q_cmd, velocity, next_tick, last_change_ts
        if latch.latched: raise SafetyError('estop latched')
        last_ns = getattr(backend, '_last_send_ns', 0)
        while (time.monotonic() < next_tick or
               (last_ns and (time.perf_counter_ns() - last_ns) < 20_000_000)):
            if latch.latched: raise SafetyError('estop latched')
            time.sleep(0.0005)
        now = time.monotonic()
        if now - next_tick > .08: raise SafetyError('dynamic streaming deadline missed')
        q = np.asarray(q, dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all(): raise SafetyError('invalid command')
        check_pose(q, braking=braking)
        v = (q-q_cmd)/.02
        if np.max(np.abs(v)) > dyn.max_vel_rad_s+1e-8 or np.max(np.abs(v-velocity))/.02 > dyn.max_accel_rad_s2+1e-7:
            raise SafetyError('dynamic velocity or acceleration limit')
        state = backend.send_move_js_trajectory_point(q.tolist(), max_vel=dyn.max_vel_rad_s,
            max_accel=dyn.max_accel_rad_s2, tracking_tol=dyn.tracking_tol_rad)
        next_tick = time.monotonic() + .02
        error = max(abs(a-b) for a,b in zip(state.q_rad,q))
        result['max_tracking_error_rad'] = max(result['max_tracking_error_rad'],error)
        errors=result['phase_max_tracking_error_rad']; errors[label]=max(errors.get(label,0.),error)
        detected = bool(obs.get('detected'))
        raw = obs.get('raw_target_xyz') if detected else None
        pred = [*obs['pred_xy'], cfg.table_z_m+.006] if detected and obs.get('pred_xy') is not None else None
        changed = bool(detected and obs.get('target_changed',False) and obs.get('timestamp_s') != last_change_ts)
        if changed: last_change_ts = obs.get('timestamp_s')
        row = {'t_wall_ns':time.time_ns(),'phase':label,'detected':detected,'raw_target_xyz':raw,
            'pred_target_xyz':pred,'target_changed':changed,
            'cable_vel_xy':obs.get('vel_xy'), 'grasp_yaw':obs.get('grasp_yaw'), 'window_ready':bool(window),
            'cmd_q_rad':q.tolist(),'meas_q_rad':list(state.q_rad),'meas_tcp':list(state.tcp_pose_m_rad),
            'gripper_width_m':state.gripper_width_m}
        trajectory.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n'); trajectory.flush()
        q_cmd = q.copy(); velocity = v
        return state

    def brake(obs, label):
        # Smoothly ramp commanded joint velocity to zero; fail closed if FK leaves workspace.
        check_pose(q_cmd, braking=True)
        points = _braking_trajectory(q_cmd,velocity,kin.lower,kin.upper,dyn.max_accel_rad_s2)
        for point in points:
            send(point, obs, label, braking=True)
        return backend._checked_state()

    def mark_motion():
        nonlocal motion_active
        motion_active = True

    try:
        if winmm: winmm.timeBeginPeriod(1)
        # Warm up camera tracker BEFORE connecting CAN so RealSense pipeline startup
        # cannot starve robot feedback or trigger stale-feedback errors.
        camera = camera_factory(cfg) if camera_factory else None
        tracker = tracker_factory(cfg, camera=camera, lead_time_s=dyn.lead_time_s,
                                  frame_callback=frame_callback, video_path=out/'top_rgb.mp4')
        tracker.start()
        cam_deadline = time.monotonic() + 8.0
        while tracker.frame_count == 0 and time.monotonic() < cam_deadline:
            if latch.latched: raise SafetyError('estop latched')
            if stop_event.is_set(): break
            if tracker.error: raise RuntimeError(f'camera tracker failed: {tracker.error}')
            time.sleep(0.02)
        if not tracker.frame_count and not stop_event.is_set():
            raise SafetyError('no recorded camera frames')
        if stop_event.is_set():
            result['status'] = 'stopped'
            return result
        # Check an initial approach before any motion command or writable CAN setup.
        initial_obs = current_observation()
        pre_xy = initial_obs.get('pred_xy') if initial_obs.get('detected') and initial_obs.get('in_annulus') else [-.31,.22]
        pre_yaw = float(initial_obs.get('grasp_yaw',0.)) if initial_obs.get('detected') else 0.
        pre_hover = np.asarray([*pre_xy,dyn.hover_z_m],dtype=float)
        pre_solution = None
        for cand_yaw in (pre_yaw, pre_yaw-math.pi, pre_yaw+math.pi):
            try:
                pre_solution = kin.solve(q0, pre_hover, cand_yaw)
                break
            except ValueError:
                continue
        if pre_solution is None: raise SafetyError('initial approach IK failed')
        for q in plan_joint_trajectory(q0,pre_solution['q_rad'],max_vel=.12,max_accel=.18): check_pose(q)
        backend.connect()
        read_initial(backend)
        prepared = backend.prepare_streaming(initial.q_rad, claim_idle_ethernet=claim_idle_ethernet,
                                             allow_confirmation_drift=True,before_seed_motion=mark_motion)
        q_cmd = np.asarray(prepared.q_rad,dtype=float); check_pose(q_cmd)
        trajectory = (out/'trajectory.jsonl').open('w',encoding='utf-8')
        if latch.latched: raise SafetyError('estop latched')
        read_initial(backend)
        mark_motion()
        backend.set_gripper(cfg.open_width_m,cfg.gripper_force_n)
        # Gripper release pause: wait up to 0.8 s and replan from latest feedback.
        min_release = time.monotonic() + .4
        release_end = time.monotonic() + .8
        current = backend._checked_state()
        while time.monotonic() < release_end:
            if latch.latched: raise SafetyError('estop latched')
            if stop_event.is_set(): break
            current = backend._checked_state()
            if time.monotonic() >= min_release and current.motion_status == 0:
                break
            time.sleep(0.02)
        if latch.latched: raise SafetyError('estop latched')
        current = backend._checked_state()
        if max(abs(a-b) for a,b in zip(current.q_rad,q_cmd)) > .025:
            raise SafetyError('arm moved while opening gripper')
        q_cmd=np.asarray(current.q_rad,dtype=float); check_pose(q_cmd)
        backend._previous=q_cmd.tolist(); backend._velocity=[0.]*7; backend._last_send_ns=time.perf_counter_ns()
        next_tick=time.monotonic()+.02
        obs=current_observation()
        if stop_event.is_set():
            result['status']='stopped'
        else:
            xy=obs.get('pred_xy') if obs.get('detected') and obs.get('in_annulus') else [-.31,.22]
            yaw=float(obs.get('grasp_yaw',0.)) if obs.get('detected') else 0.
            hover=np.asarray([*xy,dyn.hover_z_m],dtype=float)
            solution = None
            last_ik_err = None
            for cand_yaw in (yaw, yaw - math.pi, yaw + math.pi):
                try:
                    solution = kin.solve(q_cmd, hover, cand_yaw)
                    break
                except Exception as exc:
                    last_ik_err = exc
            if solution is None:
                raise last_ik_err
            current = backend._checked_state()
            if max(abs(a-b) for a,b in zip(current.q_rad,q_cmd)) > .025:
                raise SafetyError('arm moved while planning approach')
            q_cmd = np.asarray(current.q_rad, dtype=float)
            approach=plan_joint_trajectory(q_cmd,solution['q_rad'],max_vel=.12,max_accel=.18)
            for q in approach: check_pose(q)
            backend._previous=q_cmd.tolist(); backend._velocity=[0.]*7
            backend._last_send_ns=time.perf_counter_ns(); next_tick=time.monotonic()+.02
            tracker.phase='APPROACH_HOVER'
            for q in approach[1:]:
                obs=current_observation()
                if stop_event.is_set(): break
                send(q,obs,'APPROACH_HOVER')
            if stop_event.is_set():
                brake(obs,'APPROACH_HOVER'); result['status']='stopped'
            else:
                planner=DynamicGraspPlanner(cfg_exec,dyn,track_only=track_only)
                planner.phase='TRACKING'; tracker.phase='TRACKING'
                begin=time.monotonic(); close_sent=False; closed_width=None
                while True:
                    obs=current_observation()
                    if latch.latched: raise SafetyError('estop latched')
                    now=time.monotonic()
                    if stop_event.is_set() or (track_only and now-begin>=duration_s):
                        brake(obs,planner.phase); result['status']='stopped' if stop_event.is_set() else 'completed'; break
                    if not track_only and now-begin>=dyn.timeout_s: raise SafetyError('dynamic grasp timed out')
                    measured=backend._checked_state()
                    xyz,rot=kin.fk(measured.q_rad)
                    actual_yaw=math.atan2(rot[1,2],rot[0,2])
                    # Lost or stale frames cannot qualify the timing window.
                    if obs.get('lost_frames',0)>5: obs={**obs,'detected':False,'in_annulus':False}
                    command=planner.step(obs,xyz,actual_yaw,now,dt=.02)
                    phase=command['phase']; tracker.phase=phase
                    tcp=np.asarray(measured.tcp_pose_m_rad[:3],dtype=float)
                    feedback_rot=Rotation.from_euler('xyz',measured.tcp_pose_m_rad[3:6]).as_matrix()
                    measured_yaw=math.atan2(feedback_rot[1,2],feedback_rot[0,2])
                    target_yaw=float(obs.get('grasp_yaw',measured_yaw))
                    yaw_error=abs((measured_yaw-target_yaw+math.pi/2)%math.pi-math.pi/2)
                    raw=np.asarray(obs.get('raw_target_xyz', []),dtype=float)
                    raw_valid=bool(obs.get('detected')) and raw.shape==(3,) and np.isfinite(raw).all() and np.isfinite(tcp).all()
                    tracker.control_status={'xy_err_m':command.get('xy_err_m'), 'window_ready':command['window_ready'],
                        'raw_xy_err_m':float(np.linalg.norm(tcp[:2]-raw[:2])) if raw_valid else None,
                        'dist_3d_m':float(np.linalg.norm(tcp-raw)) if raw_valid else None,
                        'yaw_err_deg':math.degrees(yaw_error) if obs.get('detected') and np.linalg.norm(feedback_rot[:2,2])>1e-6 else None,
                        'tcp_xyz':tcp.tolist() if np.isfinite(tcp).all() else None}
                    if phase == 'CLOSE' and not close_sent:
                        brake(obs,'DESCEND')
                        backend.set_gripper(0.,1.5); close_sent=True
                        planner.close_started=time.monotonic()
                        backend._last_send_ns=time.perf_counter_ns(); next_tick=time.monotonic()+.02
                    if close_sent and closed_width is None and phase in ('LIFT','DONE'):
                        closed_width=measured.gripper_width_m; result['closed_gripper_width_m']=closed_width
                    if phase == 'DONE':
                        brake(obs,'LIFT'); result['status']='completed'; break
                    if phase == 'CLOSE':
                        if np.max(np.abs(velocity))>1e-9: brake(obs,'CLOSE')
                        target=q_cmd.copy()
                    elif not obs.get('detected') and phase == 'TRACKING':
                        brake(obs,'TRACKING'); target=q_cmd.copy()
                    else:
                        goal_yaw=float(obs.get('grasp_yaw',actual_yaw))
                        target,valid=solve_incremental(kin,q_cmd,command['target_xyz'],goal_yaw,
                            previous_velocity=velocity,dt=.02,max_vel=dyn.max_vel_rad_s,max_accel=dyn.max_accel_rad_s2,track_only=track_only)
                        if not valid:
                            brake(obs,phase); target=q_cmd.copy()
                    send(target,obs,phase,command['window_ready'])
                final=backend._checked_state()
                result.update(final_gripper_width_m=final.gripper_width_m,final_tcp_xyz_m=final.tcp_pose_m_rad[:3])
        return result
    except BaseException as exc:
        if motion_active:
            try:
                if backend._prepared: backend.try_measured_hold()
            except BaseException as hold_error: exc.add_note(f'measured hold failed: {hold_error}')
            finally: latch.trigger()
        result.update(status='error',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        active_error = sys.exc_info()[1]
        cleanup_error = None
        result['tx_frames']=backend.tx_frames
        try:
            if tracker is not None: tracker.stop()
        except BaseException as exc:
            cleanup_error = exc
        try:
            if trajectory is not None: trajectory.close()
        except BaseException as exc:
            cleanup_error = cleanup_error or exc
        if cleanup_error is not None and motion_active:
            try:
                if backend._prepared: backend.try_measured_hold()
            except BaseException as exc:
                cleanup_error.add_note(f'measured hold failed: {exc}')
            finally: latch.trigger()
        try: backend.close()
        except BaseException as exc:
            cleanup_error = cleanup_error or exc
            if motion_active: latch.trigger()
        if winmm: winmm.timeEndPeriod(1)
        if cleanup_error is not None:
            result.update(status='error',error=f'cleanup failed: {type(cleanup_error).__name__}: {cleanup_error}')
        (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(result,ensure_ascii=False),flush=True)
        if cleanup_error is not None:
            if active_error is not None: active_error.add_note(f'cleanup failed: {cleanup_error}')
            else: raise cleanup_error
