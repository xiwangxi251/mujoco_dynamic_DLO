"""Dynamic tracking and supervised 50 Hz grasp execution."""
import dataclasses
import json
import math
import threading
import time
from pathlib import Path

import numpy as np

from .tracker_dynamic import DynamicCableTracker
from .robot import RealNeroBackend
from ..env.control import Full6ControlProfile, IKSolveError, solve_bounded_full6


def _alignment_summary(values):
    if not values: return {'count':0,'min':None,'median':None,'p90':None}
    return {'count':len(values),'min':float(np.min(values)),
            'median':float(np.median(values)),'p90':float(np.percentile(values,90))}


def _project_xy_to_workspace(cfg, xy, margin=.01):
    """Closest point in the intersection of the inset rectangle and annulus."""
    point=np.asarray(xy,dtype=float)
    if point.shape!=(2,) or not np.isfinite(point).all() or not math.isfinite(margin) or not 0<=margin<.14:
        raise ValueError('invalid projection input')
    lo=np.asarray(cfg.workspace_min_m[:2],dtype=float)+margin
    hi=np.asarray(cfg.workspace_max_m[:2],dtype=float)-margin
    inner,outer=.28+margin,.56-margin
    if np.any(lo>hi): raise ValueError('empty workspace projection region')
    candidates=[]
    def add(p):
        p=np.asarray(p,dtype=float); r=np.linalg.norm(p)
        if np.all(p>=lo-1e-12) and np.all(p<=hi+1e-12) and inner-1e-12<=r<=outer+1e-12:
            candidates.append(p)
    add(np.clip(point,lo,hi))
    for axis in (0,1):
        other=1-axis
        for edge in (lo[axis],hi[axis]):
            p=np.empty(2); p[axis]=edge; p[other]=np.clip(point[other],lo[other],hi[other]); add(p)
            for radius in (inner,outer):
                if abs(edge)<=radius:
                    root=math.sqrt(max(0.,radius*radius-edge*edge))
                    for sign in (-1.,1.):
                        p=np.empty(2); p[axis]=edge; p[other]=sign*root; add(p)
    for a in (lo[0],hi[0]):
        for b in (lo[1],hi[1]): add([a,b])
    norm=np.linalg.norm(point)
    direction=point/norm if norm else np.array([1.,0.])
    for radius in (inner,outer): add(direction*radius)
    if not candidates: raise ValueError('empty workspace projection region')
    return min(candidates,key=lambda p:float(np.sum((p-point)**2))).copy()


@dataclasses.dataclass(frozen=True)
class DynamicGraspConfig:
    speed_percent: int | None = None
    max_vel_rad_s: float = .80
    max_accel_rad_s2: float | None = None
    tracking_tol_rad: float | None = None
    hover_z_m: float = .09
    lift_z_m: float = .15
    # Retained for configuration compatibility; mid_immediate uses fixed gates.
    xy_tol_m: float = .025
    yaw_tol_rad: float = .26
    max_grasp_speed_m_s: float = .25
    stable_ticks: int = 3
    lead_time_s: float = .14
    timeout_s: float = 25.
    use_wrist_fusion: bool = False

    def __post_init__(self):
        if type(self.use_wrist_fusion) is not bool: raise ValueError('invalid wrist fusion flag')
        v=self.max_vel_rad_s
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0 < v <= 2.5:
            raise ValueError('invalid max_vel_rad_s')
        if self.speed_percent is None:
            object.__setattr__(self,'speed_percent',min(100,max(65,int(round(v/2.2*100)))))
        if self.max_accel_rad_s2 is None:
            object.__setattr__(self,'max_accel_rad_s2',min(6.,max(1.5,v*3.)))
        if self.tracking_tol_rad is None:
            object.__setattr__(self,'tracking_tol_rad',round(min(.55,max(.25,.18*v+.08)),4))
        if type(self.speed_percent) is not int or not 10 <= self.speed_percent <= 100:
            raise ValueError('speed_percent outside 10..100')
        limits = {'max_vel_rad_s': 2.50, 'max_accel_rad_s2': 6.00, 'tracking_tol_rad': .60,
                  'hover_z_m': .45, 'lift_z_m': .45, 'xy_tol_m': .1, 'yaw_tol_rad': math.pi,
                  'max_grasp_speed_m_s': .3, 'timeout_s': 120.}
        for key, upper in limits.items():
            val=getattr(self,key)
            if not isinstance(val,(int,float)) or isinstance(val,bool) or not math.isfinite(val) or not 0 < val <= upper:
                raise ValueError(f'invalid {key}')
        if isinstance(self.lead_time_s,bool) or not isinstance(self.lead_time_s,(int,float)) or not math.isfinite(self.lead_time_s) or not 0 <= self.lead_time_s <= .60:
            raise ValueError('invalid lead_time_s')
        if type(self.stable_ticks) is not int or not 1 <= self.stable_ticks <= 100:
            raise ValueError('invalid stable_ticks')

    def grasp_z_m(self, cfg):
        return max(float(cfg.table_min_z_m)+.004,.005)

    @property
    def effective_speed_percent(self):
        return self.speed_percent


class DynamicGraspPlanner:
    """Five-phase vision-based policy; width is a grasp proxy, not contact proof."""
    def __init__(self, site_cfg, dyn_cfg=None, *, track_only=False):
        self.site_cfg = site_cfg
        self.cfg = dyn_cfg or DynamicGraspConfig()
        self.track_only = track_only
        self.phase = 'TRACK'
        self.phase_started = None
        self.locked_xy = None
        self.locked_yaw = None
        self.last_vel_xy = np.zeros(2)
        self.close_sent_at = None
        self.pre_close = False
        self.width_since = None
        self.width_reference = None
        self.empty_since = None
        self.retries = 0
        self.slip_count = 0
        self.slip_since = None

    def step(self, observation, tcp_xyz, actual_yaw, now, dt=.02, *, gripper_width_m=None, can_retry=True, stop=False, estop=False, allow_descent=True):
        if estop: raise RuntimeError('estop latched')
        pos = np.asarray(tcp_xyz, dtype=float)
        if pos.shape != (3,) or not np.isfinite(pos).all() or not math.isfinite(actual_yaw) or not math.isfinite(now) or not 0 < dt <= .1:
            raise ValueError('invalid planner feedback')
        previous_phase=self.phase
        if self.phase_started is None: self.phase_started=float(now)
        if stop:
            self.phase = 'STOPPED'
            return {'phase':self.phase,'previous_phase':previous_phase,'target_xyz':pos.tolist(),'target_yaw':actual_yaw,'target_vel_xy':[0.,0.],'raw_xy_err_m':None,'gripper':None,'window_ready':False,'pre_close':self.pre_close}
        cfg = self.cfg
        detected = bool(observation.get('detected'))
        extrapolated = bool(observation.get('occlusion_extrapolated'))
        locked = self.phase in ('LIFT','DONE','FAILED')
        pred = np.asarray(observation.get('pred_xy', pos[:2]) if detected and not locked else pos[:2], dtype=float)
        if pred.shape != (2,) or not np.isfinite(pred).all(): raise ValueError('invalid target')
        yaw = float(observation.get('grasp_yaw', actual_yaw)) if detected and not locked and self.phase!='CLOSE' else actual_yaw
        if not math.isfinite(yaw): raise ValueError('invalid target yaw')
        yaw_err = abs((actual_yaw-yaw+math.pi/2) % math.pi-math.pi/2)
        xy_err = float(np.linalg.norm(pos[:2]-pred))
        projected = _project_xy_to_workspace(self.site_cfg,pred) if detected and not locked else pred
        projected_err = float(np.linalg.norm(pos[:2]-projected))
        lo=np.asarray(self.site_cfg.workspace_min_m[:2]); hi=np.asarray(self.site_cfg.workspace_max_m[:2])
        raw_in_workspace=bool(np.all(pred>=lo) and np.all(pred<=hi) and .28<=np.linalg.norm(pred)<=.56)
        measured=observation.get('raw_xy')
        if measured is None and observation.get('raw_target_xyz') is not None:
            measured=observation['raw_target_xyz'][:2]
        measured=np.asarray(pred if measured is None else measured,dtype=float)
        if detected and (measured.shape!=(2,) or not np.isfinite(measured).all()): raise ValueError('invalid observed target')
        measured_in_workspace=bool(np.all(measured>=lo) and np.all(measured<=hi) and .28<=np.linalg.norm(measured)<=.56)
        raw_xy_err=float(np.linalg.norm(pos[:2]-measured))
        extrapolation_safe = not extrapolated or (detected and raw_in_workspace)
        vel=np.asarray(observation.get('vel_xy',[0.,0.]) if detected and not locked else [0.,0.],dtype=float)
        if vel.shape!=(2,) or not np.isfinite(vel).all(): raise ValueError('invalid target velocity')
        if detected and not locked: self.last_vel_xy=vel.copy()
        elif not detected: self.last_vel_xy *= .85
        if self.phase=='DESCEND' and detected and not extrapolated and self.close_sent_at is None and not measured_in_workspace:
            self.phase='TRACK'; self.phase_started=float(now)
        target=pos.copy(); gripper=None; window=False; target_yaw=actual_yaw
        if self.phase == 'TRACK':
            if detected:
                target[:2]=_project_xy_to_workspace(self.site_cfg,projected+vel*dt)
                target[2]=cfg.hover_z_m
            if detected and projected_err < .25: target_yaw=yaw
            window=bool(detected and not extrapolated and bool(observation.get('in_annulus')) and raw_in_workspace and measured_in_workspace and min(xy_err,raw_xy_err)<=.035 and yaw_err<=.40 and pos[2]<=cfg.hover_z_m+.04)
            if window and not self.track_only and allow_descent:
                self.phase='DESCEND'; self.phase_started=float(now)
        elif self.phase == 'DESCEND':
            target[:2]=_project_xy_to_workspace(self.site_cfg,projected+vel*dt if detected else pos[:2]+self.last_vel_xy*dt)
            if detected: target_yaw=yaw
            grasp_z = cfg.grasp_z_m(self.site_cfg)
            z_step=.035 if xy_err<=.035 else .012
            target[2] = max(grasp_z,pos[2]-z_step) if extrapolation_safe else pos[2]
            if extrapolation_safe and self.close_sent_at is None and pos[2]<=.012 and detected and xy_err<=.030 and yaw_err<=.45:
                gripper='close'; self.close_sent_at=float(now); self.pre_close=True
            if extrapolation_safe and (pos[2]<=.010 or now-self.phase_started>=2.50):
                self.phase='CLOSE'; self.phase_started=float(now); self.locked_yaw=float(actual_yaw)
                if self.close_sent_at is None: gripper='close'; self.close_sent_at=float(now)
        elif self.phase == 'CLOSE':
            if self.locked_yaw is None: self.locked_yaw = float(actual_yaw)
            target_yaw=self.locked_yaw
            target[:2]=_project_xy_to_workspace(self.site_cfg,projected+.90*vel*dt if detected else pos[:2]+.90*self.last_vel_xy*dt)
            target[2]=cfg.grasp_z_m(self.site_cfg)
            if self.close_sent_at is None: gripper='close'; self.close_sent_at=float(now)
            if gripper_width_m is None or isinstance(gripper_width_m,bool) or not math.isfinite(float(gripper_width_m)) or not 0<=gripper_width_m<=.075:
                raise ValueError('invalid gripper width feedback')
            elapsed=now-self.close_sent_at
            if elapsed>=.40-1e-9:
                if gripper_width_m>=.006:
                    self.phase='LIFT'; self.phase_started=float(now); self.locked_xy=pos[:2].copy()
                    self.slip_since=None
                    target[:2]=self.locked_xy; target[2]=cfg.lift_z_m
                else:
                    self.empty_since = (now if self.empty_since is None else self.empty_since) if gripper_width_m<.004 else None
                    if (self.empty_since is not None and now-self.empty_since>=.10-1e-9) or now-self.phase_started>=.90:
                        if can_retry and self.retries<2:
                            self.retries+=1; self.phase='RECOVER'; self.phase_started=float(now); gripper='open'
                            self.locked_xy=pos[:2].copy(); target[:2]=self.locked_xy; target[2]=cfg.hover_z_m
                        else: self.phase='FAILED'
        elif self.phase == 'LIFT':
            if self.locked_xy is None: self.locked_xy = pos[:2].copy()
            if self.locked_yaw is None: self.locked_yaw = float(actual_yaw)
            target[:2] = self.locked_xy; target[2] = cfg.lift_z_m; target_yaw=self.locked_yaw
            if gripper_width_m is None or isinstance(gripper_width_m,bool) or not math.isfinite(float(gripper_width_m)) or not 0<=gripper_width_m<=.075:
                raise ValueError('invalid gripper width feedback')
            if gripper_width_m < .004:
                if self.slip_since is None: self.slip_since=float(now)
                if now-self.slip_since>=.16-1e-9:
                    self.slip_count+=1; self.slip_since=None
                    if can_retry and self.retries<2:
                        self.retries+=1; self.phase='RECOVER'; self.phase_started=float(now); gripper='open'
                        self.locked_xy=pos[:2].copy(); target[:2]=self.locked_xy; target[2]=cfg.hover_z_m
                    else: self.phase='FAILED'
            else:
                self.slip_since=None
                if (pos[2] >= cfg.lift_z_m-.015 or
                    (pos[2]>=.095 and now-self.phase_started>=1.5 and gripper_width_m>=.006)):
                    self.phase = 'DONE'
        elif self.phase == 'RECOVER':
            target[:2]=self.locked_xy; target[2]=cfg.hover_z_m; target_yaw=self.locked_yaw
            if pos[2]>=.055 and detected:
                target[:2]=_project_xy_to_workspace(self.site_cfg,projected+.80*vel*dt)
            if pos[2]>=.085:
                if can_retry:
                    self.phase='TRACK'; self.phase_started=float(now); self.close_sent_at=None; self.pre_close=False
                    self.width_since=self.width_reference=self.empty_since=None; self.locked_xy=self.locked_yaw=None
                else: self.phase='FAILED'
        elif self.phase not in ('DONE','FAILED'): raise ValueError('invalid planner phase')
        if self.phase in ('CLOSE','LIFT','RECOVER') and self.locked_yaw is not None: target_yaw=self.locked_yaw
        feedforward=np.zeros(2)
        if (self.phase in ('TRACK','DESCEND','CLOSE') and detected and not extrapolated and
                np.linalg.norm(projected-pred)<1e-4 and
                np.linalg.norm(_project_xy_to_workspace(self.site_cfg,projected+vel*dt)-projected-vel*dt)<1e-4):
            feedforward=vel*min(1.,.35/max(float(np.linalg.norm(vel)),1e-12))
            if self.phase=='CLOSE': feedforward*=.90
        return {'phase':self.phase,'previous_phase':previous_phase,'target_xyz':target.tolist(),'target_yaw':target_yaw,'target_vel_xy':feedforward.tolist(),'gripper':gripper,
                'window_ready':window,'xy_err_m':xy_err,'raw_xy_err_m':raw_xy_err,'yaw_err_rad':yaw_err,'pre_close':self.pre_close,'retries':self.retries,'slip_count':self.slip_count,
                'extrapolation_safe':extrapolation_safe}


class _GraspPhaseClock:
    def __init__(self, start, tracking_timeout):
        self.tracking_start=start
        self.tracking_timeout=tracking_timeout
        self.committed_at=None

    def check(self, phase, now):
        from .safety import SafetyError
        if self.committed_at is None and phase in ('DESCEND','CLOSE','LIFT','DONE'):
            self.committed_at=now
        if self.committed_at is None:
            if phase in ('TRACK','TRACKING') and now-self.tracking_start>=self.tracking_timeout:
                raise SafetyError('dynamic grasp tracking timed out')
        elif phase not in ('DONE','FAILED') and now-self.committed_at>=10.:
            raise SafetyError('dynamic grasp completion timed out')

    def resume_tracking(self):
        self.committed_at=None

    def transition(self, previous_phase, phase):
        if phase=='TRACK' and previous_phase in ('RECOVER','DESCEND'):
            self.resume_tracking()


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
    if any(a.shape != (7,) or not np.isfinite(a).all() for a in (q,v,lower,upper)) or not 0<acceleration<=6.0 or not 0<dt<=.1:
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


def _preflight_braking(q, velocity, lower, upper, acceleration, check_pose):
    points = _braking_trajectory(q, velocity, lower, upper, acceleration)
    for point in points:
        check_pose(point, braking=True)
    return points


def _motion_bounds(cfg):
    lower=np.asarray(cfg.workspace_min_m,dtype=float).copy()
    upper=np.asarray(cfg.workspace_max_m,dtype=float).copy()
    lower[:2]-=.08; upper[:2]+=.08
    lower[2]=cfg.table_min_z_m; upper[2]+=.05
    return lower,upper


def _check_motion_xyz(cfg, xyz, *, context):
    from .safety import SafetyError
    point=np.asarray(xyz,dtype=float)
    lower,upper=_motion_bounds(cfg)
    if point.shape!=(3,) or not np.isfinite(point).all() or np.any(point<lower) or np.any(point>upper):
        raise SafetyError(f'{context}: xyz={point.tolist()}, bounds_min={lower.tolist()}, bounds_max={upper.tolist()}')


def _valid_dynamic_target(cfg, target):
    point=np.asarray(target,dtype=float)
    if point.shape!=(3,) or not np.isfinite(point).all(): return False
    radius=float(np.linalg.norm(point[:2]))
    return (np.all(point>=cfg.workspace_min_m) and np.all(point<=cfg.workspace_max_m)
            and point[2]>=cfg.table_min_z_m and .280<=radius<=.560)


def solve_incremental(kinematics, q_seed, target_xyz, grasp_yaw, *, previous_velocity=None,
                      dt=.02, max_vel=.40, max_accel=1., max_iters=15, track_only=False, phase='TRACK',
                      target_vel_xy=None, measured_q=None, max_lead_rad=None):
    """Bounded local-carrot DLS step; invalid or unsafe steps fail closed."""
    import mujoco
    q=np.asarray(q_seed,dtype=float); target=np.asarray(target_xyz,dtype=float)
    velocity=np.zeros(7) if previous_velocity is None else np.asarray(previous_velocity,dtype=float)
    ff_xy=np.zeros(2) if target_vel_xy is None else np.asarray(target_vel_xy,dtype=float)
    if (q.shape!=(7,) or target.shape!=(3,) or velocity.shape!=(7,) or not np.isfinite(q).all() or
            not np.isfinite(target).all() or not np.isfinite(velocity).all() or not math.isfinite(grasp_yaw) or
            ff_xy.shape!=(2,) or not np.isfinite(ff_xy).all() or not 0<dt<=.1 or not 0<max_vel<=2.50 or not 0<max_accel<=6.00 or
            type(max_iters) is not int or not 1<=max_iters<=15 or type(track_only) is not bool):
        raise ValueError('invalid incremental IK inputs')
    cfg=kinematics.cfg
    if np.any(q<kinematics.lower) or np.any(q>kinematics.upper): raise ValueError('unsafe joint seed')
    if np.any(np.abs(velocity)>max_vel+1e-9): raise ValueError('previous velocity exceeds limit')
    floor=max(float(cfg.table_min_z_m), .055 if track_only else float(cfg.table_min_z_m))
    if np.any(target<cfg.workspace_min_m) or np.any(target>cfg.workspace_max_m) or target[2]<floor:
        return q.copy(),False
    point, rot=kinematics.fk(q)
    lower_xyz,upper_xyz=_motion_bounds(cfg)
    recovery=bool(track_only and point[2]<.055 and point[2]>=cfg.table_min_z_m+.015 and target[2]>=.055)
    if not np.isfinite(point).all() or np.any(point<lower_xyz) or np.any(point>upper_xyz) or (point[2]<floor and not recovery):
        return q.copy(),False
    if not np.isfinite(rot).all(): return q.copy(),False
    initial_dp=target-point
    local_dp=initial_dp.copy()
    pure_lift=phase!='DESCEND' and track_only and point[2]<.058 and target[2]>point[2]+1e-6
    if pure_lift:
        local_dp[:2]=0.
    weights=np.array([2.,2.,1.]) if phase=='DESCEND' else np.array([1.5,1.5,2.5]) if phase=='TRACK' else np.array([1.5,1.5,1.5])
    protective=phase!='DESCEND' and (phase=='TRACK' or track_only) and (np.min(np.minimum(q-kinematics.lower,kinematics.upper-q))<.02 or point[2]<.070)
    if protective: weights=np.array([1.5,1.5,4.])
    orientation_weight=.35 if protective else .85
    axis=np.cross(rot[:,0],np.array([0.,0.,1.]))
    sine=float(np.linalg.norm(axis)); cosine=float(np.clip(rot[2,0],-1.,1.))
    if sine>1e-10: tilt=axis*(math.atan2(sine,cosine)/sine)
    elif cosine<0: tilt=np.array([math.pi,0.,0.])
    else: tilt=np.zeros(3)
    actual_yaw=math.atan2(rot[1,2],rot[0,2])
    yaw_err=(grasp_yaw-actual_yaw+math.pi/2)%math.pi-math.pi/2
    yaw_gain=6.*min(1.,.15/max(float(np.linalg.norm(initial_dp[:2])),.15))
    angular=4.*tilt+np.array([0.,0.,yaw_gain*yaw_err])
    angular*=min(1.,2.5/max(float(np.linalg.norm(angular)),1e-12))
    linear=8.*local_dp
    if not pure_lift:
        linear[:2]+=ff_xy*min(1.,.35/max(float(np.linalg.norm(ff_xy)),1e-12))
    max_linear=min(.90,max(.30,.36*max_vel))
    linear*=min(1.,max_linear/max(float(np.linalg.norm(linear)),1e-12))
    # Intersect continuous and discrete stopping envelopes with acceleration,
    # speed and next-position constraints. Never hide an infeasible state by
    # clipping away the acceleration limit.
    v_upper=np.sqrt(2.*max_accel*np.maximum(0.,kinematics.upper-q))
    v_lower=-np.sqrt(2.*max_accel*np.maximum(0.,q-kinematics.lower))
    # Wrist actuators (especially J7 carrying gripper + D405) saturate lower than J1-J4.
    joint_max_vel=np.maximum(
        np.array([max_vel,max_vel,max_vel,max_vel,min(max_vel,1.6),min(max_vel,1.4),min(max_vel,1.0)],dtype=float),
        np.abs(velocity)-max_accel*dt)
    lower=np.maximum.reduce((-joint_max_vel,velocity-max_accel*dt,
                             (kinematics.lower-q)/dt,-_stopping_speed(q-kinematics.lower,max_accel,dt),v_lower))
    upper=np.minimum.reduce((joint_max_vel,velocity+max_accel*dt,
                             (kinematics.upper-q)/dt,_stopping_speed(kinematics.upper-q,max_accel,dt),v_upper))
    # Near wrist limits, reserve room for the redundant posture controller.
    # Existing outward motion is decelerated within the acceleration bound.
    for i in (4,5,6):
        if kinematics.upper[i]-q[i]<.06:
            upper[i]=min(upper[i],max(0.,velocity[i]-max_accel*dt))
        if q[i]-kinematics.lower[i]<.06:
            lower[i]=max(lower[i],min(0.,velocity[i]+max_accel*dt))
    # Anti-windup: stop accelerating q_cmd further ahead once it leads measured_q
    # by max_lead_rad, so heavy-joint cold starts never wind up past tracking_tol.
    if measured_q is not None and max_lead_rad is not None and max_lead_rad > 0:
        mq=np.asarray(measured_q,dtype=float)
        if mq.shape==(7,) and np.isfinite(mq).all():
            lead=q-mq
            for i in range(7):
                if lead[i]>max_lead_rad:
                    upper[i]=min(upper[i],max(0.,velocity[i]-max_accel*dt))
                elif lead[i]<-max_lead_rad:
                    lower[i]=max(lower[i],min(0.,velocity[i]+max_accel*dt))
    if np.any(lower>upper): return q.copy(),False
    jp=np.zeros((3,kinematics.model.nv)); jr=np.zeros_like(jp)
    mujoco.mj_jac(kinematics.model,kinematics.data,jp,jr,point,kinematics.body)
    jac=np.vstack((weights[:,None]*jp[:,kinematics.dofs],orientation_weight*jr[:,kinematics.dofs]))
    ready=np.asarray(getattr(cfg,'ready_pose_q_rad',.5*(kinematics.lower+kinematics.upper)),dtype=float)
    ready=.5*(ready+.5*(kinematics.lower+kinematics.upper))
    ready=np.clip(ready,kinematics.lower,kinematics.upper)
    profile=Full6ControlProfile(damping=.05,ready_posture_gain=.7,target_horizon=dt,
        linear_velocity_limit=2.,angular_velocity_limit=3.)
    # The simulator API accepts position bounds, so encode this tick's full
    # velocity intersection as position bounds at exactly one control period.
    solve_lo=q+dt*lower; solve_hi=q+dt*upper
    fixed=solve_hi-solve_lo<=1e-13
    solve_lo=np.where(fixed,solve_lo-1e-13,solve_lo)
    solve_hi=np.where(fixed,solve_hi+1e-13,solve_hi)
    try:
        _,result,_=solve_bounded_full6(jac,weights*linear,orientation_weight*angular,q,ready,
            np.full(7,max_vel),solve_lo,solve_hi,profile)
    except (IKSolveError,RuntimeError):
        result=q+np.clip(np.zeros(7),lower,upper)*dt
    result=np.asarray(result,dtype=float)
    bounded_v=(result-q)/dt
    if not np.isfinite(result).all() or np.any(bounded_v<lower-1e-9) or np.any(bounded_v>upper+1e-9): return q.copy(),False
    if np.any(result<kinematics.lower) or np.any(result>kinematics.upper): return q.copy(),False
    p_new,r_new=kinematics.fk(result)
    if (not np.isfinite(p_new).all() or not np.isfinite(r_new).all() or np.any(p_new<lower_xyz) or
            np.any(p_new>upper_xyz) or (p_new[2]<floor and (not recovery or p_new[2]<point[2]-1e-12))):
        return q.copy(),False
    if np.max(np.abs(velocity))>1e-3:
        return result,True
    remaining=float(np.linalg.norm(target-p_new))
    new_yaw=math.atan2(r_new[1,2],r_new[0,2])
    new_yaw_err=(grasp_yaw-new_yaw+math.pi/2)%math.pi-math.pi/2
    cost=float(np.linalg.norm(weights*(target-p_new)))+orientation_weight*.5*(abs(new_yaw_err)+math.acos(float(np.clip(r_new[2,0],-1.,1.))))
    initial_cost=float(np.linalg.norm(weights*initial_dp))+orientation_weight*.5*(abs(yaw_err)+math.acos(cosine))
    close=remaining<.003 and abs(new_yaw_err)<np.deg2rad(3.)
    progress=np.linalg.norm(result-q)>1e-10
    if not close and (not progress or cost>initial_cost+0.0002): return q.copy(),False
    return result,True


def _best_approach_candidate(kin,seed,hover,yaw):
    candidates=[]
    seed=np.asarray(seed,dtype=float)
    weights=np.array([1.,1.,1.,1.,2.,2.,2.])
    for cand_yaw in (yaw,yaw+math.pi):
        try:
            solution=kin.solve(seed,hover,cand_yaw)
            q=np.asarray(solution['q_rad'],dtype=float)
            if q.shape!=(7,) or not np.isfinite(q).all(): continue
            margin=np.minimum(q-kin.lower,kin.upper-q)
            if np.any(margin<0): continue
            min_margin=float(np.min(margin))
            cost=float(np.linalg.norm(weights*(q-seed)))-.6*min(min_margin,.25)
            candidates.append((cost,solution,cand_yaw))
        except ValueError:
            continue
    if not candidates: return None
    _,solution,chosen_yaw=min(candidates,key=lambda item:item[0])
    return solution,chosen_yaw


def track_preview(cfg, out_dir, duration_s=10., stop_event=None, frame_callback=None, *, lead_time_s=.14, tracker_factory=DynamicCableTracker,
                  use_wrist_fusion=False, wrist_frame_callback=None, backend_factory=RealNeroBackend, wrist_camera_factory=None, wrist_video_path=None):
    if not math.isfinite(duration_s) or not 0<duration_s<=120: raise ValueError('invalid duration')
    if type(use_wrist_fusion) is not bool: raise ValueError('invalid wrist fusion flag')
    if use_wrist_fusion and (not cfg.wrist_calibration_reviewed or cfg.T_flange_wrist is None): raise ValueError('reviewed wrist calibration required')
    out=Path(out_dir); out.mkdir(parents=True, exist_ok=False)
    stop_event=stop_event or threading.Event()
    if isinstance(lead_time_s,bool) or not isinstance(lead_time_s,(int,float)) or not math.isfinite(lead_time_s) or not 0<=lead_time_s<=.60: raise ValueError('invalid lead_time_s')
    tracker=None; backend=None; differences=[]; last_observation=None
    result={'status':'started','frames':0,'samples':0,'tx_frames':0}
    try:
        options=dict(lead_time_s=lead_time_s,frame_callback=frame_callback,video_path=out/'top_rgb.mp4')
        if wrist_video_path is not None: options['wrist_video_path']=wrist_video_path
        if use_wrist_fusion:
            backend=backend_factory(cfg,read_only=True)
            backend.connect()
            options.update(use_wrist_fusion=True,wrist_frame_callback=wrist_frame_callback)
            if wrist_camera_factory is not None: options['wrist_camera']=wrist_camera_factory(cfg)
        tracker=tracker_factory(cfg,**options)
        tracker.start(); end=time.monotonic()+duration_s
        with (out/'trajectory.jsonl').open('w',encoding='utf-8') as f:
            while time.monotonic()<end and not stop_event.is_set():
                if tracker.error: raise RuntimeError(tracker.error)
                if backend is not None:
                    state=backend.state()
                    if state is not None:
                        now=time.perf_counter_ns()
                        stamp=getattr(state,'flange_mono_ns',0) or state.host_mono_ns
                        if (0<=now-state.host_mono_ns<=cfg.feedback_timeout_s*1e9 and 0<=now-stamp<=150_000_000
                            and state.flange_pose_m_rad is not None and state.tcp_pose_m_rad is not None):
                            tracker.update_robot_pose(state.flange_pose_m_rad,state.tcp_pose_m_rad[:3],stamp)
                snap=tracker.snapshot()
                snap={'detection_source':'none','top_raw_xy':None,'wrist_raw_xy':None,**snap}
                f.write(json.dumps({'t_wall_ns':time.time_ns(), **snap},ensure_ascii=False)+'\n'); f.flush()
                result['samples']+=1
                top,wrist=snap.get('top_raw_xy'),snap.get('wrist_raw_xy')
                if top is not None and wrist is not None and snap.get('timestamp_s')!=last_observation:
                    diff=float(np.linalg.norm(np.asarray(top)-np.asarray(wrist))*1000.)
                    if math.isfinite(diff): differences.append(diff)
                    last_observation=snap.get('timestamp_s')
                stop_event.wait(.02 if use_wrist_fusion else .1)
        result['frames'] = tracker.frame_count
        result['top_wrist_diff_mm']=_alignment_summary(differences)
        if not result['frames'] and not stop_event.is_set():
            raise RuntimeError('no camera frames received')
        result['status']='stopped' if stop_event.is_set() else 'completed'
        return result
    except BaseException as exc:
        result.update(status='error',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        try:
            try:
                if tracker is not None:
                    tracker.stop()
                    if callable(getattr(tracker,'video_stats',None)): result.update(tracker.video_stats())
            finally:
                if backend is not None:
                    try: backend.close()
                    finally:
                        result['tx_frames']=backend.tx_frames
                        if backend.tx_frames != 0: raise RuntimeError('read-only CAN transmission violation')
        except BaseException as exc:
            result.update(status='error',error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            result['top_wrist_diff_mm']=_alignment_summary(differences)
            (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')


def run_dynamic_grasp(cfg, out_dir, *, track_only=False, duration_s=20., dyn_cfg=None,
                      claim_idle_ethernet=True, confirm_fn=None, stop_event=None, frame_callback=None,
                      backend_factory=None, camera_factory=None, tracker_factory=DynamicCableTracker, wrist_frame_callback=None,
                      kinematics_factory=None, wrist_video_path=None, record_clean_demo: bool = False):
    """Supervised dynamic motion. Injectable factories are intended for offline tests."""
    import ctypes
    import os
    import sys
    from scipy.spatial.transform import Rotation
    from .cli import confirm_operator
    from .ik import NeroKinematics
    from .operations import read_initial
    from .robot import RealNeroBackend
    from .safety import EstopLatch, SafetyError, SafetyGovernor
    from .static_grasp import _stationary_pair

    if type(track_only) is not bool or type(claim_idle_ethernet) is not bool:
        raise ValueError('explicit boolean arguments required')
    if not math.isfinite(duration_s) or not 0 < duration_s <= 120: raise ValueError('invalid duration')
    if confirm_fn is None and not sys.stdin.isatty(): raise RuntimeError('interactive TTY confirmation required')
    dyn = dyn_cfg or DynamicGraspConfig()
    if not isinstance(dyn, DynamicGraspConfig): raise TypeError('DynamicGraspConfig required')
    if type(record_clean_demo) is not bool: raise ValueError('record_clean_demo must be boolean')
    if record_clean_demo and not dyn.use_wrist_fusion: raise ValueError('clean recording requires wrist fusion')
    if not track_only: dyn=dataclasses.replace(dyn,timeout_s=max(15.,duration_s))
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
        preview.connect(); initial = _stationary_pair(lambda: read_initial(preview))
        if getattr(preview, 'tx_frames', 0): raise SafetyError('read-only CAN transmission violation')
    finally: preview.close()
    class ApproachGovernor(SafetyGovernor):
        approaching = True

        def workspace(self, pose):
            values = np.asarray(pose, dtype=float)
            if values.shape != (6,) or not np.isfinite(values).all():
                lower,upper=_motion_bounds(self.cfg)
                raise SafetyError(f'invalid pose: xyz={values[:3].tolist()}, bounds_min={lower.tolist()}, bounds_max={upper.tolist()}')
            _check_motion_xyz(self.cfg, values[:3], context='workspace or table')

    governor = ApproachGovernor(cfg_exec, latch)
    governor.check(initial, kind='trajectory', read_only=False)
    kin = kinematics_factory(cfg_exec)
    q0 = np.asarray(initial.q_rad, dtype=float)
    if q0.shape != (7,) or not np.isfinite(q0).all():
        raise SafetyError('invalid initial joint sample')
    bad = np.flatnonzero((q0 < kin.lower) | (q0 > kin.upper))
    if len(bad):
        i = int(bad[0])
        raise SafetyError(f'initial joint margin: joint={i+1}, q_rad={q0[i]:.12g}, limits=[{kin.lower[i]:.12g},{kin.upper[i]:.12g}]')
    start_xyz, _ = kin.fk(q0)
    _check_motion_xyz(cfg, start_xyz, context='initial FK outside workspace')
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
    tracker = None; trajectory = None; planner = None; motion_active = False
    winmm = ctypes.windll.winmm if os.name == 'nt' else None
    q_cmd = None; velocity = np.zeros(7); latest = {}; phase = 'TRACK'; last_change_ts = None; phase_clock = None
    next_tick = time.monotonic()
    alignment_differences=[]; last_alignment_timestamp=None

    def check_pose(q, *, braking=False):
        q=np.asarray(q,dtype=float)
        if q.shape!=(7,) or not np.isfinite(q).all(): raise SafetyError('invalid joint sample')
        bad=np.flatnonzero((q < kin.lower) | (q > kin.upper))
        if len(bad):
            i=int(bad[0])
            raise SafetyError(f'joint margin: joint={i+1}, q_rad={q[i]:.12g}, '
                f'allowed=[{kin.lower[i]:.12g},{kin.upper[i]:.12g}], '
                f'violation_rad={max(kin.lower[i]-q[i],q[i]-kin.upper[i],0.):.12g}')
        xyz, _ = kin.fk(q)
        _check_motion_xyz(cfg, xyz, context='trajectory FK outside workspace')
        if track_only and braking and xyz[2] < cfg.table_min_z_m + .015:
            raise SafetyError(f'braking below table clearance: xyz={xyz.tolist()}, z_min={cfg.table_min_z_m + .015}')
        if track_only and not braking and xyz[2] < .055:
            previous_z=kin.fk(q_cmd)[0][2] if q_cmd is not None else xyz[2]
            if xyz[2]<cfg.table_min_z_m+.015 or xyz[2]<previous_z-1e-12:
                raise SafetyError(f'track-only below hover height: xyz={xyz.tolist()}, z_min=0.055')
        return xyz

    def current_observation():
        nonlocal latest, last_alignment_timestamp
        if tracker.error: raise SafetyError('camera tracker failed: '+tracker.error)
        latest = tracker.snapshot()
        age = time.perf_counter() - latest.get('timestamp_s', 0.)
        if not 0 <= age <= .2:
            latest = {**latest, 'detected':False, 'in_annulus':False}
        else:
            diff=latest.get('top_wrist_diff_mm'); timestamp=latest.get('timestamp_s')
            if diff is not None and math.isfinite(float(diff)) and timestamp != last_alignment_timestamp:
                alignment_differences.append(float(diff)); last_alignment_timestamp=timestamp
        return latest

    def send(q, obs, label, window=False, *, braking=False, decision=None):
        nonlocal q_cmd, velocity, next_tick, last_change_ts
        if latch.latched: raise SafetyError('estop latched')
        last_ns = getattr(backend, '_last_send_ns', 0)
        while (time.monotonic() < next_tick or
               (last_ns and (time.perf_counter_ns() - last_ns) < 20_000_000)):
            if latch.latched: raise SafetyError('estop latched')
            time.sleep(0.0005)
        now = time.monotonic()
        if now - next_tick > .25: raise SafetyError('dynamic streaming deadline missed')
        if phase_clock is not None and not track_only: phase_clock.check(phase,now)
        q = np.asarray(q, dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all(): raise SafetyError('invalid command')
        check_pose(q, braking=braking)
        v = (q-q_cmd)/.02
        if np.max(np.abs(v)) > dyn.max_vel_rad_s+1e-8 or np.max(np.abs(v-velocity))/.02 > dyn.max_accel_rad_s2+1e-7:
            raise SafetyError('dynamic velocity or acceleration limit')
        state = backend.send_move_js_trajectory_point(q.tolist(), max_vel=dyn.max_vel_rad_s * 1.25,
            max_accel=dyn.max_accel_rad_s2 * 1.35, tracking_tol=dyn.tracking_tol_rad)
        feed_pose(state)
        next_tick = now + .02
        error = max(abs(a-b) for a,b in zip(state.q_rad,q))
        result['max_tracking_error_rad'] = max(result['max_tracking_error_rad'],error)
        errors=result['phase_max_tracking_error_rad']; errors[label]=max(errors.get(label,0.),error)
        detected = bool(obs.get('detected'))
        raw = obs.get('raw_target_xyz') if detected else None
        pred = [*obs['pred_xy'], cfg.table_z_m+.006] if detected and obs.get('pred_xy') is not None else None
        changed = bool(detected and obs.get('target_changed',False) and obs.get('timestamp_s') != last_change_ts)
        if changed: last_change_ts = obs.get('timestamp_s')
        logged_target=(decision or {}).get('target_xyz')
        if logged_target is None: logged_target=kin.fk(q)[0].tolist()
        row = {**{key:obs.get(key) for key in ('raw_top_frame_idx','raw_top_frame_mono_ns','raw_wrist_frame_idx','raw_wrist_frame_mono_ns')}, 't_wall_ns':time.time_ns(),'t_mono_ns':time.perf_counter_ns(),'phase':label,'detected':detected,'raw_target_xyz':raw,
            'occlusion_extrapolated':bool(obs.get('occlusion_extrapolated',False)), 'detection_source':obs.get('detection_source','none'), 'top_raw_xy':obs.get('top_raw_xy'), 'wrist_raw_xy':obs.get('wrist_raw_xy'),
            'top_wrist_diff_mm':obs.get('top_wrist_diff_mm'), 'pred_target_xyz':pred,'target_changed':changed,
            'cable_vel_xy':obs.get('vel_xy'), 'grasp_yaw':obs.get('grasp_yaw'), 'window_ready':bool(window),
            'previous_phase':(decision or {}).get('previous_phase',label),
            'target_xyz':logged_target, 'target_source':'planner' if decision else 'fk_of_joint_command', 'target_yaw':(decision or {}).get('target_yaw'),
            'target_vel_xy':(decision or {}).get('target_vel_xy'), 'raw_xy_err_m':(decision or {}).get('raw_xy_err_m'),
            'pre_close':bool((decision or {}).get('pre_close',False)), 'gripper_command':(decision or {}).get('gripper'),
            'retry_count':(decision or {}).get('retries',planner.retries if planner else 0),
            'slip_count':(decision or {}).get('slip_count',planner.slip_count if planner else 0), 'actual_grasped_point':None, 'braking':braking,
            'cmd_q_rad':q.tolist(),'meas_q_rad':list(state.q_rad),'meas_tcp':list(state.tcp_pose_m_rad),
            'gripper_width_m':state.gripper_width_m}
        trajectory.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n'); trajectory.flush()
        q_cmd = q.copy(); velocity = v
        return state

    def brake(obs, label):
        # Validate the whole stop before sending any braking command.
        check_pose(q_cmd, braking=True)
        points = _preflight_braking(q_cmd,velocity,kin.lower,kin.upper,dyn.max_accel_rad_s2,check_pose)
        for point in points:
            send(point, obs, label, braking=True)
        return backend._checked_state()

    def record_terminal(state, command, obs):
        detected=bool(obs.get('detected'))
        trajectory.write(json.dumps({**{key:obs.get(key) for key in ('raw_top_frame_idx','raw_top_frame_mono_ns','raw_wrist_frame_idx','raw_wrist_frame_mono_ns')}, 't_wall_ns':time.time_ns(), 't_mono_ns':time.perf_counter_ns(), 'phase':command['phase'],
            'previous_phase':command['previous_phase'], 'target_xyz':command['target_xyz'], 'target_source':'planner',
            'target_yaw':command['target_yaw'], 'target_vel_xy':command.get('target_vel_xy'), 'raw_xy_err_m':command.get('raw_xy_err_m'), 'pre_close':command['pre_close'],
            'retry_count':command['retries'], 'slip_count':command['slip_count'], 'gripper_command':command['gripper'], 'braking':False,
            'detected':detected, 'occlusion_extrapolated':bool(obs.get('occlusion_extrapolated',False)), 'raw_target_xyz':obs.get('raw_target_xyz') if detected else None, 'detection_source':obs.get('detection_source','none'), 'top_raw_xy':obs.get('top_raw_xy'), 'wrist_raw_xy':obs.get('wrist_raw_xy'),
            'top_wrist_diff_mm':obs.get('top_wrist_diff_mm'), 'pred_target_xyz':[*obs['pred_xy'],cfg.table_z_m+.006] if detected and obs.get('pred_xy') is not None else None,
            'target_changed':False, 'cable_vel_xy':obs.get('vel_xy'), 'grasp_yaw':obs.get('grasp_yaw'),
            'window_ready':bool(command['window_ready']),
            'actual_grasped_point':None, 'cmd_q_rad':q_cmd.tolist(), 'meas_q_rad':list(state.q_rad),
            'meas_tcp':list(state.tcp_pose_m_rad), 'gripper_width_m':state.gripper_width_m},allow_nan=False)+'\n')
        trajectory.flush()

    def mark_motion():
        nonlocal motion_active
        motion_active = True

    def feed_pose(state):
        if dyn.use_wrist_fusion and state.flange_pose_m_rad is not None and state.tcp_pose_m_rad is not None:
            tracker.update_robot_pose(state.flange_pose_m_rad,state.tcp_pose_m_rad[:3],getattr(state,'flange_mono_ns',0) or state.host_mono_ns)

    try:
        if winmm: winmm.timeBeginPeriod(1)
        # Warm up camera tracker BEFORE connecting CAN so RealSense pipeline startup
        # cannot starve robot feedback or trigger stale-feedback errors.
        camera = camera_factory(cfg) if camera_factory else None
        tracker_options=dict(camera=camera,lead_time_s=dyn.lead_time_s,frame_callback=frame_callback,video_path=out/'top_rgb.mp4')
        if wrist_video_path is not None: tracker_options['wrist_video_path']=wrist_video_path
        if record_clean_demo: tracker_options.update(raw_top_video_path=out/'raw_top_rgb.mp4',raw_wrist_video_path=out/'raw_wrist_rgb.mp4')
        if dyn.use_wrist_fusion: tracker_options.update(use_wrist_fusion=True,wrist_frame_callback=wrist_frame_callback)
        tracker = tracker_factory(cfg,**tracker_options)
        feed_pose(initial)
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
        backend.connect()
        read_initial(backend)
        def validate_before_seed():
            state = _stationary_pair(lambda: backend._checked_state(
                allow_idle_ethernet=claim_idle_ethernet, allow_sticky_motion_status=True))
            feed_pose(state)
            governor.check(state,kind='jog',jog_whitelisted=True,read_only=False)
            if stop_event.is_set(): raise SafetyError('stopped before seed motion')
            if max(abs(a-b) for a,b in zip(state.q_rad,initial.q_rad))>.010:
                raise SafetyError('pose drift before seed')
            check_pose(state.q_rad)
            mark_motion()
            return state
        prepared = backend.prepare_streaming(initial.q_rad, claim_idle_ethernet=claim_idle_ethernet,
                                             allow_confirmation_drift=True,before_seed_motion=validate_before_seed,
                                             allow_sticky_motion_status=True)
        q_cmd = np.asarray(prepared.q_rad,dtype=float); check_pose(q_cmd)
        trajectory = (out/'trajectory.jsonl').open('w',encoding='utf-8')
        if latch.latched: raise SafetyError('estop latched')
        read_initial(backend)
        width=prepared.gripper_width_m
        already_open=(width is not None and not isinstance(width,bool) and
                      math.isfinite(float(width)) and width >= cfg.open_width_m-.005)
        if not already_open:
            mark_motion()
            backend.set_gripper(cfg.open_width_m,cfg.gripper_force_n)
            min_release = time.monotonic() + .4
            release_end = time.monotonic() + .8
            current = backend._checked_state()
            while time.monotonic() < release_end:
                if latch.latched: raise SafetyError('estop latched')
                if stop_event.is_set(): break
                current = backend._checked_state()
                if time.monotonic() >= min_release:
                    break
                time.sleep(0.02)
            if latch.latched: raise SafetyError('estop latched')
            current = _stationary_pair(backend._checked_state)
        else:
            current = backend._checked_state()
        if latch.latched: raise SafetyError('estop latched')
        feed_pose(current)
        if max(abs(a-b) for a,b in zip(current.q_rad,q_cmd)) > .025:
            raise SafetyError('arm moved while opening gripper')
        q_cmd=np.asarray(current.q_rad,dtype=float); check_pose(q_cmd)
        backend._previous=q_cmd.tolist(); backend._velocity=[0.]*7; backend._last_send_ns=time.perf_counter_ns()
        next_tick=time.monotonic()+.02
        if stop_event.is_set():
            result['status']='stopped'
        else:
            check_pose(q_cmd)
            planner=DynamicGraspPlanner(cfg_exec,dyn,track_only=track_only)
            planner.phase='TRACK'; tracker.phase='TRACK'
            begin=time.monotonic(); phase_clock=_GraspPhaseClock(begin,dyn.timeout_s); closed_width=None; close_boundary_hold=False; first_track_tick=True
            while True:
                # Once lifting, the grasp target and orientation are locked;
                # camera loss must not redirect or abort the lift.
                obs=({'detected':False,'lost_frames':0} if planner.phase=='LIFT' else current_observation())
                if latch.latched: raise SafetyError('estop latched')
                now=time.monotonic()
                if stop_event.is_set() or (track_only and now-begin>=duration_s):
                    brake(obs,planner.phase); result['status']='stopped' if stop_event.is_set() else 'completed'; break
                if not track_only: phase_clock.check(planner.phase,now)
                measured=backend._checked_state()
                feed_pose(measured)
                xyz,rot=kin.fk(measured.q_rad)
                measured_tcp=np.asarray(measured.tcp_pose_m_rad[:3],dtype=float)
                if governor.approaching and np.all(measured_tcp[:2]>=np.asarray(cfg.workspace_min_m[:2])) and np.all(measured_tcp[:2]<=np.asarray(cfg.workspace_max_m[:2])):
                    governor.approaching=False
                actual_yaw=math.atan2(rot[1,2],rot[0,2])
                # Lost or stale frames cannot qualify the timing window.
                if obs.get('lost_frames',0)>5: obs={**obs,'detected':False,'in_annulus':False}
                command=planner.step(obs,xyz,actual_yaw,now,dt=.02,
                    gripper_width_m=measured.gripper_width_m,can_retry=(now-begin<dyn.timeout_s),allow_descent=not first_track_tick)
                first_track_tick=False
                result['slip_count']=planner.slip_count
                phase=command['phase']; tracker.phase=phase
                if phase!='CLOSE': close_boundary_hold=False
                phase_clock.transition(command['previous_phase'],phase)
                if not track_only: phase_clock.check(phase,now)
                tcp=np.asarray(measured.tcp_pose_m_rad[:3],dtype=float)
                feedback_rot=Rotation.from_euler('xyz',measured.tcp_pose_m_rad[3:6]).as_matrix()
                measured_yaw=math.atan2(feedback_rot[1,2],feedback_rot[0,2])
                target_yaw=command['target_yaw']
                yaw_error=abs((measured_yaw-target_yaw+math.pi/2)%math.pi-math.pi/2)
                raw=np.asarray(obs.get('raw_target_xyz', []),dtype=float)
                raw_valid=bool(obs.get('detected')) and raw.shape==(3,) and np.isfinite(raw).all() and np.isfinite(tcp).all()
                tracker.control_status={'xy_err_m':command.get('xy_err_m'), 'window_ready':command['window_ready'],
                    'raw_xy_err_m':float(np.linalg.norm(tcp[:2]-raw[:2])) if raw_valid else None,
                    'dist_3d_m':float(np.linalg.norm(tcp-raw)) if raw_valid else None,
                    'yaw_err_deg':math.degrees(yaw_error) if obs.get('detected') and np.linalg.norm(feedback_rot[:2,2])>1e-6 else None,
                    'tcp_xyz':tcp.tolist() if np.isfinite(tcp).all() else None}
                if command['gripper']=='close':
                    backend.set_gripper(0.,1.5)
                    planner.close_sent_at=time.monotonic()
                elif command['gripper']=='open':
                    backend.set_gripper(cfg.open_width_m,cfg.gripper_force_n)
                if command['previous_phase']=='CLOSE' and phase=='LIFT':
                    closed_width=measured.gripper_width_m; result['closed_gripper_width_m']=closed_width
                if phase == 'DONE':
                    final_state=brake(obs,'LIFT'); record_terminal(final_state,command,obs)
                    result.update(status='completed',retry_count=planner.retries); break
                if phase == 'FAILED':
                    final_state=brake(obs,'FAILED'); record_terminal(final_state,command,obs)
                    reason='lift slip after retry or time limit' if command['previous_phase']=='LIFT' else 'grasp not confirmed before retry or time limit'
                    result.update(status='failed',stop_reason=reason,retry_count=planner.retries); break
                if phase=='CLOSE' and close_boundary_hold:
                    target=q_cmd.copy()
                elif not obs.get('detected') and phase == 'TRACK':
                    brake(obs,'TRACK'); target=q_cmd.copy()
                else:
                    if not _valid_dynamic_target(cfg, command['target_xyz']) and phase in ('TRACK','DESCEND','CLOSE') and obs.get('detected'):
                        pred=obs.get('pred_xy')
                        if pred is not None and len(pred)==2:
                            candidate=[*pred,command['target_xyz'][2]]
                            if _valid_dynamic_target(cfg,candidate):
                                command['target_xyz']=candidate
                    if not _valid_dynamic_target(cfg, command['target_xyz']):
                        brake(obs,phase); target=q_cmd.copy()
                    else:
                        goal_yaw=command['target_yaw']
                        target,valid=solve_incremental(kin,q_cmd,command['target_xyz'],goal_yaw,
                            previous_velocity=velocity,dt=.02,max_vel=dyn.max_vel_rad_s,max_accel=dyn.max_accel_rad_s2,track_only=track_only,phase=phase,
                            target_vel_xy=command.get('target_vel_xy'),measured_q=measured.q_rad,max_lead_rad=.45*dyn.tracking_tol_rad)
                        if not valid:
                            brake(obs,phase); target=q_cmd.copy()
                            if phase == 'DESCEND' and command['extrapolation_safe'] and xyz[2] <= .022:
                                planner.phase = 'CLOSE'; planner.phase_started = now; planner.locked_yaw=actual_yaw
                if phase in ('DESCEND','CLOSE'):
                    try:
                        next_velocity=(np.asarray(target)-q_cmd)/.02
                        _preflight_braking(target,next_velocity,kin.lower,kin.upper,dyn.max_accel_rad_s2,check_pose)
                    except SafetyError:
                        # Try the slower command only if it obeys acceleration and its own stopping path is safe.
                        slower=None
                        if phase=='DESCEND' and xyz[2]>.025:
                            candidate=q_cmd+.5*(np.asarray(target)-q_cmd)
                            candidate_v=(candidate-q_cmd)/.02
                            if (np.max(np.abs(candidate_v))<=dyn.max_vel_rad_s+1e-8 and
                                np.max(np.abs(candidate_v-velocity))/.02<=dyn.max_accel_rad_s2+1e-7):
                                try:
                                    check_pose(candidate)
                                    _preflight_braking(candidate,candidate_v,kin.lower,kin.upper,dyn.max_accel_rad_s2,check_pose)
                                    slower=candidate
                                except SafetyError:
                                    pass
                        if slower is not None:
                            target=slower
                            send(target,obs,phase,command['window_ready'],decision=command)
                            continue
                        stopped=brake(obs,phase)
                        stopped_xyz,stopped_rot=kin.fk(stopped.q_rad)
                        if (not np.isfinite(stopped_xyz).all() or stopped_xyz[2]<cfg.table_min_z_m or
                            stopped.tcp_pose_m_rad is None or not np.isfinite(stopped.tcp_pose_m_rad).all() or
                            stopped.tcp_pose_m_rad[2]<cfg.table_min_z_m):
                            raise SafetyError('unsafe TCP after descent braking')
                        if phase == 'DESCEND' and command['extrapolation_safe'] and stopped_xyz[2] <= .025:
                            planner.phase = 'CLOSE'; planner.phase_started = time.monotonic()
                            planner.locked_yaw = math.atan2(stopped_rot[1,2],stopped_rot[0,2])
                            target = q_cmd.copy()
                        elif phase == 'CLOSE' and stopped_xyz[2] <= .025:
                            close_boundary_hold=True; target=q_cmd.copy()
                            result['close_hold_reason']='predicted braking path unsafe near table'
                        elif phase == 'DESCEND':
                            target=q_cmd.copy()
                        else:
                            result['status']='stopped'
                            result['stop_reason']='predicted descent braking path unsafe'
                            break
                send(target,obs,phase,command['window_ready'],decision=command)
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
            if tracker is not None:
                tracker.stop()
                if callable(getattr(tracker,'video_stats',None)): result.update(tracker.video_stats())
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
        result['top_wrist_diff_mm']=_alignment_summary(alignment_differences)
        (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(result,ensure_ascii=False),flush=True)
        if cleanup_error is not None:
            if active_error is not None: active_error.add_note(f'cleanup failed: {cleanup_error}')
            else: raise cleanup_error
