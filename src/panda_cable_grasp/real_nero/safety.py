"""Fail-closed checks; no robot control is enabled in stage 1."""
import math
import os
import time
from pathlib import Path

class SafetyError(RuntimeError): pass

class EstopLatch:
    def __init__(self,path): self.path=Path(path); self._latched=self.path.exists()
    @property
    def latched(self): return self._latched or self.path.exists()
    def trigger(self):
        self._latched=True
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.path.open('w',encoding='utf-8') as f:
            f.write('ESTOP LATCHED\n'); f.flush(); os.fsync(f.fileno())
    def reset(self):
        self.path.unlink(missing_ok=True); self._latched=False

class SafetyGovernor:
    def __init__(self,cfg,latch): self.cfg=cfg; self.latch=latch
    def check(self,state,*,kind='trajectory',jog_whitelisted=False,read_only=None):
        c=self.cfg
        if c.read_only or read_only is not False: raise SafetyError('read-only')
        if self.latch.latched: raise SafetyError('estop latched')
        age=(time.perf_counter_ns()-state.host_mono_ns)/1e9
        if not 0<=age<=c.feedback_timeout_s: raise SafetyError('feedback timeout')
        if len(state.comm_errors)!=7 or len(state.limit_errors)!=7 or any(type(x) is not bool for x in [*state.comm_errors,*state.limit_errors]) or any(state.comm_errors) or any(state.limit_errors): raise SafetyError('robot fault or missing fault data')
        if state.tcp_pose_m_rad is None: raise SafetyError('TCP pose unavailable')
        self.workspace(state.tcp_pose_m_rad)
        if kind not in ('trajectory','jog','gripper'): raise SafetyError('invalid command kind')
        gates=(c.tcp_reviewed,c.workspace_reviewed,c.joint_limits_reviewed,c.stopping_test_passed,c.calibration_reviewed)
        if not all(gates) and not (jog_whitelisted is True and kind in ('jog','gripper')): raise SafetyError('review gates incomplete')
    def joint_step(self,state,target,dt,previous_velocity,*,kind='trajectory',jog_whitelisted=False,read_only=None):
        self.check(state,kind=kind,jog_whitelisted=jog_whitelisted,read_only=read_only)
        c=self.cfg
        if len(target)!=7 or len(previous_velocity)!=7 or len(state.q_rad)!=7 or not math.isfinite(dt) or dt<=0: raise SafetyError('invalid joint sample')
        if not all(math.isfinite(float(x)) for x in [*target,*previous_velocity,*state.q_rad]): raise SafetyError('nonfinite joint value')
        if kind=='jog' and any(abs(t-q)>.020000001 for t,q in zip(target,state.q_rad)): raise SafetyError('jog exceeds 0.02 rad')
        for i,(q,t,lo,hi) in enumerate(zip(state.q_rad,target,c.joint_min_rad,c.joint_max_rad)):
            if not lo+c.joint_margin_rad<=t<=hi-c.joint_margin_rad: raise SafetyError('joint margin')
            v=(t-q)/dt
            if abs(v)>c.velocity_rad_s+1e-9: raise SafetyError('velocity')
            if abs(v-previous_velocity[i])/dt>c.acceleration_rad_s2+1e-9: raise SafetyError('acceleration')
        return list(target)
    def tracking(self,actual,commanded):
        if len(actual)!=7 or len(commanded)!=7 or any(not math.isfinite(float(x)) for x in [*actual,*commanded]): raise SafetyError('invalid tracking data')
        if max(abs(a-b) for a,b in zip(actual,commanded))>self.cfg.tracking_tol_rad:
            self.latch.trigger(); raise SafetyError('tracking error')
    def gripper(self,state,width,force,*,jog_whitelisted=False,read_only=None):
        self.check(state,kind='gripper',jog_whitelisted=jog_whitelisted,read_only=read_only)
        if not math.isfinite(width) or not math.isfinite(force) or not 0<=width<=.075 or not .5<=force<=2.: raise SafetyError('gripper limits')
        return width,force
    def workspace(self,pose):
        if len(pose)!=6 or any(not math.isfinite(float(x)) for x in pose): raise SafetyError('invalid pose')
        if any(not a<=x<=b for x,a,b in zip(pose[:3],self.cfg.workspace_min_m,self.cfg.workspace_max_m)) or pose[2]<self.cfg.table_min_z_m: raise SafetyError('workspace or table')

