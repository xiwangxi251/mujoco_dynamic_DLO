from dataclasses import dataclass, field
import time
import threading
import math
from contextlib import contextmanager

@dataclass(frozen=True)
class RobotState:
    q_rad: list[float]
    tcp_pose_m_rad: list[float] | None
    gripper_width_m: float
    arm_status: str
    ctrl_mode: str
    comm_errors: list[bool]
    limit_errors: list[bool]
    host_mono_ns: int
    host_wall_ns: int
    feedback_hz: float
    flange_pose_m_rad: list[float] | None = None
    tcp_pose_source: str = "not_provided"
    motion_status: int | None = None
    status_sequence: int = 0
    status_mono_ns: int = 0
    joint_mono_ns: int = 0
    flange_mono_ns: int = 0

class MockNeroBackend:
    def __init__(self): self.q=[0.]*7; self.width=.07
    def connect(self): pass
    def close(self): pass
    def send_move_js(self,q_rad): self.q=list(q_rad)
    def set_gripper(self,width_m,force_n): self.width=float(width_m)
    def state(self): return RobotState(list(self.q),[-.30,.20,.10,0,0,0],self.width,'mock','mock',[False]*7,[False]*7,time.perf_counter_ns(),time.time_ns(),100.)

_can_guard_lock = threading.RLock()
_active_can_guards: dict[tuple[str, int], 'RealNeroBackend'] = {}
_can_original_sends: dict[type, tuple[object, object]] = {}


def _resolve_guard_backend(instance):
    with _can_guard_lock:
        guards = list(_active_can_guards.values())
        if not guards:
            return None
        if instance is not None:
            matched = [b for b in guards if b._owns_transport(instance)]
            if len(matched) == 1:
                return matched[0]
        if len(guards) == 1:
            return guards[0]
        tid = threading.get_ident()
        owners = [b for b in guards if b._tx_owner == tid]
        if len(owners) == 1:
            return owners[0]
        return None

class RealNeroBackend:
    """CAN output is denied except within validated, explicit write operations."""
    def __init__(self,cfg,read_only=True):
        if type(read_only) is not bool: raise ValueError('read_only must be a boolean')
        self.read_only=read_only; self._tx_owner=None; self._emergency_hold=False; self._prepared=False; self._trajectory_motion_started=False; self._allow_singularity=False; self._governor=None; self._last_state=None; self._operation_max_error=0.; self._singularity_warned=False
        self.cfg=cfg; self.tx_frames=0; self.blocked_tx_attempts=0; self.robot=None; self._patches=[]; self._seen={}; self._refreshed=set(); self._status_sequence=0
        self._guard_key=None; self._resolved_channel=None
    def _owns_transport(self, instance):
        if instance is None or self._guard_key is None:
            return False
        iface = getattr(instance, '_interface', None)
        ch = getattr(instance, '_channel', None)
        if iface is not None and ch is not None:
            try:
                return (str(iface), int(ch)) == self._guard_key
            except (TypeError, ValueError):
                pass
        for attr in ('_index', 'channel_info', 'channel'):
            val = getattr(instance, attr, None)
            if type(val) is int:
                return (str(self.cfg.can_interface), val) == self._guard_key
        if self.robot is not None:
            for comm_attr in ('_comm', 'comm'):
                comm = getattr(self.robot, comm_attr, None)
                if comm is instance:
                    return True
                if comm is not None and (getattr(comm, 'send_bus', None) is instance or getattr(comm, 'recv_bus', None) is instance):
                    return True
        return False
    def _block(self,*args,**kwargs):
        self.blocked_tx_attempts+=1
        raise PermissionError('CAN transmit blocked in stage 1')
    def connect(self):
        for attempt in range(2):
            try:
                return self._connect_once()
            except Exception as exc:
                chain = []
                current = exc
                while current is not None and current not in chain:
                    chain.append(current)
                    current = current.__cause__ or current.__context__
                usb_failure = any('Failed to open CAN bus' in str(e) or
                                  any(c.__name__ == 'USBError' for c in type(e).__mro__)
                                  for e in chain)
                # Failed cleanup retains the guard and must never be retried.
                if not usb_failure or self.robot is not None or self._patches:
                    raise
                if attempt == 0:
                    time.sleep(.3)
                else:
                    raise RuntimeError('CAN 连接失败：请检查是否被其他终端占用，或重新插拔 USB-CAN 后重试。') from exc

    def _connect_once(self):
        from pyAgxArm import AgxArmFactory, create_agx_arm_config
        from pyAgxArm.protocols.can_protocol.comms.can_comm import CanCommImpl
        from .usb_can import bootstrap_libusb, patch_gs_usb_shutdown, resolve_gs_usb_channel
        bootstrap_libusb()
        patch_gs_usb_shutdown()
        from can.interfaces.gs_usb import GsUsbBus
        if self.robot is not None or self._patches:
            raise RuntimeError('backend already connected')
        if getattr(self.cfg, 'can_serial', None):
            channel = int(resolve_gs_usb_channel(self.cfg.can_serial))
        else:
            channel = int(self.cfg.channel)
        self._resolved_channel = channel
        guard_key = (str(self.cfg.can_interface), channel)
        with _can_guard_lock:
            if guard_key in _active_can_guards:
                raise RuntimeError(f'another CAN guard is active for {guard_key}')
            _active_can_guards[guard_key] = self
            self._guard_key = guard_key
            # Guard both entry points before SDK construction and retain the guards
            # until all active receive threads and adapters have completely shut down.
            for cls in (CanCommImpl, GsUsbBus):
                if cls not in _can_original_sends:
                    original = cls.send
                    def deny(instance, *args, _original=original, _cls=cls, **kwargs):
                        target = _resolve_guard_backend(instance)
                        if target is None:
                            with _can_guard_lock:
                                for b in _active_can_guards.values():
                                    b.blocked_tx_attempts += 1
                            raise PermissionError('CAN transmit blocked in stage 1')
                        if target.read_only or target._tx_owner != threading.get_ident():
                            return target._block(*args, **kwargs)
                        if target._governor is None or (target._governor.latch.latched and not target._emergency_hold):
                            return target._block(*args, **kwargs)
                        result = _original(instance, *args, **kwargs)
                        if _cls is GsUsbBus:
                            target.tx_frames += 1
                        return result
                    cls.send = deny
                    _can_original_sends[cls] = (original, deny)
                self._patches.append((cls, *_can_original_sends[cls]))
        try:
            config = create_agx_arm_config(robot='nero', interface=self.cfg.can_interface,
                                           channel=channel, bitrate=self.cfg.bitrate,
                                           receive_own_messages=False, local_loopback=False)
            self.robot = AgxArmFactory.create_arm(config)
            self.effector = self.robot.init_effector(self.robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
            self.robot.connect()
            if not self.read_only:
                self.robot.set_auto_set_motion_mode_enabled(False)
        except BaseException:
            self.close()
            raise
    def state(self):
        r=self.robot; parser=getattr(r,'_parser',None)
        names=('joint_12','joint_34','joint_56','joint_7','end_pose_xy','end_pose_zrx','end_pose_ryrz')
        if parser is None: return None
        before=[getattr(getattr(parser,name,None),'timestamp',None) for name in names]
        j=r.get_joint_angles(); f=r.get_flange_pose(); s=r.get_arm_status(); g=self.effector.get_gripper_status()
        after=[getattr(getattr(parser,name,None),'timestamp',None) for name in names]
        if before!=after: return None
        if any(x is None for x in (j,f,s,g)): return None
        if getattr(g.msg,'mode',None) != 'width': return None
        now=time.perf_counter_ns()
        # Require all underlying joint and flange packet groups to advance
        # after this connection; a partial aggregate must never appear fresh.
        parts=[(name,getattr(parser,name,None)) for name in names]+[('status',s),('gripper',g)]
        for name,item in parts:
            stamp=getattr(item,'timestamp',None)
            if not stamp: return None
            prior=self._seen.get(name)
            if prior is None: self._seen[name]=(stamp,now)
            elif prior[0]!=stamp:
                self._seen[name]=(stamp,now); self._refreshed.add(name)
                if name=='status': self._status_sequence+=1
        if len(self._refreshed)!=len(parts): return None
        fresh=min(v[1] for v in self._seen.values())
        e=s.msg.err_status
        # Derived from reported flange pose and configured TCP offset, not an
        # independently measured or reviewed TCP calibration.
        from scipy.spatial.transform import Rotation
        import warnings
        flange=list(f.msg); offset=self.cfg.tcp_offset_m_rad
        if any(not math.isfinite(float(x)) for x in flange): return None
        rotation=Rotation.from_euler('xyz',flange[3:]); tcp_xyz=rotation.apply(offset[:3])+flange[:3]
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='Gimbal lock detected.*')
            tcp_rpy=(rotation*Rotation.from_euler('xyz',offset[3:])).as_euler('xyz')
        tcp=[float(x) for x in [*tcp_xyz,*tcp_rpy]]
        joint_fresh=min(self._seen[name][1] for name in names[:4])
        flange_fresh=min(self._seen[name][1] for name in names[4:])
        self._last_state=RobotState(list(j.msg),tcp,float(g.msg.value),str(s.msg.arm_status),str(s.msg.ctrl_mode),[bool(getattr(e,f'communication_status_joint_{i}')) for i in range(1,8)],[bool(getattr(e,f'joint_{i}_angle_limit')) for i in range(1,8)],fresh,time.time_ns(),float(j.hz),list(f.msg),"configured_offset_not_independently_verified",int(s.msg.motion_status),self._status_sequence,self._seen["status"][1],joint_fresh,flange_fresh)
        return self._last_state
    def close(self):
        # If SDK disconnect fails, retain the output guard and lock rather than
        # exposing a possibly live adapter to an unguarded send path.
        self._tx_owner=None
        if self.robot:
            self.robot.disconnect()
        self.robot=None
        self._prepared=False; self._seen.clear(); self._refreshed.clear(); self._status_sequence=0
        with _can_guard_lock:
            if self._guard_key is not None and _active_can_guards.get(self._guard_key) is self:
                _active_can_guards.pop(self._guard_key, None)
            self._guard_key = None
            self._patches.clear()
            if not _active_can_guards:
                for cls, (old, deny) in reversed(list(_can_original_sends.items())):
                    if cls.send is deny:
                        cls.send = old
                _can_original_sends.clear()
    def set_governor(self, governor):
        from .safety import SafetyGovernor
        if not isinstance(governor,SafetyGovernor): raise TypeError('SafetyGovernor required')
        self._governor=governor

    @contextmanager
    def _allow_output(self, *, allow_latched=False):
        if self.read_only: return self._block()
        if self._tx_owner is not None: raise RuntimeError('nested output is not allowed')
        self._tx_owner=threading.get_ident(); self._emergency_hold=allow_latched
        try: yield
        finally: self._tx_owner=None; self._emergency_hold=False

    def _checked_state(self, *, allow_singularity=False, ignore_latch=False, allow_idle_ethernet=False, allow_sticky_motion_status=False):
        if self.read_only: return self._block()
        if self.robot is None: raise RuntimeError('not connected')
        if self._governor is None: raise RuntimeError('SafetyGovernor required')
        state=None
        for _ in range(5):
            state=self.state()
            if state is not None: break
            time.sleep(.001)
        if state is None: raise RuntimeError('fresh feedback unavailable')
        age=(time.perf_counter_ns()-state.host_mono_ns)/1e9
        if not 0<=age<=self.cfg.feedback_timeout_s: raise RuntimeError('stale feedback')
        if len(state.q_rad)!=7 or any(not math.isfinite(float(x)) for x in state.q_rad): raise RuntimeError('invalid joint feedback')
        ctrl=state.ctrl_mode.split('(')[0]
        if ctrl != 'CAN_CTRL':
            if ctrl != 'ETHERNET_CONTROL_MODE' or allow_idle_ethernet is not True:
                raise RuntimeError('CAN control required: select CAN in the web interface')
            if type(state.motion_status) is not int or (state.motion_status != 0 and not allow_sticky_motion_status):
                raise RuntimeError('Ethernet handoff requires reached and stationary motion status')
        if state.arm_status.split('(')[0] != 'NORMAL':
            if not (allow_singularity and state.arm_status.split('(')[0]=='SINGULARITY_POINT'):
                raise RuntimeError('arm status is not NORMAL')
            if not self._singularity_warned:
                print('WARNING: singularity explicitly allowed for joint-space operation',flush=True)
                self._singularity_warned=True
        if len(state.limit_errors)==7 and len(state.q_rad)==7:
            bad=[i for i, flag in enumerate(state.limit_errors) if flag is True]
            if bad:
                details=', '.join(f'joint={i+1}, q_rad={state.q_rad[i]:.12g}, limits=[{self.cfg.joint_min_rad[i]:.12g},{self.cfg.joint_max_rad[i]:.12g}]' for i in bad)
                raise RuntimeError(f'communication or limit fault: {details}')
        if len(state.comm_errors)!=7 or len(state.limit_errors)!=7 or any(type(x) is not bool or x for x in [*state.comm_errors,*state.limit_errors]):
            raise RuntimeError('communication or limit fault')
        if self._governor.latch.latched and not ignore_latch: raise RuntimeError('estop latched')
        return state

    def prepare_streaming(self,expected_q,*,allow_singularity_joint_jog=False,claim_idle_ethernet=False,allow_confirmation_drift=False,before_seed_motion=None,allow_sticky_motion_status=False):
        if type(allow_singularity_joint_jog) is not bool or type(claim_idle_ethernet) is not bool: raise ValueError('explicit booleans required')
        if type(allow_confirmation_drift) is not bool: raise ValueError('explicit boolean required')
        if type(allow_sticky_motion_status) is not bool or (allow_sticky_motion_status and before_seed_motion is None): raise ValueError('stationary position validation required')
        if before_seed_motion is not None and not callable(before_seed_motion): raise ValueError('before_seed_motion must be callable')
        if len(expected_q)!=7 or any(not math.isfinite(float(x)) for x in expected_q): raise ValueError('invalid expected joints')
        before=self._checked_state(allow_singularity=allow_singularity_joint_jog,allow_idle_ethernet=claim_idle_ethernet,allow_sticky_motion_status=allow_sticky_motion_status)
        if allow_confirmation_drift and not allow_sticky_motion_status and before.motion_status != 0: raise RuntimeError('stationary motion status required')
        taking_control=before.ctrl_mode.split('(')[0]=='ETHERNET_CONTROL_MODE'
        if max(abs(a-b) for a,b in zip(before.q_rad,expected_q))>(.008 if allow_confirmation_drift else .010): raise RuntimeError('pose drift before setup')
        self._governor.check(before,kind='jog',jog_whitelisted=True,read_only=False)
        self.robot.set_auto_set_motion_mode_enabled(False)  # local SDK option, no CAN frame
        with self._allow_output(): self.robot.set_speed_percent(int(self.cfg.speed_percent))
        intermediate=self._checked_state(allow_singularity=allow_singularity_joint_jog,allow_idle_ethernet=taking_control,allow_sticky_motion_status=allow_sticky_motion_status)
        if taking_control and not allow_sticky_motion_status and intermediate.motion_status != 0: raise RuntimeError('handoff motion status changed before mode setup')
        with self._allow_output(): self.robot.set_motion_mode('js')
        deadline=time.monotonic()+self.cfg.feedback_timeout_s
        while True:
            after=self._checked_state(allow_singularity=allow_singularity_joint_jog,allow_idle_ethernet=taking_control,allow_sticky_motion_status=allow_sticky_motion_status)
            if after.host_mono_ns>before.host_mono_ns: break
            if time.monotonic()>=deadline: raise RuntimeError('no fresh post-configuration feedback')
            time.sleep(.005)
        self._governor.check(after,kind='jog',jog_whitelisted=True,read_only=False)
        if allow_confirmation_drift and not allow_sticky_motion_status and after.motion_status != 0: raise RuntimeError('stationary motion status required after setup')
        if taking_control and not allow_sticky_motion_status and after.motion_status != 0: raise RuntimeError('handoff motion status changed before seed')
        if max(abs(a-b) for a,b in zip(after.q_rad,before.q_rad))>.010: raise RuntimeError('pose drift after setup')
        # No planned movement is sent until the measured seed and handoff are verified.
        if before_seed_motion is not None:
            verified=before_seed_motion()
            if verified is not None:
                if not isinstance(verified,RobotState) or len(verified.q_rad)!=7 or any(not math.isfinite(float(x)) for x in verified.q_rad) or max(abs(a-b) for a,b in zip(verified.q_rad,after.q_rad))>.010:
                    raise RuntimeError('invalid or drifting verified seed')
                after=verified
        with self._allow_output(): self.robot.move_js([float(x) for x in after.q_rad])
        seed_ns=time.perf_counter_ns()
        if taking_control:
            deadline=time.monotonic()+.6
            while True:
                if time.monotonic()>=deadline: raise RuntimeError('CAN handoff confirmation timed out')
                current=self._checked_state(allow_singularity=allow_singularity_joint_jog,allow_idle_ethernet=True,allow_sticky_motion_status=allow_sticky_motion_status)
                self._governor.check(current,kind='jog',jog_whitelisted=True,read_only=False)
                if max(abs(a-b) for a,b in zip(current.q_rad,after.q_rad))>.010: raise RuntimeError('pose drift during CAN handoff')
                if (current.ctrl_mode.split('(')[0]=='CAN_CTRL' and current.status_sequence>after.status_sequence
                    and current.status_mono_ns>seed_ns):
                    after=current; break
                time.sleep(.002)
        self._prepared=True; self._allow_singularity=allow_singularity_joint_jog
        self._origin=list(after.q_rad); self._previous=list(after.q_rad); self._velocity=[0.]*7; self._last_send_ns=time.perf_counter_ns()
        return after

    def send_move_js(self,q_rad):
        if not self._prepared: raise RuntimeError('streaming not prepared')
        state=self._checked_state(allow_singularity=self._allow_singularity)
        if state.arm_status.split('(')[0]=='SINGULARITY_POINT':
            if len(q_rad)!=7 or any(abs(q_rad[i]-self._origin[i])>1e-9 for i in range(1,7)) or abs(q_rad[0]-self._origin[0])>.020000001:
                raise RuntimeError('singularity exception permits only a J1 jog of at most 0.02 rad')
        now=time.perf_counter_ns(); dt=(now-self._last_send_ns)/1e9
        if not .015<=dt<=self.cfg.feedback_timeout_s: raise RuntimeError(f'invalid streaming interval: {dt:.4f}s')
        if any(abs(q-p)/dt>.08+1e-9 for q,p in zip(q_rad,self._previous)): raise RuntimeError('real-time step velocity exceeded')
        velocity=self._governor.validate_stage2_jog(state,q_rad,.02,origin=self._origin,previous_target=self._previous,previous_velocity=self._velocity)
        with self._allow_output(): self.robot.move_js([float(x) for x in q_rad])
        self._previous=list(q_rad); self._velocity=velocity; self._last_send_ns=now

    def send_move_js_trajectory_point(self,q_rad,*,max_vel=.15,max_accel=.25,tracking_tol=.18):
        if not self._prepared: raise RuntimeError('streaming not prepared')
        state=self._checked_state(allow_singularity=False)
        self._governor.check(state,kind='trajectory',read_only=False)
        now=time.perf_counter_ns(); dt=(now-self._last_send_ns)/1e9
        if not .008<=dt<=.35: raise RuntimeError(f'invalid streaming interval: {dt:.4f}s')
        if len(q_rad)!=7 or any(not math.isfinite(float(x)) for x in q_rad): raise RuntimeError('invalid joint target')
        self._governor.trajectory_target(q_rad,self._previous)
        tracking_tol=max(tracking_tol,.25)
        if max(abs(a-b) for a,b in zip(state.q_rad,self._previous))>tracking_tol:
            if self._governor.latch_trajectory_tracking_error(self._trajectory_motion_started): self._governor.latch.trigger()
            raise RuntimeError('trajectory tracking error exceeded')
        if any(abs(q-p)/dt>max(max_vel*2.5,1.2)+1e-6 for q,p in zip(q_rad,self._previous)): raise RuntimeError('real-time trajectory velocity exceeded')
        next_vel=[(q-p)/.02 for q,p in zip(q_rad,self._previous)]
        if any(abs(a-b)/.02>max(max_accel*3.0,3.0)+1e-6 for a,b in zip(next_vel,self._velocity)): raise RuntimeError('trajectory acceleration exceeded')
        if any(abs(q-p)>1e-12 for q,p in zip(q_rad,self._previous)):
            self._trajectory_motion_started=True
        with self._allow_output(): self.robot.move_js([float(x) for x in q_rad])
        self._previous=list(q_rad); self._velocity=next_vel; self._last_send_ns=now
        return state

    def try_measured_hold(self):
        if not self._prepared: raise RuntimeError('streaming not prepared')
        state=self._checked_state(allow_singularity=self._allow_singularity,ignore_latch=True)
        # A single measured-position request is not proof of a physical stop.
        with self._allow_output(allow_latched=True): self.robot.move_js([float(x) for x in state.q_rad])
        return list(state.q_rad)

    def set_gripper(self,width_m,force_n):
        state=self._checked_state()
        self._governor.validate_gripper_test(state,width_m,force_n)
        with self._allow_output(): self.effector.move_gripper_m(float(width_m),float(force_n))

    def move_js(self,*args,**kwargs): return self._block()
    def gripper(self,*args,**kwargs): return self._block()
