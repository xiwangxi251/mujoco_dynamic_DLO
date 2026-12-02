from dataclasses import dataclass, field
import time
import threading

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

class MockNeroBackend:
    def __init__(self): self.q=[0.]*7; self.width=.07
    def connect(self): pass
    def close(self): pass
    def state(self): return RobotState(list(self.q),[.35,0,.3,0,0,0],self.width,'mock','mock',[False]*7,[False]*7,time.perf_counter_ns(),time.time_ns(),100.)

_can_guard_lock = threading.Lock()

class RealNeroBackend:
    """Stage 1 is permanently receive-only; write operations are unavailable."""
    def __init__(self,cfg,read_only=True):
        if read_only is not True: raise ValueError('real transmission is unavailable in stage 1')
        self.cfg=cfg; self.tx_frames=0; self.blocked_tx_attempts=0; self.robot=None; self._patches=[]; self._seen={}
    def _block(self,*args,**kwargs):
        self.blocked_tx_attempts+=1
        raise PermissionError('CAN transmit blocked in stage 1')
    def connect(self):
        from pyAgxArm import AgxArmFactory, create_agx_arm_config
        from pyAgxArm.protocols.can_protocol.comms.can_comm import CanCommImpl
        from .usb_can import bootstrap_libusb, patch_gs_usb_shutdown
        bootstrap_libusb()
        patch_gs_usb_shutdown()
        from can.interfaces.gs_usb import GsUsbBus
        if self.robot is not None or self._patches:
            raise RuntimeError('backend already connected')
        if not _can_guard_lock.acquire(blocking=False):
            raise RuntimeError('another read-only CAN guard is active')
        self._guard_owned = True
        try:
            # Guard both entry points before SDK construction and retain the guards
            # until the receive thread and adapter have completely shut down.
            for cls in (CanCommImpl, GsUsbBus):
                original = cls.send
                def deny(instance, *args, _self=self, **kwargs):
                    return _self._block(*args, **kwargs)
                cls.send = deny
                self._patches.append((cls, original, deny))
            config = create_agx_arm_config(robot='nero', interface=self.cfg.can_interface,
                                           channel=int(self.cfg.channel), bitrate=self.cfg.bitrate,
                                           receive_own_messages=False, local_loopback=False)
            self.robot = AgxArmFactory.create_arm(config)
            self.effector = self.robot.init_effector(self.robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
            self.robot.connect()
        except BaseException:
            self.close()
            raise
    def state(self):
        r=self.robot; j=r.get_joint_angles(); f=r.get_flange_pose(); s=r.get_arm_status(); g=self.effector.get_gripper_status()
        if any(x is None for x in (j,f,s,g)): return None
        now=time.perf_counter_ns()
        # Freshness is based on changing SDK receive timestamps, never polling time.
        for name,item in [('joint',j),('pose',f),('status',s),('gripper',g)]:
            stamp=item.timestamp
            if not stamp: return None
            if name not in self._seen or self._seen[name][0]!=stamp: self._seen[name]=(stamp,now)
        fresh=min(v[1] for v in self._seen.values())
        e=s.msg.err_status
        return RobotState(list(j.msg),None,float(g.msg.value),str(s.msg.arm_status),str(s.msg.ctrl_mode),[bool(getattr(e,f'communication_status_joint_{i}')) for i in range(1,8)],[bool(getattr(e,f'joint_{i}_angle_limit')) for i in range(1,8)],fresh,time.time_ns(),float(j.hz),list(f.msg))
    def close(self):
        try:
            if self.robot: self.robot.disconnect()
        finally:
            self.robot=None
            for cls,old,deny in reversed(self._patches):
                if cls.send is deny: cls.send=old
            self._patches.clear()
            if getattr(self, '_guard_owned', False):
                self._guard_owned = False
                _can_guard_lock.release()
    def move_js(self,*args,**kwargs): return self._block()
    def gripper(self,*args,**kwargs): return self._block()



