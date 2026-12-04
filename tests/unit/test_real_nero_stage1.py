import dataclasses,time
import pytest
from panda_cable_grasp.real_nero.config import load_config
from panda_cable_grasp.real_nero.robot import MockNeroBackend,RealNeroBackend
from panda_cable_grasp.real_nero.safety import SafetyGovernor,EstopLatch,SafetyError

@pytest.fixture
def env(tmp_path):
 c=load_config(); s=MockNeroBackend().state(); l=EstopLatch(tmp_path/'estop'); return c,s,l

def ready(c):
 return dataclasses.replace(c,read_only=False,tcp_reviewed=True,workspace_reviewed=True,joint_limits_reviewed=True,stopping_test_passed=True,calibration_reviewed=True)

def test_config(env):
 c,_,_=env
 assert c.read_only and c.velocity_rad_s==.1 and c.top_fps==30
 assert dataclasses.replace(c,velocity_rad_s=2.50).velocity_rad_s==2.50
 with pytest.raises(ValueError): dataclasses.replace(c,velocity_rad_s=2.51)
 with pytest.raises(ValueError): dataclasses.replace(c,calibration_reviewed='false')

def test_estop(env):
 c,s,l=env; l.trigger(); assert l.latched and EstopLatch(l.path).latched
 with pytest.raises(SafetyError): SafetyGovernor(ready(c),l).check(s,read_only=False)
 l.reset(); assert not l.latched

def test_guard_gates_and_staleness(env):
 c,s,l=env
 with pytest.raises(SafetyError,match='read-only'): SafetyGovernor(c,l).check(s,read_only=False)
 c=dataclasses.replace(c,read_only=False,calibration_reviewed=False)
 with pytest.raises(SafetyError,match='gates'): SafetyGovernor(c,l).check(s,read_only=False)
 with pytest.raises(SafetyError,match='timeout'): SafetyGovernor(ready(c),l).check(dataclasses.replace(s,host_mono_ns=time.perf_counter_ns()-1_000_000_000),read_only=False)
 with pytest.raises(SafetyError,match='robot fault'): SafetyGovernor(ready(c),l).check(dataclasses.replace(s,comm_errors=[True]*7),read_only=False)

def test_joint_and_gripper_limits(env):
 c,s,l=env; gov=SafetyGovernor(ready(c),l); zero=[0.]*7
 assert gov.joint_step(s,[.001]+zero[1:],.1,zero,read_only=False)[0]==.001
 with pytest.raises(SafetyError,match='velocity'): gov.joint_step(s,[.2]+zero[1:],.1,zero,read_only=False)
 with pytest.raises(SafetyError,match='acceleration'): gov.joint_step(s,[.01]+zero[1:],.1,zero,read_only=False)
 with pytest.raises(SafetyError,match='margin'): gov.joint_step(s,[c.joint_max_rad[0]]+zero[1:],100,zero,read_only=False)
 with pytest.raises(SafetyError,match='gripper'): gov.gripper(s,.08,1,read_only=False)
 with pytest.raises(SafetyError,match='workspace'): gov.workspace([0,0,.01,0,0,0])
 with pytest.raises(SafetyError,match='tracking'): gov.tracking(zero,[.1]+zero[1:])
 assert l.latched

def test_whitelist_is_bounded(env):
 c,s,l=env; c=dataclasses.replace(c,read_only=False); gov=SafetyGovernor(c,l)
 with pytest.raises(SafetyError,match='0.02'): gov.joint_step(s,[.03]+[0.]*6,1,[0.]*7,kind='jog',jog_whitelisted=True,read_only=False)

def test_real_hard_block(env,monkeypatch):
 c,_,_=env
 assert RealNeroBackend(c,False).read_only is False
 from pyAgxArm.protocols.can_protocol.comms.can_comm import CanCommImpl
 from can.interfaces.gs_usb import GsUsbBus
 from pyAgxArm import AgxArmFactory
 original_comm,original_bus=CanCommImpl.send,GsUsbBus.send
 class Dummy:
  class OPTIONS:
   class EFFECTOR: AGX_GRIPPER='gripper'
  def init_effector(self,*a): return None
  def connect(self):
   with pytest.raises(PermissionError): CanCommImpl.send(None,None)
   with pytest.raises(PermissionError): GsUsbBus.send(None,None)
  def disconnect(self): pass
 monkeypatch.setattr(AgxArmFactory,'create_arm',lambda *a:Dummy())
 b=RealNeroBackend(c); b.connect()
 try:
  assert b.blocked_tx_attempts==2 and b.tx_frames==0
  with pytest.raises(PermissionError): b.move_js([0]*7)
  with pytest.raises(PermissionError): b.gripper(.05,1)
  assert b.blocked_tx_attempts==4 and b.tx_frames==0
  with pytest.raises(RuntimeError): RealNeroBackend(c).connect()
 finally: b.close()
 assert CanCommImpl.send is original_comm and GsUsbBus.send is original_bus

def test_can_guards_restored_on_initialization_failure(env,monkeypatch):
 from pyAgxArm.protocols.can_protocol.comms.can_comm import CanCommImpl
 from can.interfaces.gs_usb import GsUsbBus
 from pyAgxArm import AgxArmFactory
 originals=(CanCommImpl.send,GsUsbBus.send)
 def fail(*a): raise RuntimeError('factory failed')
 monkeypatch.setattr(AgxArmFactory,'create_arm',fail)
 b=RealNeroBackend(env[0])
 with pytest.raises(RuntimeError,match='factory failed'): b.connect()
 assert (CanCommImpl.send,GsUsbBus.send)==originals

def test_dry_run(env):
 from panda_cable_grasp.real_nero.cli import dry_run
 dry_run(env[0])




def test_frame_sequence_counts():
 import threading
 from types import SimpleNamespace
 from panda_cable_grasp.real_nero.cameras import DualCameraRig
 class Camera:
  def __init__(self): self.seq=iter([1,2,2,5,3])
  def read(self):
   try: value=next(self.seq)
   except StopIteration: rig.stop_event.set(); return None
   return SimpleNamespace(frame_seq=value,host_mono_ns=value*1000000000)
 cam=Camera(); rig=DualCameraRig(cam,cam); rig._run('top',cam)
 stats=rig.stats()['top']
 assert stats['frames']==4 and stats['seq_gaps']==2
 assert stats['seq_duplicates']==1 and stats['seq_resets']==1


def test_gs_usb_shutdown_idempotent(monkeypatch):
 from panda_cable_grasp.real_nero.usb_can import patch_gs_usb_shutdown
 from can.interfaces.gs_usb import GsUsbBus
 import can,usb.util
 calls=[]
 monkeypatch.setattr(can.BusABC,'shutdown',lambda obj:calls.append('base'))
 monkeypatch.setattr(usb.util,'dispose_resources',lambda obj:calls.append(('dispose',obj)))
 patch_gs_usb_shutdown()
 class Device:
  gs_usb='usb-device'
  def stop(self): calls.append('stop')
 class Fake: gs_usb=Device()
 bus=Fake(); GsUsbBus.shutdown(bus); GsUsbBus.shutdown(bus)
 assert calls==['stop',('dispose','usb-device'),'base']

def test_gs_usb_shutdown_retries_failed_dispose(monkeypatch):
 from panda_cable_grasp.real_nero.usb_can import patch_gs_usb_shutdown
 from can.interfaces.gs_usb import GsUsbBus
 import can,usb.util
 calls=[]
 monkeypatch.setattr(can.BusABC,'shutdown',lambda obj:calls.append('base'))
 def dispose(obj):
  calls.append('dispose')
  if calls.count('dispose')==1: raise RuntimeError('busy')
 monkeypatch.setattr(usb.util,'dispose_resources',dispose)
 patch_gs_usb_shutdown()
 class Device:
  gs_usb='usb-device'
  def stop(self): calls.append('stop')
 class Fake: gs_usb=Device()
 bus=Fake()
 with pytest.raises(RuntimeError): GsUsbBus.shutdown(bus)
 GsUsbBus.shutdown(bus)
 assert calls==['stop','dispose','dispose','base']
