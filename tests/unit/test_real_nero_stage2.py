import dataclasses,math,sys,time
import pytest
from panda_cable_grasp.real_nero.config import load_config
from panda_cable_grasp.real_nero.robot import MockNeroBackend,RealNeroBackend
from panda_cable_grasp.real_nero.safety import SafetyGovernor,EstopLatch,SafetyError
from panda_cable_grasp.real_nero.trajectory import plan_jog

@pytest.fixture
def setup(tmp_path):
 cfg=dataclasses.replace(load_config(),read_only=False,calibration_reviewed=False)
 latch=EstopLatch(tmp_path/'stop'); state=MockNeroBackend().state()
 return cfg,latch,state

def test_quintic_constraints():
 p,d=plan_jog([0.]*7,1,.05); dt=.02
 v=[(b[0]-a[0])/dt for a,b in zip(p,p[1:])]; a=[(y-x)/dt for x,y in zip(v,v[1:])]
 assert p[-1][0]==pytest.approx(.05) and max(map(abs,v))<=.08 and max(map(abs,a))<=.15
 for j,d in [(1,.051),(0,.01),(8,.01),(1,float('nan'))]:
  with pytest.raises(ValueError): plan_jog([0.]*7,j,d)

def test_gripper_bounds_and_freshness(setup):
 cfg,l,s=setup; gov=SafetyGovernor(cfg,l)
 assert gov.validate_gripper_test(s,.05,1)==(.05,1)
 for width,force in [(-.01,1),(.076,1),(.05,.49),(.05,1.51)]:
  with pytest.raises(SafetyError): gov.validate_gripper_test(s,width,force)
 stale=dataclasses.replace(s,host_mono_ns=time.perf_counter_ns()-1_000_000_000)
 with pytest.raises(SafetyError,match='timeout'): gov.validate_gripper_test(stale,.05,1)
 l.trigger()
 with pytest.raises(SafetyError,match='estop'): gov.validate_gripper_test(s,.05,1)

def test_jog_limits(setup):
 cfg,l,s=setup; gov=SafetyGovernor(cfg,l); q=[0.]*7
 with pytest.raises(SafetyError): gov.validate_stage2_jog(s,[.051]+q[1:],1)
 with pytest.raises(SafetyError): gov.validate_stage2_jog(s,[.01,.01]+q[2:],1)
 with pytest.raises(SafetyError,match='velocity'): gov.validate_stage2_jog(s,[.01]+q[1:],.02)
 with pytest.raises(SafetyError,match='acceleration'): gov.validate_stage2_jog(s,[.001]+q[1:],.02)
 with pytest.raises(SafetyError): gov.validate_stage2_jog(s,q,.02,max_vel_rad_s=.081)
 with pytest.raises(SafetyError): gov.check(s,kind='trajectory',read_only=False)

def test_non_tty_and_real_disabled(monkeypatch,capsys):
 from panda_cable_grasp.real_nero.cli import confirm_operator,stage2_mock
 from types import SimpleNamespace
 class Pipe:
  def isatty(self): return False
 monkeypatch.setattr(sys,'stdin',Pipe())
 with pytest.raises(RuntimeError,match='TTY'): confirm_operator('target details')
 assert 'target details' in capsys.readouterr().out
 with pytest.raises(RuntimeError,match='TTY'): stage2_mock(SimpleNamespace(mock=False),load_config())

def test_mock_operations(setup):
 from panda_cable_grasp.real_nero.operations import execute_mock
 cfg,l,_=setup
 class Clock:
  t=0.
  def now(self): return self.t
  def sleep(self,v): self.t+=v
 clock=Clock()
 for kind,kwargs in [('test-gripper',{}),('hold-verify',{'seconds':.2}),('jog-joint',{'joint':1,'delta':.02})]:
  r=execute_mock(MockNeroBackend(),cfg,l,kind,clock=clock.now,sleep=clock.sleep,**kwargs)
  assert r['mode']=='mock'
  if kind=='test-gripper': assert r['final_width_m']==.05
  if kind=='jog-joint': assert r['final_q_rad'][0]==pytest.approx(.02)

def test_interrupt_latches(setup):
 from panda_cable_grasp.real_nero.operations import execute_mock
 cfg,l,_=setup
 def stop(_): raise KeyboardInterrupt
 with pytest.raises(KeyboardInterrupt): execute_mock(MockNeroBackend(),cfg,l,'hold-verify',sleep=stop)
 assert l.latched

def test_sdk_mapping_inspection():
 import inspect
 from pyAgxArm.protocols.can_protocol.drivers.nero.default.driver import Driver as NeroDriverDefault
 from pyAgxArm.protocols.can_protocol.drivers.effector.agx_gripper.default.driver import Driver as AgxGripperDriverDefault
 motion=inspect.getsource(NeroDriverDefault.move_js)
 gripper=inspect.getsource(AgxGripperDriverDefault.move_gripper_m)
 assert "_maybe_set_motion_mode('js')" in motion and '_send_msgs(msgs)' in motion
 assert 'value * 1e6' in gripper and 'force * 1e3' in gripper

@pytest.mark.parametrize('args,marker',[
 (['test-gripper','--mock'],'final_width_m'),
 (['hold-verify','--seconds','.1','--mock'],'max_tracking_error_rad'),
 (['jog-joint','--joint','1','--delta','.02','--mock'],'final_q_rad'),
])
def test_mock_cli_process(args,marker,tmp_path):
 import subprocess,os
 env=os.environ.copy(); env['PYTHONDONTWRITEBYTECODE']='1'; env['TEMP']=str(tmp_path);env['TMP']=str(tmp_path)
 result=subprocess.run([sys.executable,'-m','panda_cable_grasp.real_nero.cli',*args],capture_output=True,text=True,env=env,timeout=10)
 assert result.returncode==0, result.stderr
 assert marker in result.stdout


def test_operator_confirmation_exact_yes(monkeypatch):
 from panda_cable_grasp.real_nero.cli import confirm_operator
 class TTY:
  def isatty(self): return True
 monkeypatch.setattr(sys,'stdin',TTY()); monkeypatch.setattr('builtins.input',lambda _: 'yes')
 with pytest.raises(RuntimeError,match='did not confirm'): confirm_operator('preview')
 monkeypatch.setattr('builtins.input',lambda _: 'YES'); confirm_operator('preview')

def make_fake_backend(tmp_path,mode='CAN_CTRL(0x1)',status='NORMAL(0x0)'):
 cfg=dataclasses.replace(load_config(),read_only=False); latch=EstopLatch(tmp_path/'estop')
 backend=RealNeroBackend(cfg,read_only=False); events=[]
 class Arm:
  def set_auto_set_motion_mode_enabled(self,x): events.append(('auto',x))
  def set_speed_percent(self,x): events.append(('speed',x))
  def set_motion_mode(self,x): events.append(('mode',x))
  def move_js(self,x): events.append(('move_js',x))
 class Gripper:
  def move_gripper_m(self,w,f): events.append(('gripper',w,f))
 backend.robot=Arm();backend.effector=Gripper();backend.set_governor(SafetyGovernor(cfg,latch))
 template=MockNeroBackend().state()
 def state(): return dataclasses.replace(template,ctrl_mode=mode,arm_status=status,host_mono_ns=time.perf_counter_ns())
 backend.state=state
 return backend,events,latch

def test_prepare_rejects_ethernet_without_sends(tmp_path):
 b,events,_=make_fake_backend(tmp_path,mode='ETHERNET_CONTROL_MODE(0x3)')
 with pytest.raises(RuntimeError,match='select CAN'): b.prepare_streaming([0.]*7)
 assert events==[] and b.tx_frames==0

def test_prepare_singularity_explicit_opt_in(tmp_path,capsys):
 b,events,_=make_fake_backend(tmp_path,status='SINGULARITY_POINT(0x3)')
 with pytest.raises(RuntimeError,match='not NORMAL'): b.prepare_streaming([0.]*7)
 assert not events
 b.prepare_streaming([0.]*7,allow_singularity_joint_jog=True)
 assert events==[('auto',False),('speed',10),('mode','js'),('move_js',[0.]*7)]
 assert 'WARNING' in capsys.readouterr().out

def test_gripper_maps_units_and_mode(tmp_path):
 b,events,_=make_fake_backend(tmp_path)
 b.set_gripper(.05,1.0)
 assert events==[('gripper',.05,1.)]
 with pytest.raises(SafetyError): b.set_gripper(.05,1.6)
 b,events,_=make_fake_backend(tmp_path,mode='ETHERNET_CONTROL_MODE(0x3)')
 with pytest.raises(RuntimeError,match='select CAN'): b.set_gripper(.05,1.)
 assert not events

def test_write_connection_is_fake_and_auto_mode_disabled(monkeypatch,tmp_path):
 from pyAgxArm import AgxArmFactory
 events=[]
 class Fake:
  class OPTIONS:
   class EFFECTOR: AGX_GRIPPER='gripper'
  def init_effector(self,x): events.append(('init',x)); return object()
  def connect(self): events.append(('connect',))
  def set_auto_set_motion_mode_enabled(self,x): events.append(('auto',x))
  def disconnect(self): events.append(('disconnect',))
 monkeypatch.setattr(AgxArmFactory,'create_arm',lambda *a:Fake())
 b=RealNeroBackend(load_config(),read_only=False)
 b.connect();b.close()
 assert events==[('init','gripper'),('connect',),('auto',False),('disconnect',)]
 assert b.tx_frames==0

@pytest.mark.parametrize('drift,allowed',[(.003,True),(.010,True),(.0101,False),(.020,False)])
def test_prepare_pose_drift_rejects_seed(tmp_path,drift,allowed):
 b,events,_=make_fake_backend(tmp_path); original=b.state; n=[0]
 def drifting():
  n[0]+=1; s=original()
  return dataclasses.replace(s,q_rad=([0.]*7 if n[0]==1 else [drift]+[0.]*6))
 b.state=drifting
 if allowed:
  state=b.prepare_streaming([0.]*7)
  assert state.q_rad[0]==drift and events[-1]==('move_js',[drift]+[0.]*6)
 else:
  with pytest.raises(RuntimeError,match='pose drift after'): b.prepare_streaming([0.]*7)
  assert all(e[0]!='move_js' for e in events)

@pytest.mark.parametrize('drift,allowed',[(.009,True),(.010,True),(.0101,False),(.020,False)])
def test_default_pre_setup_drift_limit(tmp_path,drift,allowed):
 b,events,_=make_fake_backend(tmp_path); original=b.state
 b.state=lambda:dataclasses.replace(original(),q_rad=[drift]+[0.]*6)
 if allowed:
  assert b.prepare_streaming([0.]*7).q_rad[0]==drift
 else:
  with pytest.raises(RuntimeError,match='pose drift before'): b.prepare_streaming([0.]*7)
  assert not events

@pytest.mark.parametrize('drift,allowed',[(.009,True),(.020,False)])
def test_confirmation_opt_in_still_bounds_setup_drift(tmp_path,drift,allowed):
 b,events,_=make_fake_backend(tmp_path); original=b.state; reads=[0]
 def feedback():
  reads[0]+=1
  return dataclasses.replace(original(),motion_status=0,q_rad=([0.]*7 if reads[0]==1 else [drift]+[0.]*6))
 b.state=feedback
 if allowed:
  assert b.prepare_streaming([0.]*7,allow_confirmation_drift=True).q_rad[0]==drift
 else:
  with pytest.raises(RuntimeError,match='pose drift after'): b.prepare_streaming([0.]*7,allow_confirmation_drift=True)
  assert not any(e[0]=='move_js' for e in events)

@pytest.mark.parametrize('drift,allowed',[(.009,True),(.020,False)])
def test_stage2_confirmation_drift_limit(monkeypatch,tmp_path,drift,allowed):
 from types import SimpleNamespace
 from panda_cable_grasp.real_nero import operations
 cfg=load_config(); latch=EstopLatch(tmp_path/'estop'); events=[]
 initial=MockNeroBackend().state()
 current=dataclasses.replace(initial,q_rad=[drift]+[0.]*6)
 class Backend:
  _prepared=False
  def set_governor(self,gov): pass
  def connect(self): events.append('connect')
  def close(self): events.append('close')
  def set_gripper(self,*args): events.append('gripper')
 clock=[0.]
 def advance(): clock[0]+=.1; return clock[0]
 monkeypatch.setattr(operations,'time',SimpleNamespace(monotonic=advance,sleep=lambda _:None))
 monkeypatch.setattr(operations,'read_initial',lambda *args,**kwargs:dataclasses.replace(current,host_mono_ns=time.perf_counter_ns()))
 if allowed:
  operations.execute_real(Backend(),cfg,latch,'test-gripper',initial)
  assert 'gripper' in events
 else:
  with pytest.raises(SafetyError,match='pose changed after confirmation'):
   operations.execute_real(Backend(),cfg,latch,'test-gripper',initial)
  assert 'gripper' not in events

def test_prepare_notifies_immediately_before_first_joint_frame(tmp_path):
 b,events,_=make_fake_backend(tmp_path)
 b.prepare_streaming([0.]*7,before_seed_motion=lambda:events.append(('motion_start',)))
 assert events[-2:]==[('motion_start',),('move_js',[0.]*7)]

def test_prepare_drift_rejection_does_not_notify_motion(tmp_path):
 b,events,_=make_fake_backend(tmp_path); notifications=[]
 with pytest.raises(RuntimeError,match='pose drift before'):
  b.prepare_streaming([.1]+[0.]*6,before_seed_motion=lambda:notifications.append(True))
 assert not notifications and not events

@pytest.mark.parametrize('drift,allowed', [(.007, True), (.009, False)])
def test_confirmation_drift_is_bounded_and_uses_measured_seed(tmp_path, drift, allowed):
 b,events,_=make_fake_backend(tmp_path); original=b.state
 b.state=lambda:dataclasses.replace(original(),q_rad=[drift]+[0.]*6,motion_status=0)
 if allowed:
  state=b.prepare_streaming([0.]*7,allow_confirmation_drift=True)
  assert state.q_rad[0]==drift and events[-1]==('move_js',[drift]+[0.]*6)
 else:
  with pytest.raises(RuntimeError,match='pose drift before'): b.prepare_streaming([0.]*7,allow_confirmation_drift=True)
  assert not events

@pytest.mark.parametrize('failures', [1, 2])
def test_can_open_retries_once_with_cleanup(monkeypatch, failures):
 from pyAgxArm import AgxArmFactory
 from panda_cable_grasp.real_nero import robot
 from pyAgxArm.protocols.can_protocol.comms.can_comm import CanCommImpl
 from can.interfaces.gs_usb import GsUsbBus
 events=[]; originals=(CanCommImpl.send,GsUsbBus.send)
 class Fake:
  class OPTIONS:
   class EFFECTOR: AGX_GRIPPER='gripper'
  def init_effector(self,_): return object()
  def connect(self):
   events.append('connect')
   if events.count('connect') <= failures: raise RuntimeError('Failed to open CAN bus')
  def disconnect(self): events.append('disconnect')
 monkeypatch.setattr(AgxArmFactory,'create_arm',lambda *_:Fake())
 monkeypatch.setattr(robot.time,'sleep',lambda seconds: events.append(('sleep',seconds)))
 b=RealNeroBackend(load_config())
 if failures==1:
  b.connect(); b.close()
 else:
  with pytest.raises(RuntimeError,match='其他终端.*USB-CAN'): b.connect()
 assert events==['connect','disconnect',('sleep',.3),'connect','disconnect']
 assert (CanCommImpl.send,GsUsbBus.send)==originals

def test_interrupt_attempts_measured_hold_then_latches(tmp_path):
 from panda_cable_grasp.real_nero.operations import execute_real
 cfg=load_config(); latch=EstopLatch(tmp_path/'stop'); state=MockNeroBackend().state(); events=[]
 class FakeBackend:
  _prepared=False
  def set_governor(self,g): self.gov=g
  def connect(self): events.append('connect')
  def close(self): events.append('close')
  def state(self): return dataclasses.replace(state,host_mono_ns=time.perf_counter_ns())
  def prepare_streaming(self,q,**kw): self._prepared=True; events.append('prepare'); return self.state()
  def send_move_js(self,q): events.append('send_attempt'); raise KeyboardInterrupt
  def try_measured_hold(self): events.append('measured_hold')
 fake=FakeBackend(); fake.cfg=cfg
 with pytest.raises(KeyboardInterrupt): execute_real(fake,cfg,latch,'hold-verify',state,seconds=.1)
 assert latch.latched and events==['connect','prepare','send_attempt','measured_hold','close']

def test_singularity_exception_is_j1_small_only(tmp_path):
 b,events,_=make_fake_backend(tmp_path,status='SINGULARITY_POINT(0x3)')
 b.prepare_streaming([0.]*7,allow_singularity_joint_jog=True)
 with pytest.raises(RuntimeError,match='only a J1'): b.send_move_js([0.,.001,0.,0.,0.,0.,0.])
 with pytest.raises(RuntimeError,match='only a J1'): b.send_move_js([.021,0.,0.,0.,0.,0.,0.])
 assert [e[0] for e in events]==['auto','speed','mode','move_js']

def test_real_cli_refuses_non_yes_before_write_connect(monkeypatch,tmp_path):
 import panda_cable_grasp.real_nero.cli as cli
 from types import SimpleNamespace
 calls=[]
 class TTY:
  def isatty(self): return True
 class FakePreview:
  def __init__(self,cfg,read_only=True):
   calls.append(('construct',read_only)); assert read_only is True
  def connect(self): calls.append(('connect',))
  def close(self): calls.append(('close',))
 monkeypatch.setattr(sys,'stdin',TTY()); monkeypatch.setattr('builtins.input',lambda _: 'NO')
 monkeypatch.setattr(cli,'RealNeroBackend',FakePreview)
 import panda_cable_grasp.real_nero.operations as ops
 monkeypatch.setattr(ops,'read_initial',lambda backend: MockNeroBackend().state())
 monkeypatch.setattr(cli,'STAGE2_RECEIPT_DIR',tmp_path)
 args=SimpleNamespace(mock=False,cmd='test-gripper',width=.05,force=1.)
 with pytest.raises(RuntimeError,match='did not confirm'): cli.stage2_mock(args,load_config())
 assert calls==[('construct',True),('connect',),('close',)]
 import json
 receipt=json.loads(next(tmp_path.glob('*.json')).read_text(encoding='utf-8'))
 assert receipt['result']=='error' and receipt['tx_frames']==0

def test_writable_transport_counts_sdk_frames(monkeypatch,tmp_path):
 from pyAgxArm import AgxArmFactory
 from pyAgxArm.protocols.can_protocol.comms.can_comm import CanCommImpl
 from can.interfaces.gs_usb import GsUsbBus
 from types import SimpleNamespace
 sent=[]
 monkeypatch.setattr(GsUsbBus,'send',lambda self,msg,*a,**kw:sent.append(msg))
 bus=SimpleNamespace(send=lambda msg,timeout=None: GsUsbBus.send(None,msg,timeout))
 comm=SimpleNamespace(send_bus=bus,last_error=None)
 def send(msg): CanCommImpl.send(comm,msg)
 class Arm:
  class OPTIONS:
   class EFFECTOR: AGX_GRIPPER='gripper'
  def init_effector(self,_): return object()
  def connect(self): pass
  def disconnect(self): pass
  def set_auto_set_motion_mode_enabled(self,v): assert v is False
  def set_speed_percent(self,v): send('speed')
  def set_motion_mode(self,v): send('mode')
  def move_js(self,q): send('joint')
 monkeypatch.setattr(AgxArmFactory,'create_arm',lambda *_:Arm())
 c=dataclasses.replace(load_config(),read_only=False); b=RealNeroBackend(c,False)
 b.connect()
 try:
  b.set_governor(SafetyGovernor(c,EstopLatch(tmp_path/'stop')))
  st=MockNeroBackend().state()
  b.state=lambda:dataclasses.replace(st,ctrl_mode='CAN_CTRL(0x1)',arm_status='NORMAL(0x0)',host_mono_ns=time.perf_counter_ns())
  with pytest.raises(PermissionError): CanCommImpl.send(comm,'unauthorized')
  b.prepare_streaming([0.]*7)
  assert sent==['speed','mode','joint'] and b.tx_frames==3 and b.blocked_tx_attempts==1
 finally: b.close()

def test_failed_disconnect_keeps_guards(monkeypatch):
 from pyAgxArm import AgxArmFactory
 from pyAgxArm.protocols.can_protocol.comms.can_comm import CanCommImpl
 from can.interfaces.gs_usb import GsUsbBus
 originals=(CanCommImpl.send,GsUsbBus.send)
 class Fake:
  class OPTIONS:
   class EFFECTOR: AGX_GRIPPER='g'
  failures=1
  def init_effector(self,_): return object()
  def connect(self): pass
  def disconnect(self):
   if self.failures: self.failures-=1; raise RuntimeError('disconnect failed')
 monkeypatch.setattr(AgxArmFactory,'create_arm',lambda *a:Fake())
 b=RealNeroBackend(load_config()); b.connect()
 with pytest.raises(RuntimeError,match='disconnect failed'): b.close()
 with pytest.raises(PermissionError): GsUsbBus.send(None,None)
 b.close()
 assert (CanCommImpl.send,GsUsbBus.send)==originals

def test_interrupted_hold_failure_keeps_interrupt_and_latch(tmp_path):
 from panda_cable_grasp.real_nero.operations import execute_real
 cfg=load_config(); latch=EstopLatch(tmp_path/'stop'); state=MockNeroBackend().state()
 class FakeBackend:
  _prepared=False
  def set_governor(self,g): pass
  def connect(self): pass
  def close(self): pass
  def state(self): return dataclasses.replace(state,host_mono_ns=time.perf_counter_ns())
  def prepare_streaming(self,q,**kwargs): self._prepared=True; return self.state()
  def send_move_js(self,q): raise KeyboardInterrupt
  def try_measured_hold(self): raise RuntimeError('hold failed')
 fake=FakeBackend(); fake.cfg=cfg
 with pytest.raises(KeyboardInterrupt) as err: execute_real(fake,cfg,latch,'hold-verify',state,seconds=.1)
 assert latch.latched and 'hold failed' in err.value.__notes__[0]


def test_robot_state_requires_all_packet_groups_to_advance():
 from types import SimpleNamespace as N
 names=('joint_12','joint_34','joint_56','joint_7','end_pose_xy','end_pose_zrx','end_pose_ryrz')
 parser=N(**{name:N(timestamp=1.) for name in names})
 status=N(timestamp=1.,msg=N(err_status=N(**{**{f'communication_status_joint_{i}':False for i in range(1,8)},**{f'joint_{i}_angle_limit':False for i in range(1,8)}}),arm_status='NORMAL',ctrl_mode='CAN_CTRL',motion_status=0))
 grip=N(timestamp=1.,msg=N(mode='width',value=.05))
 joint=N(timestamp=1.,msg=[0.]*7,hz=100.)
 pose=N(timestamp=1.,msg=[.35,0,.3,0,0,0])
 arm=N(_parser=parser,get_joint_angles=lambda:joint,get_flange_pose=lambda:pose,get_arm_status=lambda:status)
 b=RealNeroBackend(load_config());b.robot=arm;b.effector=N(get_gripper_status=lambda:grip)
 assert b.state() is None
 for name in names: getattr(parser,name).timestamp=2.
 status.timestamp=2.;grip.timestamp=2.
 state=b.state()
 assert state is not None and state.tcp_pose_source=='configured_offset_not_independently_verified'
 assert state.tcp_pose_m_rad[0]==pytest.approx(.1790)
 assert state.tcp_pose_m_rad[2]==pytest.approx(.2765)

def test_real_cli_yes_routes_only_to_fake(monkeypatch,tmp_path):
 import panda_cable_grasp.real_nero.cli as cli
 import panda_cable_grasp.real_nero.operations as ops
 from types import SimpleNamespace
 calls=[]
 class TTY:
  def isatty(self): return True
 class Fake:
  def __init__(self,cfg,read_only=True):
   self.read_only=read_only;self.tx_frames=0;self.blocked_tx_attempts=0;self._last_state=None;calls.append(('construct',read_only))
  def connect(self): calls.append(('connect',self.read_only))
  def close(self): calls.append(('close',self.read_only))
 monkeypatch.setattr(sys,'stdin',TTY());monkeypatch.setattr('builtins.input',lambda _:'YES')
 monkeypatch.setattr(cli,'RealNeroBackend',Fake);monkeypatch.setattr(cli,'STAGE2_RECEIPT_DIR',tmp_path)
 monkeypatch.setattr(ops,'read_initial',lambda backend:MockNeroBackend().state())
 def fake_execute(backend,cfg,latch,kind,initial,**kwargs):
  calls.append(('execute_fake',backend.read_only));return {'final_state':dataclasses.asdict(initial),'max_tracking_error_rad':0.}
 monkeypatch.setattr(ops,'execute_real',fake_execute)
 cli.stage2_mock(SimpleNamespace(mock=False,cmd='hold-verify',seconds=.1,allow_singularity_joint_jog=False),load_config())
 assert calls==[('construct',True),('connect',True),('close',True),('construct',False),('execute_fake',False)]
 import json
 receipt=json.loads(next(tmp_path.glob('*.json')).read_text(encoding='utf-8'))
 assert receipt['result']=='completed' and receipt['tx_frames']==0 and receipt['final_state']

def test_latch_blocks_each_transport_frame(monkeypatch,tmp_path):
 from pyAgxArm import AgxArmFactory
 from pyAgxArm.protocols.can_protocol.comms.can_comm import CanCommImpl
 from can.interfaces.gs_usb import GsUsbBus
 from types import SimpleNamespace
 sent=[]
 monkeypatch.setattr(GsUsbBus,'send',lambda self,msg,*a,**kw:sent.append(msg))
 bus=SimpleNamespace(send=lambda msg,timeout=None: GsUsbBus.send(None,msg,timeout))
 comm=SimpleNamespace(send_bus=bus,last_error=None)
 class Arm:
  class OPTIONS:
   class EFFECTOR: AGX_GRIPPER='g'
  def init_effector(self,_): return object()
  def connect(self): pass
  def disconnect(self): pass
  def set_auto_set_motion_mode_enabled(self,_): pass
 monkeypatch.setattr(AgxArmFactory,'create_arm',lambda *_:Arm())
 cfg=dataclasses.replace(load_config(),read_only=False); latch=EstopLatch(tmp_path/'stop'); b=RealNeroBackend(cfg,False)
 b.connect()
 try:
  b.set_governor(SafetyGovernor(cfg,latch))
  with b._allow_output():
   CanCommImpl.send(comm,'first'); latch.trigger()
   with pytest.raises(PermissionError): CanCommImpl.send(comm,'blocked')
  assert sent==['first'] and b.tx_frames==1 and b.blocked_tx_attempts==1
 finally: b.close()

def make_handoff_backend(tmp_path,*,motion_status=0,ack=True,drift_at=None,drift_m=.02):
 cfg=dataclasses.replace(load_config(),read_only=False); latch=EstopLatch(tmp_path/'stop')
 b=RealNeroBackend(cfg,read_only=False); b.set_governor(SafetyGovernor(cfg,latch)); events=[]
 class Arm:
  def set_auto_set_motion_mode_enabled(self,x): events.append(('auto',x))
  def set_speed_percent(self,x): events.append(('speed',x))
  def set_motion_mode(self,x): events.append(('mode',x))
  def move_js(self,x): events.append(('seed',x))
 b.robot=Arm(); initial=MockNeroBackend().state(); reads=[0]
 def feedback():
  reads[0]+=1
  seeded=any(e[0]=='seed' for e in events)
  now=time.perf_counter_ns()
  q=[0.]*7
  if drift_at=='before_seed' and any(e[0]=='mode' for e in events): q[0]=drift_m
  if drift_at=='after_seed' and seeded: q[0]=drift_m
  return dataclasses.replace(initial,q_rad=q,arm_status='NORMAL(0x0)',
    ctrl_mode='CAN_CTRL(0x1)' if ack and seeded else 'ETHERNET_CONTROL_MODE(0x3)',
    motion_status=motion_status,status_sequence=2 if seeded else 1,
    status_mono_ns=now,host_mono_ns=now)
 b.state=feedback
 return b,events,reads

def test_ethernet_handoff_success(tmp_path):
 b,events,_=make_handoff_backend(tmp_path)
 result=b.prepare_streaming([0.]*7,claim_idle_ethernet=True)
 assert result.ctrl_mode.startswith('CAN_CTRL') and b._prepared
 assert events==[('auto',False),('speed',10),('mode','js'),('seed',[0.]*7)]

def test_ethernet_handoff_refuses_nonstationary_or_unclaimed(tmp_path):
 b,events,_=make_handoff_backend(tmp_path,motion_status=1)
 with pytest.raises(RuntimeError,match='stationary'): b.prepare_streaming([0.]*7,claim_idle_ethernet=True)
 assert events==[]
 b,events,_=make_handoff_backend(tmp_path)
 with pytest.raises(RuntimeError,match='select CAN'): b.prepare_streaming([0.]*7)
 assert events==[]

@pytest.mark.parametrize('where',['before_seed','after_seed'])
def test_ethernet_handoff_refuses_pose_drift(tmp_path,where):
 b,events,_=make_handoff_backend(tmp_path,drift_at=where)
 with pytest.raises(RuntimeError,match='pose drift'): b.prepare_streaming([0.]*7,claim_idle_ethernet=True)
 assert not b._prepared
 assert (any(e[0]=='seed' for e in events)) == (where=='after_seed')

@pytest.mark.parametrize('where',['before_seed','after_seed'])
def test_ethernet_handoff_accepts_small_static_drift(tmp_path,where):
 b,events,_=make_handoff_backend(tmp_path,drift_at=where,drift_m=.009)
 result=b.prepare_streaming([0.]*7,claim_idle_ethernet=True)
 assert b._prepared and result.q_rad[0]==.009

def test_ethernet_handoff_ack_timeout(tmp_path):
 b,events,_=make_handoff_backend(tmp_path,ack=False)
 start=time.monotonic()
 with pytest.raises(RuntimeError,match='timed out'): b.prepare_streaming([0.]*7,claim_idle_ethernet=True)
 assert .15<=time.monotonic()-start<1 and not b._prepared
 assert events==[('auto',False),('speed',10),('mode','js'),('seed',[0.]*7)]

def test_handoff_rejects_old_can_status(tmp_path):
 b,events,_=make_handoff_backend(tmp_path)
 original=b.state
 def old_status():
  s=original(); return dataclasses.replace(s,status_sequence=1,status_mono_ns=s.host_mono_ns)
 b.state=old_status
 with pytest.raises(RuntimeError,match='timed out'): b.prepare_streaming([0.]*7,claim_idle_ethernet=True)
 assert not b._prepared

def test_gripper_uses_handoff_before_command(tmp_path):
 from panda_cable_grasp.real_nero.operations import execute_real
 cfg=load_config(); latch=EstopLatch(tmp_path/'stop'); template=MockNeroBackend().state(); events=[]
 class Fake:
  _prepared=False
  def __init__(self): self.cfg=cfg;self.can=False
  def set_governor(self,g): pass
  def connect(self): events.append('connect')
  def close(self): events.append('close')
  def state(self): return dataclasses.replace(template,host_mono_ns=time.perf_counter_ns(),ctrl_mode='CAN_CTRL(0x1)' if self.can else 'ETHERNET_CONTROL_MODE(0x3)')
  def prepare_streaming(self,q,**kwargs): events.append(('prepare',kwargs));self.can=True;return self.state()
  def set_gripper(self,w,f): events.append(('gripper',w,f))
 fake=Fake(); execute_real(fake,cfg,latch,'test-gripper',template,width=.05,force=1.,claim_idle_ethernet=True)
 assert events==['connect',('prepare',{'claim_idle_ethernet':True}),('gripper',.05,1.),'close']

@pytest.mark.parametrize('command',['test-gripper','hold-verify','jog-joint'])
def test_handoff_flag_is_advertised(command,tmp_path):
 import subprocess,os
 env=os.environ.copy();env['PYTHONDONTWRITEBYTECODE']='1';env['TEMP']=str(tmp_path);env['TMP']=str(tmp_path)
 p=subprocess.run([sys.executable,'-m','panda_cable_grasp.real_nero.cli',command,'--help'],env=env,capture_output=True,text=True,timeout=10)
 assert p.returncode==0 and '--claim-idle-ethernet' in p.stdout

def test_handoff_rejects_motion_started_before_mode(tmp_path):
 b,events,_=make_handoff_backend(tmp_path); original=b.state
 def status_changes():
  s=original()
  return dataclasses.replace(s,ctrl_mode='CAN_CTRL(0x1)',motion_status=1) if any(e[0]=='speed' for e in events) else s
 b.state=status_changes
 with pytest.raises(RuntimeError,match='motion status changed'): b.prepare_streaming([0.]*7,claim_idle_ethernet=True)
 assert events==[('auto',False),('speed',10)] and not b._prepared
