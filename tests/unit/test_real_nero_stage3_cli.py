import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from panda_cable_grasp.real_nero import calib_capture as cc
from panda_cable_grasp.real_nero.calibration import BoardSpec, load_archived_session
from panda_cable_grasp.real_nero.cameras import CameraFrame
from panda_cable_grasp.real_nero.config import load_config
from panda_cable_grasp.real_nero.robot import MockNeroBackend

ROOT=Path(r'C:\Users\27642\Desktop\mujoco')
ARCHIVE=ROOT/'真机/NERO_D436顶视标定_20261202/NERO_D436顶视标定_20261202/questarm_deploy/calib/top_20260922_184510'


def sample_state(now,**kw):
    s=MockNeroBackend().state()
    return dataclasses.replace(s,host_mono_ns=now,host_wall_ns=now,motion_status=0,
        flange_pose_m_rad=[.35,0,.3,0,0,0],tcp_pose_source='test',**kw)


def frame_for(image,intr,now):
    return CameraFrame(image,np.full(image.shape[:2],1000,dtype=np.float32),now,now,100.,1,intr,'mock',False,100.)


def test_stationarity_requires_duration_and_no_motion():
    w=cc.StationarityWindow(); base=1_000_000_000
    for i in range(6): assert not w.observe(sample_state(base+i*50_000_000),base+i*50_000_000)
    assert w.observe(sample_state(base+300_000_000),base+300_000_000)
    assert not w.observe(dataclasses.replace(sample_state(base+350_000_000),motion_status=1),base+350_000_000)
    assert not w.samples
    w.observe(sample_state(base+400_000_000),base+400_000_000)
    changed=dataclasses.replace(sample_state(base+450_000_000),q_rad=[.0011]+[0.]*6)
    assert not w.observe(changed,base+450_000_000)


def test_reject_capture_when_not_stationary_or_few_corners(tmp_path):
    now=time.perf_counter_ns(); state=sample_state(now)
    intr={'fx':400.,'fy':400.,'cx':320.,'cy':240.,'coeffs':[0]*5}
    f=frame_for(np.zeros((480,640,3),np.uint8),intr,now)
    with pytest.raises(ValueError,match='stationary'): cc.capture_sample(tmp_path,f,dataclasses.replace(state,motion_status=1),True,BoardSpec(),now_ns=now)
    with pytest.raises(ValueError,match='stationary'): cc.capture_sample(tmp_path,f,state,False,BoardSpec(),now_ns=now)
    with pytest.raises(ValueError,match='stale'): cc.capture_sample(tmp_path,f,state,True,BoardSpec(),now_ns=now+200_000_000)
    with pytest.raises(ValueError,match='corners'): cc.capture_sample(tmp_path,f,state,True,BoardSpec(),now_ns=now)
    assert not list(tmp_path.glob('P*'))


def test_capture_output_roundtrips_and_solves(tmp_path, monkeypatch):
    # Permit this isolated pytest directory when tests run inside a worktree.
    monkeypatch.setattr(cc, 'PROTECTED', tuple(p for p in cc.PROTECTED if p.name != 'worktrees'))
    archive=load_archived_session(ARCHIVE); X=np.eye(4)
    X[:3,:3]=Rotation.from_rotvec([.2,-.3,.1]).as_matrix(); X[:3,3]=[.2,-.1,.6]
    Q=np.eye(4); Q[:3,:3]=Rotation.from_rotvec([-.1,.1,.2]).as_matrix(); Q[:3,3]=[.03,.04,.02]
    for sample in archive[:8]:
        bg=X@sample['T_ct']@np.linalg.inv(Q)
        tcp=[*bg[:3,3],*Rotation.from_matrix(bg[:3,:3]).as_euler('xyz')]
        now=time.perf_counter_ns(); state=dataclasses.replace(sample_state(now),tcp_pose_m_rad=tcp)
        path=cc.capture_sample(tmp_path/'session',frame_for(sample['bgr'],sample['intrinsics'],now),state,True,BoardSpec(),now_ns=now)
        assert (path/'annot.jpg').exists() and (path/'pose.json').exists()
    loaded=load_archived_session(tmp_path/'session')
    assert len(loaded)==8
    report=cc.solve('top',tmp_path/'session',tmp_path/'solved')
    recovered=np.array(json.loads((tmp_path/'solved'/'extrinsics.json').read_text(encoding='utf-8'))['T_base_cam'])
    assert report['samples']==8
    assert np.linalg.norm(recovered[:3,3]-X[:3,3])<1e-5
    assert np.linalg.norm(Rotation.from_matrix(recovered[:3,:3].T@X[:3,:3]).as_rotvec())<1e-5
    assert (tmp_path/'solved'/'montage.jpg').exists()
    # Exercise the real CLI against samples produced by the capture path.
    import subprocess,os,sys
    env=os.environ.copy();env['PYTHONDONTWRITEBYTECODE']='1';env['TEMP']=str(tmp_path);env['TMP']=str(tmp_path)
    bootstrap = ("import runpy; from panda_cable_grasp.real_nero import calib_capture as cc; "
                 "cc.PROTECTED=tuple(p for p in cc.PROTECTED if p.name!='worktrees'); "
                 "runpy.run_module('panda_cable_grasp.real_nero.cli',run_name='__main__')")
    proc=subprocess.run([sys.executable,'-c',bootstrap,'calib-solve','--camera','top',
                         '--session',str(tmp_path/'session'),'--out',str(tmp_path/'solved_cli')],
                        capture_output=True,text=True,env=env,timeout=30)
    assert proc.returncode==0,proc.stderr
    cli_x=np.array(json.loads((tmp_path/'solved_cli'/'extrinsics.json').read_text(encoding='utf-8'))['T_base_cam'])
    assert np.linalg.norm(cli_x-X)<1e-5
    with pytest.raises(FileExistsError): cc.solve('top',tmp_path/'session',tmp_path/'solved')


def test_record_workspace_writes_bounds(tmp_path, monkeypatch):
    monkeypatch.setattr(cc, 'PROTECTED', tuple(p for p in cc.PROTECTED if p.name != 'worktrees'))
    current={'x':0.}
    class FakeRobot:
        tx_frames=0;blocked_tx_attempts=0
        def __init__(self,cfg,read_only): assert read_only is True
        def connect(self): pass
        def close(self): pass
        def state(self):
            n=time.perf_counter_ns();s=sample_state(n)
            return dataclasses.replace(s,tcp_pose_m_rad=[current['x'],.2,.3,0,0,0])
    labels=iter(['xmin','xmax','done'])
    def prompt(_):
        label=next(labels); current['x']={'xmin':-.1,'xmax':.4,'done':0}[label];return label
    path=tmp_path/'workspace.json'; output=[]
    result=cc.record_workspace(path,load_config(),input_fn=prompt,print_fn=output.append,backend_factory=FakeRobot)
    assert result=={'min_m':[-.1,.2,.3],'max_m':[.4,.2,.3]}
    content=json.loads(path.read_text(encoding='utf-8'))
    assert [x['label'] for x in content['points']]==['xmin','xmax'] and content['tx_frames']==0
    assert any('xyz bounds' in x for x in output)


def test_protected_paths():
    for path in (ROOT/'真机'/'example',ROOT/'mujoco_dynamic_DLO'/'new',ROOT/'AGENTS.md'):
        with pytest.raises(ValueError): cc.writable_path(path)
