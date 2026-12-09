"""Read-only ChArUco capture, offline solve and workspace recording."""
from __future__ import annotations
import dataclasses
import json
import math
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from .calibration import BoardSpec, detect_charuco_pose, load_archived_session, render_verification_montage, solve_handeye
from .robot import RealNeroBackend
from .cameras import TopD436Camera, create_wrist_camera

ROOT=Path('C:/Users/27642/Desktop/mujoco')
TEMP_ROOT=ROOT/'outputs/tmp/real_nero_stage3'
PROTECTED=(ROOT/'真机', ROOT/'mujoco_dynamic_DLO', ROOT/'worktrees')


def writable_path(path):
    p=Path(path).expanduser().resolve()
    for forbidden in PROTECTED:
        target=forbidden.resolve()
        if p==target or target in p.parents:
            raise ValueError(f'Protected path: {p}')
    if p==ROOT.resolve() or p.name.casefold().startswith('agents') and p.suffix.lower()=='.md':
        raise ValueError(f'Protected path: {p}')
    return p


def board_spec_for(session,override=None):
    if override is not None: return BoardSpec.from_json(override)
    for name in ('board_spec_used.json','board_spec.json'):
        path=Path(session)/name
        if path.exists(): return BoardSpec.from_json(path)
    return BoardSpec()


def write_json_new(path,data):
    with Path(path).open('x',encoding='utf-8') as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)


def encode_jpeg_new(path,image):
    ok,buffer=cv2.imencode('.jpg',image)
    if not ok: raise OSError(f'Could not encode {path}')
    with Path(path).open('xb') as f: f.write(buffer.tobytes())


class StationarityWindow:
    """Fresh samples covering >=0.3 s; reject gaps, motion, and joint drift."""
    def __init__(self,duration_s=.3,max_age_s=.15,max_delta_rad=.001):
        self.duration_ns=int(duration_s*1e9); self.max_age_ns=int(max_age_s*1e9)
        self.max_delta_rad=max_delta_rad; self.samples=deque()
    def observe(self,state,now_ns=None):
        now=time.perf_counter_ns() if now_ns is None else now_ns
        if state is None or type(state.motion_status) is not int or state.motion_status!=0:
            self.samples.clear(); return False
        if (len(state.comm_errors)!=7 or len(state.limit_errors)!=7 or
            any(type(x) is not bool or x for x in [*state.comm_errors,*state.limit_errors])):
            self.samples.clear(); return False
        q=np.asarray(state.q_rad,dtype=float)
        if q.shape!=(7,) or not np.isfinite(q).all() or not 0<=now-state.host_mono_ns<=self.max_age_ns:
            self.samples.clear(); return False
        if self.samples and (now<=self.samples[-1][0] or now-self.samples[-1][0]>self.max_age_ns): self.samples.clear()
        self.samples.append((now,q.copy()))
        while len(self.samples)>1 and now-self.samples[1][0]>=self.duration_ns: self.samples.popleft()
        values=np.array([x[1] for x in self.samples])
        if np.max(np.ptp(values,axis=0))>=self.max_delta_rad:
            self.samples.clear(); self.samples.append((now,q.copy())); return False
        return len(self.samples)>=2 and now-self.samples[0][0]>=self.duration_ns


def frame_is_fresh(frame,state,now_ns,max_age_s=.15):
    limit=int(max_age_s*1e9)
    return (frame is not None and state is not None and 0<=now_ns-frame.host_mono_ns<=limit
            and 0<=now_ns-state.host_mono_ns<=limit and abs(frame.host_mono_ns-state.host_mono_ns)<=limit)


def annotate_charuco(image,spec):
    board=spec.board(); gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    corners,ids,_,_=cv2.aruco.CharucoDetector(board).detectBoard(gray)
    annotated=image.copy(); n=0 if ids is None else len(ids)
    if n: cv2.aruco.drawDetectedCornersCharuco(annotated,corners.reshape(-1,1,2),ids.reshape(-1,1))
    return n,annotated


def capture_sample(session,frame,state,stable,board_spec,min_corners=12,*,now_ns=None):
    now=time.perf_counter_ns() if now_ns is None else now_ns
    if type(min_corners) is not int or min_corners<4: raise ValueError('min_corners must be at least 4')
    if not stable or state is None or state.motion_status!=0: raise ValueError('robot not verified stationary')
    if not frame_is_fresh(frame,state,now): raise ValueError('stale frame, robot feedback, or timestamp skew')
    if state.tcp_pose_m_rad is None or state.flange_pose_m_rad is None: raise ValueError('TCP or flange pose unavailable')
    count,annot=annotate_charuco(frame.bgr,board_spec)
    n,Tct,rms=detect_charuco_pose(frame.bgr,frame.intrinsics,board_spec,min_corners=min_corners)
    if count<min_corners or n<min_corners or Tct is None: raise ValueError(f'insufficient corners: {n}')
    root=writable_path(session); root.mkdir(parents=True,exist_ok=True)
    spec_path=root/'board_spec_used.json'; spec=dataclasses.asdict(board_spec); spec['squares']=list(spec['squares'])
    if spec_path.exists():
        if dataclasses.asdict(BoardSpec.from_json(spec_path))!=dataclasses.asdict(board_spec): raise ValueError('board specification differs from session')
    else: write_json_new(spec_path,spec)
    idx=0
    while (root/f'P{idx:02d}').exists(): idx+=1
    folder=root/f'P{idx:02d}'; folder.mkdir()
    tcp=list(map(float,state.tcp_pose_m_rad)); quat=Rotation.from_euler('xyz',tcp[3:]).as_quat().tolist()
    meta={'intrinsics':frame.intrinsics,'host_mono_ns':frame.host_mono_ns,'host_wall_ns':frame.host_wall_ns,
          'device_ts_ms':frame.device_ts_ms,'depth_device_ts_ms':frame.depth_device_ts_ms,'frame_seq':int(frame.frame_seq),
          'usb_type':frame.usb_type,'degraded_mode':frame.degraded_mode}
    pose={'label':folder.name,'q_rad':list(state.q_rad),'flange_pose_m_rad':list(state.flange_pose_m_rad),
          'tcp_pose_m_rad':tcp,'tcp_pose':{'position':tcp[:3],'orientation':quat},'tcp_pose_source':state.tcp_pose_source,
          'robot_host_mono_ns':state.host_mono_ns,'robot_host_wall_ns':state.host_wall_ns,'motion_status':state.motion_status,
          'frame_robot_skew_ms':abs(frame.host_mono_ns-state.host_mono_ns)/1e6,'charuco_corners':n,'reprojection_rms_px':rms}
    with (folder/'frame.npz').open('xb') as f: np.savez_compressed(f,bgr=frame.bgr,depth_mm=frame.depth_mm,meta=np.array(json.dumps(meta,ensure_ascii=False,allow_nan=False)))
    write_json_new(folder/'pose.json',pose); encode_jpeg_new(folder/'annot.jpg',annot)
    return folder


def capture(camera_name,session,cfg,board_spec=None,min_corners=12):
    root=writable_path(session); spec=board_spec_for(root,board_spec)
    if min_corners<4: raise ValueError('min_corners must be at least 4')
    camera=TopD436Camera(cfg) if camera_name=='top' else create_wrist_camera(cfg)
    robot=RealNeroBackend(cfg,read_only=True); window=StationarityWindow(max_age_s=cfg.feedback_timeout_s)
    saved=0
    try:
        robot.connect(); camera.start()
        while True:
            frame=camera.read(); state=robot.state(); now=time.perf_counter_ns(); stable=window.observe(state,now)
            if frame is None: continue
            count,view=annotate_charuco(frame.bgr,spec)
            lines=[f'{camera_name}: corners={count} saved={saved} stable={stable}',
                   f'q_rad: {None if state is None else np.round(state.q_rad,3).tolist()}',
                   f'flange: {None if state is None else np.round(state.flange_pose_m_rad,3).tolist()}',
                   f'tcp (configured): {None if state is None else np.round(state.tcp_pose_m_rad,3).tolist()}',
                   f'motion_status: {None if state is None else state.motion_status} | SPACE save, Q/ESC quit']
            for i,line in enumerate(lines): cv2.putText(view,line,(5,20+i*20),cv2.FONT_HERSHEY_SIMPLEX,.43,(0,255,255),1,cv2.LINE_AA)
            cv2.imshow('NERO calibration capture',view); key=cv2.waitKey(1)&0xff
            if key in (ord('q'),27): break
            if key==32:
                try:
                    folder=capture_sample(root,frame,state,stable,spec,min_corners,now_ns=time.perf_counter_ns())
                    saved+=1; print(f'saved {folder}',flush=True)
                except ValueError as exc: print(f'capture rejected: {exc}',flush=True)
    finally:
        try: camera.close()
        finally:
            robot.close(); cv2.destroyAllWindows()
        if robot.tx_frames!=0: raise RuntimeError('read-only CAN transmit detected')
        print(f'capture complete: {saved} samples, tx_frames={robot.tx_frames}, blocked_tx_attempts={robot.blocked_tx_attempts}')


def solve(camera_name,session,out,board_spec=None):
    root=Path(session).expanduser().resolve(); destination=writable_path(out); destination.mkdir(parents=True,exist_ok=True)
    files=[destination/'extrinsics.json',destination/'montage.jpg',destination/'report.json']
    if any(p.exists() for p in files): raise FileExistsError(f'output files already exist in {destination}')
    spec=board_spec_for(root,board_spec); samples=load_archived_session(root,board_spec=spec)
    mode='eye_to_hand' if camera_name=='top' else 'eye_in_hand'; name='T_base_cam' if camera_name=='top' else 'T_tcp_cam'
    result=solve_handeye(samples,mode); T=result['T']; render_verification_montage(samples,T,mode,files[1])
    models=sorted({str(p['intrinsics'].get('model','unspecified')) for p in samples if isinstance(p['intrinsics'],dict)})
    warnings=[]
    if any('inverse_brown' in m.lower() for m in models):
        warnings.append('OpenCV solvePnP treats supplied coefficients as forward distortion; inverse Brown-Conrady is not converted. Reprojection and extrinsics require independent validation.')
    report={'camera':camera_name,'mode':mode,'samples':len(samples),'consistency':result['consistency'],
            'leave_one_out':result['leave_one_out'],'montage':str(files[1]),'session':str(root),
            'board_spec':dataclasses.asdict(spec),'distortion_models':models,'warnings':warnings,
            'note':'TCP pose/calibration quality and camera distortion model require review'}
    write_json_new(files[0],{name:T.tolist(),'camera':camera_name,'mode':mode,'sample_count':len(samples)})
    write_json_new(files[2],report); return report


def record_workspace(out,cfg,input_fn=input,print_fn=print,backend_factory=RealNeroBackend):
    path=writable_path(out)
    if path.exists(): raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    robot=backend_factory(cfg,read_only=True); points=[]; window=StationarityWindow(max_age_s=cfg.feedback_timeout_s)
    try:
        robot.connect()
        while True:
            label=input_fn('Label (done to finish): ').strip()
            if label.lower()=='done': break
            if not label or any(p['label']==label for p in points): print_fn('Empty or duplicate label rejected'); continue
            # Observe continuously after the operator presses Enter, not just one snapshot.
            window=StationarityWindow(max_age_s=cfg.feedback_timeout_s); deadline=time.monotonic()+2.; state=None; stable=False
            while time.monotonic()<deadline:
                state=robot.state(); stable=window.observe(state)
                if stable: break
                time.sleep(.02)
            if not stable or state is None or state.tcp_pose_m_rad is None or state.flange_pose_m_rad is None:
                print_fn(f'{label}: rejected; stationary fresh feedback unavailable'); continue
            points.append({'label':label,'q_rad':list(state.q_rad),'flange_pose_m_rad':list(state.flange_pose_m_rad),
                           'tcp_pose_m_rad':list(state.tcp_pose_m_rad),'tcp_pose_source':state.tcp_pose_source,
                           'motion_status':state.motion_status,'host_mono_ns':state.host_mono_ns,'host_wall_ns':state.host_wall_ns})
            print_fn(f'{label}: recorded')
    finally:
        robot.close()
    if robot.tx_frames!=0: raise RuntimeError('read-only CAN transmit detected')
    if not points: raise ValueError('no stationary workspace points recorded')
    xyz=np.array([p['tcp_pose_m_rad'][:3] for p in points],dtype=float)
    summary={'min_m':xyz.min(axis=0).tolist(),'max_m':xyz.max(axis=0).tolist()}
    write_json_new(path,{'points':points,'xyz_bounds':summary,'tcp_note':'TCP derived from configured offset; verify calibration','tx_frames':robot.tx_frames,'blocked_tx_attempts':robot.blocked_tx_attempts})
    print_fn(f'xyz bounds (m): {summary}; saved: {path}')
    return summary
