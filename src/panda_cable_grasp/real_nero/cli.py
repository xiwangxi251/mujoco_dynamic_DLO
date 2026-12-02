import argparse,dataclasses,json,time,sys
import numpy as np
from .config import load_config
from .safety import SafetyGovernor,EstopLatch,SafetyError
from .robot import MockNeroBackend,RealNeroBackend
from .cameras import TopD436Camera,WristDaBaiCamera,DualCameraRig

def doctor(c):
    import importlib.metadata as md, torch, pyrealsense2 as rs, pyorbbecsdk as ob
    from .usb_can import scan_gs_usb_devices
    top=[{'serial':d.get_info(rs.camera_info.serial_number),'usb':d.get_info(rs.camera_info.usb_type_descriptor)} for d in rs.context().query_devices()]
    ctx=ob.Context(); devices=ctx.query_devices(); wrist=[]
    for i in range(devices.get_count()):
        d=devices.get_device_by_index(i); info=d.get_device_info(); wrist.append({'serial':info.get_serial_number(),'name':info.get_name()})
    can=scan_gs_usb_devices()
    result={'config':'valid','read_only':c.read_only,'torch':torch.__version__,'cuda_available':torch.cuda.is_available(),'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,'sdk_versions':{n:md.version(n) for n in ('pyAgxArm','gs-usb','libusb-package','pyrealsense2','pyorbbecsdk')},'can_detected':can,'top':top,'wrist':wrist}
    print(json.dumps(result,default=str,ensure_ascii=False));
    if not any(x['serial']==c.top_serial for x in top) or not any(x['serial']==c.wrist_serial for x in wrist) or not can: raise RuntimeError('hardware missing')

def dry_run(c):
    from tempfile import TemporaryDirectory
    from pathlib import Path
    with TemporaryDirectory() as td:
        mock=MockNeroBackend(); state=mock.state(); latch=EstopLatch(Path(td)/'latch'); gov=SafetyGovernor(c,latch)
        try: gov.check(state,read_only=True)
        except SafetyError: pass
        else: raise RuntimeError('read-only did not block')
        simulated=dataclasses.replace(c,read_only=False,tcp_reviewed=True,workspace_reviewed=True,joint_limits_reviewed=True,stopping_test_passed=True,calibration_reviewed=True)
        gov=SafetyGovernor(simulated,latch); target=list(state.q_rad); target[0]=.001
        gov.workspace(state.tcp_pose_m_rad); gov.joint_step(state,target,.1,[0.]*7,read_only=False); gov.gripper(state,.07,1.,read_only=False); gov.tracking(state.q_rad,target)
        print(json.dumps({'backend':'mock','read_only_blocked':True,'offline_checks':'passed','target_rad':target}))

def monitor_robot(c,seconds):
    b=RealNeroBackend(c)
    try:
        b.connect(); end=time.monotonic()+seconds; count=0; last=None
        while time.monotonic()<end:
            s=b.state()
            if s: last=s; count+=1
            time.sleep(.05)
        if not last: raise RuntimeError('no robot feedback')
        if b.tx_frames!=0: raise RuntimeError('TX observed')
        print(json.dumps({'samples':count,'tx_frames':b.tx_frames,'blocked_tx_attempts':b.blocked_tx_attempts,'state':dataclasses.asdict(last),'note':'TCP unavailable: reported pose is flange; offset not applied'},ensure_ascii=False))
    finally: b.close()

def monitor_cameras(c,seconds,allow):
    rig=DualCameraRig(TopD436Camera(c,allow),WristDaBaiCamera(c)); pair=None; skews=[]
    try:
        rig.start(); end=time.monotonic()+seconds
        while time.monotonic()<end:
            p=rig.get_synced_pair(150)
            if p: pair=p; skews.append(abs(p[0].host_mono_ns-p[1].host_mono_ns)/1e6)
            time.sleep(.02)
        stats=rig.stats()
        if not pair or any(x['timeout'] or x['error'] or x['frames']<2 for x in stats.values()): raise RuntimeError(f'camera failure: {stats}')
        result={}
        for name,f in zip(('top','wrist'),pair):
            a=f.depth_mm[230:250,310:330]; valid=a[np.isfinite(a)&(a>0)]
            result[name]={**stats[name],'color_shape':list(f.bgr.shape),'depth_shape':list(f.depth_mm.shape),'usb':f.usb_type,'degraded_mode':f.degraded_mode,'center_depth_m':float(np.median(valid)/1000) if valid.size else None,'device_ts_ms':f.device_ts_ms,'depth_device_ts_ms':f.depth_device_ts_ms}
        result['skew_ms']={'latest':abs(pair[0].host_mono_ns-pair[1].host_mono_ns)/1e6,'mean_observed':float(np.mean(skews)),'max_observed':max(skews)}
        print(json.dumps(result,ensure_ascii=False))
    finally: rig.close()
    reconnect=[]
    for cycle in range(2):
        camera=WristDaBaiCamera(c); received=0; previous=None; gaps=0
        try:
            camera.start(); deadline=time.monotonic()+10
            while received<15 and time.monotonic()<deadline:
                frame=camera.read()
                if frame is None or frame.frame_seq==previous: continue
                if previous is not None and frame.frame_seq>previous+1: gaps+=frame.frame_seq-previous-1
                previous=frame.frame_seq; received+=1
            if received<15: raise RuntimeError(f'DC1 reconnect cycle {cycle+1}: only {received} frames')
        finally:
            camera.close()
        reconnect.append({'cycle':cycle+1,'frames':received,'seq_gaps':gaps,'stop_returned':True})
    print(json.dumps({'dc1_reconnect':reconnect},ensure_ascii=False))

def main():
    parser=argparse.ArgumentParser(); sub=parser.add_subparsers(dest='cmd',required=True)
    sub.add_parser('doctor'); sub.add_parser('dry-run')
    r=sub.add_parser('monitor-robot'); r.add_argument('--seconds',type=float,default=3)
    c=sub.add_parser('monitor-cameras'); c.add_argument('--seconds',type=float,default=3); c.add_argument('--allow-usb2-fallback',action='store_true')
    args=parser.parse_args(); cfg=load_config()
    if getattr(args,'seconds',1)<=0: parser.error('seconds must be positive')
    {'doctor':lambda:doctor(cfg),'dry-run':lambda:dry_run(cfg),'monitor-robot':lambda:monitor_robot(cfg,args.seconds),'monitor-cameras':lambda:monitor_cameras(cfg,args.seconds,args.allow_usb2_fallback)}[args.cmd]()
if __name__=='__main__': main()
