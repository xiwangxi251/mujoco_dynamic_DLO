import argparse,dataclasses,json,time,sys
import numpy as np
from .config import load_config
from .safety import SafetyGovernor,EstopLatch,SafetyError
from .robot import MockNeroBackend,RealNeroBackend
from .cameras import TopD436Camera,create_wrist_camera,DualCameraRig
from pathlib import Path
STAGE2_RECEIPT_DIR=Path('C:/Users/27642/Desktop/mujoco/outputs/tmp/real_nero_stage2')

def doctor(c):
    import importlib.metadata as md, torch, pyrealsense2 as rs
    from .usb_can import scan_gs_usb_devices
    top=[{'serial':d.get_info(rs.camera_info.serial_number),'usb':d.get_info(rs.camera_info.usb_type_descriptor)} for d in rs.context().query_devices()]
    wrist=[d for d in top if d['serial']==c.wrist_serial]
    try:
        import pyorbbecsdk as ob
        ctx=ob.Context(); devices=ctx.query_devices()
        for i in range(devices.get_count()):
            d=devices.get_device_by_index(i); info=d.get_device_info(); wrist.append({'serial':info.get_serial_number(),'name':info.get_name()})
    except ImportError: pass
    can=scan_gs_usb_devices()
    def version(name):
        try: return md.version(name)
        except md.PackageNotFoundError: return None
    result={'config':'valid','read_only':c.read_only,'torch':torch.__version__,'cuda_available':torch.cuda.is_available(),'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,'sdk_versions':{n:version(n) for n in ('pyAgxArm','gs-usb','libusb-package','pyrealsense2','pyorbbecsdk')},'can_detected':can,'top':top,'wrist':wrist}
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
        print(json.dumps({'samples':count,'tx_frames':b.tx_frames,'blocked_tx_attempts':b.blocked_tx_attempts,'state':dataclasses.asdict(last),'note':'TCP calculated from flange and configured offset; calibration is not independently verified'},ensure_ascii=False))
    finally: b.close()

def monitor_cameras(c,seconds,allow):
    rig=DualCameraRig(TopD436Camera(c,allow),create_wrist_camera(c,allow)); pair=None; skews=[]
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
        camera=create_wrist_camera(c,allow); received=0; previous=None; gaps=0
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

def confirm_operator(description):
    print(description,flush=True)
    if not sys.stdin.isatty(): raise RuntimeError('interactive TTY confirmation required')
    if input('Type YES to continue: ') != 'YES': raise RuntimeError('operator did not confirm')

def stage2_mock(args,cfg):
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from .operations import execute_mock, execute_real, read_initial
    kwargs=dict(width=getattr(args,'width',.05),force=getattr(args,'force',1.),
                seconds=getattr(args,'seconds',2.),joint=getattr(args,'joint',1),delta=getattr(args,'delta',.02))
    if args.mock:
        with TemporaryDirectory(prefix='nero_mock_') as tmp:
            print(json.dumps(execute_mock(MockNeroBackend(),cfg,EstopLatch(Path(tmp)/'estop'),args.cmd,**kwargs)))
        return
    # No CLI flag can replace this check or supply confirmation.
    if not sys.stdin.isatty(): raise RuntimeError('interactive TTY confirmation required')
    import math, uuid
    from .trajectory import plan_jog
    backend=None; initial=None
    receipt={'operation':args.cmd,'start_state':None,'target':kwargs,'result':'started',
             'exception':None,'final_state':None,'max_tracking_error_rad':None,'tx_frames':0,
             'blocked_tx_attempts':0}
    try:
        preview=RealNeroBackend(cfg,read_only=True)
        try:
            preview.connect(); initial=read_initial(preview)
        finally: preview.close()
        receipt['start_state']=dataclasses.asdict(initial)
        details={'operation':args.cmd,'initial_state':receipt['start_state'],'target':kwargs,
                 'allow_singularity_joint_jog':getattr(args,'allow_singularity_joint_jog',False),
                 'claim_idle_ethernet':getattr(args,'claim_idle_ethernet',False)}
        if args.cmd=='jog-joint':
            points,duration=plan_jog(initial.q_rad,kwargs['joint'],kwargs['delta'])
            details.update(target_q_rad=points[-1],target_q_deg=[math.degrees(x) for x in points[-1]],duration_s=duration)
        if (args.cmd=='jog-joint' and initial.arm_status.split('(')[0]=='SINGULARITY_POINT'
            and details['allow_singularity_joint_jog'] and (kwargs['joint']!=1 or abs(kwargs['delta'])>.02)):
            raise RuntimeError('singularity exception permits only a J1 jog of at most 0.02 rad')
        receipt['target']=details
        confirm_operator(json.dumps(details,ensure_ascii=False))
        backend=RealNeroBackend(cfg,read_only=False); latch=EstopLatch(cfg.estop_file)
        result=execute_real(backend,cfg,latch,args.cmd,initial,allow_singularity_joint_jog=getattr(args,'allow_singularity_joint_jog',False),claim_idle_ethernet=getattr(args,'claim_idle_ethernet',False),**kwargs)
        receipt.update(result); receipt['result']='completed'; print(json.dumps(result,ensure_ascii=False))
    except BaseException as exc:
        receipt['result']='error'; receipt['exception']=f'{type(exc).__name__}: {exc}'
        receipt['exception_notes']=getattr(exc,'__notes__',[])
        raise
    finally:
        if backend is not None:
            receipt['tx_frames']=backend.tx_frames; receipt['blocked_tx_attempts']=backend.blocked_tx_attempts
            if receipt['max_tracking_error_rad'] is None and args.cmd in ('hold-verify','jog-joint'):
                receipt['max_tracking_error_rad']=backend._operation_max_error
            if receipt['final_state'] is None and backend._last_state is not None:
                receipt['final_state']=dataclasses.asdict(backend._last_state)
        STAGE2_RECEIPT_DIR.mkdir(parents=True,exist_ok=True)
        path=STAGE2_RECEIPT_DIR/(time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex+'.json')
        path.write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
        print(f'receipt: {path}',flush=True)

def estop_reset(cfg):
    latch=EstopLatch(cfg.estop_file)
    confirm_operator(f'Reset soft estop latch at {latch.path}; current={latch.latched}')
    latch.reset(); print(json.dumps({'estop_latched':latch.latched}))

def main():
    parser=argparse.ArgumentParser(); sub=parser.add_subparsers(dest='cmd',required=True)
    sub.add_parser('doctor'); sub.add_parser('dry-run')
    r=sub.add_parser('monitor-robot'); r.add_argument('--seconds',type=float,default=3)
    c=sub.add_parser('monitor-cameras'); c.add_argument('--seconds',type=float,default=3); c.add_argument('--allow-usb2-fallback',action='store_true')
    g=sub.add_parser('test-gripper'); g.add_argument('--width',type=float,default=.05); g.add_argument('--force',type=float,default=1.); g.add_argument('--mock',action='store_true'); g.add_argument('--claim-idle-ethernet',action='store_true')
    h=sub.add_parser('hold-verify'); h.add_argument('--seconds',type=float,default=2.); h.add_argument('--mock',action='store_true'); h.add_argument('--allow-singularity-joint-jog',action='store_true'); h.add_argument('--claim-idle-ethernet',action='store_true')
    j=sub.add_parser('jog-joint'); j.add_argument('--joint',type=int,required=True); j.add_argument('--delta',type=float,required=True); j.add_argument('--mock',action='store_true'); j.add_argument('--allow-singularity-joint-jog',action='store_true'); j.add_argument('--claim-idle-ethernet',action='store_true')
    sub.add_parser('estop-status'); sub.add_parser('estop-reset')
    capture=sub.add_parser('calib-capture'); capture.add_argument('--camera',choices=('top','wrist'),required=True); capture.add_argument('--session',required=True); capture.add_argument('--board-spec'); capture.add_argument('--min-corners',type=int,default=12)
    solve=sub.add_parser('calib-solve'); solve.add_argument('--camera',choices=('top','wrist'),required=True); solve.add_argument('--session',required=True); solve.add_argument('--board-spec'); solve.add_argument('--out')
    workspace=sub.add_parser('record-workspace'); workspace.add_argument('--out',required=True)
    preview=sub.add_parser('preview-grasp'); preview.add_argument('--out',required=True)
    run_grasp=sub.add_parser('run-static-grasp'); run_grasp.add_argument('--plan',required=True); run_grasp.add_argument('--hover-only',action='store_true'); run_grasp.add_argument('--claim-idle-ethernet',action='store_true')
    ready=sub.add_parser('go-ready'); ready.add_argument('--open-gripper',action='store_true'); ready.add_argument('--claim-idle-ethernet',action='store_true')
    track=sub.add_parser('track-preview'); track.add_argument('--out',required=True); track.add_argument('--duration',type=float,default=10.)
    dynamic=sub.add_parser('run-dynamic-grasp'); dynamic.add_argument('--out',required=True); dynamic.add_argument('--track-only',action='store_true'); dynamic.add_argument('--duration',type=float,default=20.)
    wave=sub.add_parser('driver-wave'); wave.add_argument('--serial',default=None); wave.add_argument('--mode',choices=('j1','j1_j4','push_sweep','multi_freq'),default='j1'); wave.add_argument('--amp-deg',type=float,default=15.0); wave.add_argument('--j4-amp-deg',type=float,default=8.0); wave.add_argument('--freq',type=float,default=0.35); wave.add_argument('--duration',type=float,default=20.0); wave.add_argument('--min-z',type=float,default=0.05); wave.add_argument('--close-gripper',action='store_true'); wave.add_argument('--release-on-exit',action='store_true'); wave.add_argument('--out',default=None); wave.add_argument('--mock',action='store_true')
    export=sub.add_parser('export-dp-dataset'); export.add_argument('run_dirs',nargs='+'); export.add_argument('--out',required=True); export.add_argument('--target-hz',type=float,default=25.)
    args=parser.parse_args()
    if args.cmd=='export-dp-dataset':
        from .demo_export import export_real_demos_to_dp
        return print(json.dumps(export_real_demos_to_dp(args.run_dirs,args.out,target_hz=args.target_hz),ensure_ascii=False))
    cfg=load_config()
    if getattr(args,'seconds',1)<=0: parser.error('seconds must be positive')
    if args.cmd=='preview-grasp':
        from .static_grasp import preview_grasp
        return preview_grasp(cfg,args.out)
    if args.cmd=='run-static-grasp':
        from .static_grasp import run_static_grasp
        return run_static_grasp(cfg,args.plan,hover_only=args.hover_only,claim_idle_ethernet=args.claim_idle_ethernet)
    if args.cmd=='go-ready':
        from .static_grasp import go_ready
        return go_ready(cfg,open_gripper=args.open_gripper,claim_idle_ethernet=args.claim_idle_ethernet)
    if args.cmd=='track-preview':
        from .dynamic_grasp import track_preview
        return print(json.dumps(track_preview(cfg,args.out,duration_s=args.duration),ensure_ascii=False))
    if args.cmd=='run-dynamic-grasp':
        from .dynamic_grasp import run_dynamic_grasp
        return run_dynamic_grasp(cfg,args.out,track_only=args.track_only,duration_s=args.duration)
    if args.cmd=='driver-wave':
        from .driver_arm import DriverWaveConfig, run_driver_wave
        wave_cfg=DriverWaveConfig(can_serial=args.serial,mode=args.mode,amp_deg=args.amp_deg,j4_amp_deg=args.j4_amp_deg,freq_hz=args.freq,duration_s=args.duration,min_z_m=args.min_z,close_gripper=args.close_gripper,release_on_exit=args.release_on_exit)
        return print(json.dumps(run_driver_wave(cfg,args.out,wave_cfg=wave_cfg,mock=args.mock),ensure_ascii=False))
    if args.cmd in ('calib-capture','calib-solve','record-workspace'):
        from . import calib_capture
        if args.cmd=='calib-capture': return calib_capture.capture(args.camera,args.session,cfg,args.board_spec,args.min_corners)
        if args.cmd=='record-workspace': return calib_capture.record_workspace(args.out,cfg)
        import uuid
        out=args.out or (calib_capture.TEMP_ROOT/('solve_'+args.camera+'_'+uuid.uuid4().hex))
        return print(json.dumps(calib_capture.solve(args.camera,args.session,out,args.board_spec),ensure_ascii=False))
    if args.cmd in ('test-gripper','hold-verify','jog-joint'): return stage2_mock(args,cfg)
    if args.cmd=='estop-status': return print(json.dumps({'estop_latched':EstopLatch(cfg.estop_file).latched,'path':cfg.estop_file}))
    if args.cmd=='estop-reset': return estop_reset(cfg)
    {'doctor':lambda:doctor(cfg),'dry-run':lambda:dry_run(cfg),'monitor-robot':lambda:monitor_robot(cfg,args.seconds),'monitor-cameras':lambda:monitor_cameras(cfg,args.seconds,args.allow_usb2_fallback)}[args.cmd]()
if __name__=='__main__': main()
