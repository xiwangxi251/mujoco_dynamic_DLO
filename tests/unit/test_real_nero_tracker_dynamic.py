import pytest
import numpy as np
from types import SimpleNamespace

from panda_cable_grasp.real_nero.config import load_config
from panda_cable_grasp.real_nero.tracker_dynamic import DynamicCableTracker


def test_wrist_recording_flushes_every_frame_and_decodes(tmp_path):
    import cv2
    import threading
    class Camera:
        def __init__(self): self.n=0
        def start(self): pass
        def read(self):
            if self.n==8: tracker._stop.set(); return None
            self.n+=1
            return SimpleNamespace(bgr=np.full((48,64,3),self.n*10,np.uint8),host_mono_ns=self.n*33_333_333)
        def close(self): pass
    path=tmp_path/'wrist_rgb.mp4'
    tracker=DynamicCableTracker(load_config(),camera=object(),wrist_camera=Camera(),use_wrist_fusion=True,wrist_video_path=path)
    tracker._wrist_thread=threading.Thread(target=tracker._run_wrist); tracker._wrist_thread.start()
    tracker._wrist_thread.join(timeout=5); tracker.stop()
    assert tracker.wrist_error is None and tracker.video_stats()['wrist_video_frames']==8
    assert tracker.video_stats()['wrist_video_actual_fps']==pytest.approx(30.,rel=.001)
    capture=cv2.VideoCapture(str(path)); count=0
    while True:
        ok,frame=capture.read()
        if not ok: break
        count+=1
    capture.release(); assert count==8


def test_wrist_recording_uses_only_fresh_detected_overlay(monkeypatch,tmp_path):
    from panda_cable_grasp.real_nero import tracker_dynamic as td
    frames=[]; mask=np.zeros((60,80),np.uint8); mask[15:35,10:30]=255
    stamp=1_000_000_000
    class Writer:
        def __init__(self,path): pass
        def write(self,image,t): frames.append(image.copy())
        def close(self): pass
    class Camera:
        def __init__(self): self.n=0
        def start(self): pass
        def read(self):
            timestamps=[stamp,stamp+150_000_000,stamp+150_000_001,stamp+160_000_000]
            if self.n==len(timestamps): tracker._stop.set(); return None
            if self.n==0: tracker._cache_wrist_overlay({'mask':mask,'pixel_xy':(20,25)},stamp)
            if self.n==3: tracker._cache_wrist_overlay(None,timestamps[self.n])
            result=SimpleNamespace(bgr=np.zeros((60,80,3),np.uint8),host_mono_ns=timestamps[self.n])
            self.n+=1; return result
        def close(self): pass
    monkeypatch.setattr(td,'_AsyncVideoWriter',Writer)
    tracker=DynamicCableTracker(load_config(),camera=object(),wrist_camera=Camera(),use_wrist_fusion=True,
                                wrist_video_path=tmp_path/'wrist.mp4')
    tracker._run_wrist()
    assert tracker.wrist_error is None and len(frames)==4
    assert all(np.array_equal(image[25,20],[0,0,255]) for image in frames[:2])
    assert all(np.any(np.all(image==[0,225,255],axis=2)) for image in frames[:2])
    assert not frames[2].any() and not frames[3].any()
    assert not frames[0][30,40].any()


def test_top_overlay_draws_wrist_marker_and_alignment(monkeypatch):
    import cv2
    from panda_cable_grasp.real_nero import tracker_dynamic as td
    texts=[]; circles=[]
    monkeypatch.setattr(td,'_project_base_point',lambda point,*args:(100,80))
    monkeypatch.setattr(cv2,'putText',lambda image,text,*args,**kwargs:texts.append(text))
    monkeypatch.setattr(cv2,'circle',lambda image,center,*args,**kwargs:circles.append(center))
    tracker=DynamicCableTracker(load_config(),camera=object())
    frame=SimpleNamespace(bgr=np.zeros((120,240,3),np.uint8),intrinsics={})
    tracker._render(frame,None,{'top_raw_xy':[-.3,.2],'wrist_raw_xy':[-.297,.204],
                                'detection_source':'fused'},30.)
    assert (100,80) in circles
    assert texts==[]


def test_wrist_pose_transform_freshness_and_fusion():
    import time
    from scipy.spatial.transform import Rotation
    cfg=load_config(); tracker=DynamicCableTracker(cfg,camera=object(),use_wrist_fusion=True)
    stamp=time.perf_counter_ns(); flange=[.1,.2,.3,.1,.2,.3]
    tracker.update_robot_pose(flange,[.1,.2,.07],stamp)
    actual,tcp=tracker._wrist_transform(stamp,stamp)
    expected=np.eye(4); expected[:3,:3]=Rotation.from_euler('xyz',flange[3:]).as_matrix(); expected[:3,3]=flange[:3]
    assert actual==pytest.approx(expected@np.asarray(cfg.T_flange_wrist))
    assert tcp==pytest.approx([.1,.2,.07])
    assert tracker._wrist_transform(stamp,stamp+150_000_001)==(None,None)
    fused=detection(-.31); fused.update(detection_source='union',top_raw_xy=[-.32,.22],wrist_raw_xy=[-.31,.22])
    snapshot=tracker.update(fused,1.03)
    assert snapshot['detection_source']=='union' and snapshot['top_wrist_diff_mm']==pytest.approx(10.)


@pytest.mark.parametrize('green',[False,True])
@pytest.mark.parametrize('fusion',[False,True])
def test_default_tracker_extracts_each_green_view_once(monkeypatch,green,fusion):
    import dataclasses
    import time
    import cv2
    from panda_cable_grasp.real_nero import tracker_dynamic as td
    transform=np.eye(4); transform[:3,3]=[-.3,.2,-.98]
    cfg=dataclasses.replace(load_config(),T_base_cam=transform.tolist())
    bgr=np.full((120,160,3),180,np.uint8)
    if green: cv2.line(bgr,(40,60),(120,60),(0,255,0),10)
    intr={'width':160,'height':120,'fx':600.,'fy':600.,'cx':80.,'cy':60.,'model':'none'}
    stamp=time.perf_counter_ns()
    frame=SimpleNamespace(bgr=bgr,depth_mm=np.full((120,160),1000.,np.float32),intrinsics=intr,host_mono_ns=stamp)
    class Camera:
        def __init__(self): self.count=0
        def start(self): pass
        def read(self):
            self.count+=1
            if self.count==1: return frame
            tracker._stop.set(); return None
        def close(self): pass
    def forbidden(*args,**kwargs): pytest.fail('default tracker must not call foreground or detect_cable')
    monkeypatch.setattr(td,'detect_cable',forbidden)
    original=td.extract_green_table_points; calls=[]
    def extract(*args,**kwargs): calls.append((kwargs['max_points'],kwargs['stride'])); return original(*args,**kwargs)
    monkeypatch.setattr(td,'extract_green_table_points',extract)
    snapshots=[]; wrist=[]
    tracker=DynamicCableTracker(cfg,camera=Camera(),detector=forbidden,use_wrist_fusion=fusion,wrist_camera=object(),
                                frame_callback=lambda jpg,snap:snapshots.append(snap),wrist_frame_callback=wrist.append)
    tracker._wrist_frame=frame
    tracker._wrist_transform=lambda *args:(transform,None)
    tracker._render=lambda frame,result,snap,fps:frame.bgr
    tracker._run()
    assert tracker.error is None and len(snapshots)==1
    assert calls==([(12000,1),(220000,2)] if fusion else [(12000,1)])
    assert snapshots[0]['detected'] is green
    if green: assert snapshots[0]['detection_source']==('union' if fusion else 'top')
    if fusion:
        assert wrist
        assert (tracker._wrist_overlay is not None) is green
        if green: assert tracker._wrist_overlay['timestamp_ns']==stamp


@pytest.mark.parametrize('green',[False,True])
def test_dual_green_detection_offline_frame_budget(green):
    import dataclasses
    import time
    import cv2
    transform=np.eye(4); transform[:3,3]=[-.3,.2,-.98]
    cfg=dataclasses.replace(load_config(),T_base_cam=transform.tolist())
    image=np.full((480,640,3),180,np.uint8)
    if green: cv2.line(image,(200,240),(440,240),(0,255,0),8)
    intr={'width':640,'height':480,'fx':1000.,'fy':1000.,'cx':320.,'cy':240.,
          'model':'inverse_brown_conrady','coeffs':[.03,-.02,.001,-.002,.005]}
    frame=SimpleNamespace(bgr=image,depth_mm=np.full((480,640),1000.,np.float32),intrinsics=intr,host_mono_ns=0)
    tracker=DynamicCableTracker(cfg,camera=object(),use_wrist_fusion=True,wrist_camera=object())
    tracker._wrist_frame=frame; tracker._wrist_transform=lambda *args:(transform,None)
    def measure():
        frame.host_mono_ns=time.perf_counter_ns()
        return tracker._detect_green_views(frame,None)[0]
    for _ in range(3): measure()
    elapsed=[]
    for _ in range(15):
        start=time.perf_counter(); result=measure(); elapsed.append(time.perf_counter()-start)
        assert (result is not None) is green
    assert np.median(elapsed)<.010


def test_wrist_large_segmentation_and_top_loss_are_used(monkeypatch):
    import time
    from panda_cable_grasp.real_nero.perception_static import PerceptionError
    from panda_cable_grasp.real_nero import tracker_dynamic as td
    stamp=time.perf_counter_ns(); frames=[]; snapshots=[]
    def frame(value): return SimpleNamespace(bgr=np.full((8,8,3),value,np.uint8),depth_mm=np.ones((8,8)),intrinsics={},host_mono_ns=stamp)
    class Camera:
        def start(self): pass
        def read(self):
            if frames: tracker._stop.set(); return None
            frames.append(1); return frame(1)
        def close(self): pass
    def detector(image,*args,**kwargs):
        if image[0,0,0]==1: raise PerceptionError('top occluded')
        result=detection(-.31); result.update(point_count=50000,mask=np.ones((8,8),np.uint8)); return result
    def extract(image,*args,max_points=None,**kwargs):
        if image[0,0,0]==1: return np.empty((0,3)),np.zeros((8,8),np.uint8),None
        assert max_points==220000
        x,y=np.meshgrid(np.arange(-.32,-.30,.002),np.arange(.21,.23,.002))
        pts=np.repeat(np.column_stack((x.ravel(),y.ravel(),np.full(x.size,.006))),500,axis=0)
        return pts,np.ones((8,8),np.uint8),[-.31,.22]
    monkeypatch.setattr(td,'extract_green_table_points',extract)
    tracker=DynamicCableTracker(load_config(),camera=Camera(),wrist_camera=object(),use_wrist_fusion=True,detector=detector,frame_callback=lambda jpg,snap:snapshots.append(snap))
    tracker._wrist_frame=frame(2); tracker.update_robot_pose([0]*6,[0,0,.04],stamp)
    tracker._render=lambda frame,result,snap,fps:frame.bgr
    tracker._run()
    assert tracker.error is None
    assert snapshots[0]['detection_source']=='wrist' and snapshots[0]['point_count']>5
    assert tracker._wrist_overlay['timestamp_ns']==stamp
    assert tracker._wrist_overlay['pixel_xy']==tuple(detection(-.31)['pixel_xy'])


def test_wrist_config_validation_and_legacy_yaml(tmp_path):
    import dataclasses
    import yaml
    cfg=load_config()
    assert cfg.wrist_calibration_reviewed and cfg.wrist_calibration_date=='2026-12-09'
    broken=np.eye(4); broken[0,0]=-1
    with pytest.raises(ValueError,match='T_flange_wrist'): dataclasses.replace(cfg,T_flange_wrist=broken.tolist())
    data=dataclasses.asdict(cfg); data.pop('T_flange_wrist'); data.pop('wrist_calibration_date')
    path=tmp_path/'old.yaml'; path.write_text(yaml.safe_dump(data),encoding='utf-8')
    legacy=load_config(path)
    assert legacy.T_flange_wrist is None and legacy.wrist_calibration_date==''


def detection(x):
    return {'point_xyz_m':[x,.22,.006], 'grasp_yaw':0., 'pixel_xy':[30,40],
            'point_count':100,'segmentation':'green'}


def test_default_filter_and_fast_motion_survives_one_lost_frame():
    tracker=DynamicCableTracker(load_config(),camera=object(),velocity_alpha=1.)
    tracker.update(detection(-.40),0.)
    moved=tracker.update(detection(-.38),.1)
    assert moved['filt_xy'][0]==pytest.approx(-.387)
    assert moved['vel_xy'][0]==pytest.approx(.13)
    tracker.update(None,.2)
    resumed=tracker.update(detection(-.34),.3)
    assert not resumed['target_changed'] and resumed['vel_xy'][0]>0
    jumped=tracker.update(detection(-.279),.4)
    assert jumped['occlusion_extrapolated'] and not jumped['target_changed']


def test_explicit_filter_and_discontinuous_time_remain_supported():
    tracker=DynamicCableTracker(load_config(),camera=object(),alpha=1.,velocity_alpha=1.)
    tracker.update(detection(-.4),0.)
    state=tracker.update(detection(-.365),.1)
    assert state['filt_xy'][0]==pytest.approx(-.365) and state['vel_xy'][0]==pytest.approx(.35)
    resumed=tracker.update(detection(-.355),.7)
    assert resumed['vel_xy']==[0.,0.]


def test_single_65mm_jump_is_suppressed():
    tracker=DynamicCableTracker(load_config(),camera=object(),alpha=1.,velocity_alpha=1.)
    tracker.update(detection(-.40),0.)
    state=tracker.update(detection(-.335),.033)
    assert state['occlusion_extrapolated'] and not state['target_changed']
    assert state['filt_xy'][0]==pytest.approx(-.40)
    assert state['raw_xy'][0]==pytest.approx(-.335)
    for i in range(7):
        state=tracker.update(detection(-.335),.066+.033*i)
        assert state['occlusion_extrapolated']
    state=tracker.update(detection(-.335),.297)
    assert state['target_changed'] and not state['occlusion_extrapolated']
    assert state['filt_xy'][0]==pytest.approx(-.335) and state['vel_xy']==[0.,0.]


@pytest.mark.parametrize('outlier_frames',[1,3,5])
def test_short_occlusion_extrapolates_without_target_jump(outlier_frames):
    tracker=DynamicCableTracker(load_config(),camera=object(),alpha=1.,velocity_alpha=1.)
    tracker.update(detection(-.4),0.)
    tracker.update(detection(-.39),.1)
    for i in range(outlier_frames):
        state=tracker.update(detection(-.23),.2+i*.03)
        assert state['occlusion_extrapolated'] and not state['in_annulus'] and not state['target_changed']
        assert state['raw_xy'][0]==pytest.approx(-.23)
        assert state['filt_xy'][0]<-.34
    expected=tracker._tracking_hint(.2+outlier_frames*.03)
    recovered=tracker.update(detection(float(expected[0])),.2+outlier_frames*.03)
    assert not recovered['occlusion_extrapolated'] and not recovered['target_changed']
    assert recovered['filt_xy'][0]==pytest.approx(expected[0])


def test_persistent_consistent_jump_requires_nine_frames():
    tracker=DynamicCableTracker(load_config(),camera=object(),alpha=1.,velocity_alpha=1.)
    tracker.update(detection(-.4),0.)
    for i in range(8):
        state=tracker.update(detection(-.25),.03*(i+1))
        assert state['occlusion_extrapolated'] and state['filt_xy'][0]==pytest.approx(-.4)
    state=tracker.update(detection(-.25),.27)
    assert state['target_changed'] and not state['occlusion_extrapolated']
    assert state['filt_xy'][0]==pytest.approx(-.25) and state['vel_xy']==[0.,0.]


def test_occlusion_prediction_is_capped_at_last_real_position():
    tracker=DynamicCableTracker(load_config(),camera=object(),alpha=1.,velocity_alpha=1.,lead_time_s=.2)
    tracker.update(detection(-.40),0.)
    observed=tracker.update(detection(-.35),.1)
    assert observed['vel_xy'][0]==pytest.approx(.5)
    assert tracker._tracking_hint(.3)==pytest.approx(observed['filt_xy'])
    origin=np.asarray(observed['raw_xy'])
    for i in range(8):
        state=tracker.update(detection(-.60),.2+i*.1)
        assert state['occlusion_extrapolated']
        assert np.linalg.norm(np.asarray(state['filt_xy'])-origin)<=.04+1e-12
        assert np.linalg.norm(np.asarray(state['pred_xy'])-origin)<=.04+1e-12


@pytest.mark.parametrize('supports_hint',[False,True])
def test_camera_loop_supports_old_and_hint_aware_detectors(supports_hint):
    calls=[]
    def old_detector(*args):
        calls.append(None); return detection(-.31)
    def new_detector(*args,hint_xy=None):
        calls.append(None if hint_xy is None else np.asarray(hint_xy).copy()); return detection(-.31)
    class Camera:
        def start(self): self.n=0
        def read(self):
            self.n+=1
            if self.n>2: tracker._stop.set(); return None
            return SimpleNamespace(bgr=np.zeros((8,8,3),np.uint8),depth_mm=np.ones((8,8)),intrinsics={},host_mono_ns=self.n*100_000_000)
        def close(self): pass
    tracker=DynamicCableTracker(load_config(),camera=Camera(),detector=new_detector if supports_hint else old_detector)
    tracker._render=lambda frame,result,snap,fps:frame.bgr
    tracker._run()
    assert tracker.error is None and len(calls)==2
    if supports_hint: assert calls[0] is None and calls[1]==pytest.approx([-.31,.22])
    else: assert calls==[None,None]
