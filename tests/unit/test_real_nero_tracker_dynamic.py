import pytest
import numpy as np
from types import SimpleNamespace

from panda_cable_grasp.real_nero.config import load_config
from panda_cable_grasp.real_nero.tracker_dynamic import DynamicCableTracker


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
