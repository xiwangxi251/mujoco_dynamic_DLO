import cv2
import numpy as np
import pytest

from panda_cable_grasp.real_nero.perception_static import detect_cable, PerceptionError


def test_hint_selects_nearest_green_component_not_largest():
    bgr=np.zeros((100,160,3),np.uint8)
    cv2.line(bgr,(10,50),(40,50),(0,255,0),7)
    cv2.line(bgr,(85,50),(150,50),(0,255,0),9)
    cv2.rectangle(bgr,(1,1),(3,3),(0,255,0),-1)
    depth=np.full((100,160),1000,np.float32)
    intr={'width':160,'height':100,'fx':400,'fy':400,'cx':80,'cy':50,'model':'none'}
    transform=np.eye(4); transform[:3,3]=[-.3,.2,-.98]
    args=(bgr,depth,intr,transform,[-1,-1,0],[1,1,.45])
    largest=detect_cable(*args)
    tracked=detect_cable(*args,hint_xy=[-.43,.2])
    assert largest['segmentation']==tracked['segmentation']=='green'
    assert largest['pixel_xy'][0]>85 and tracked['pixel_xy'][0]<40
    assert tracked['point_count']<largest['point_count'] and tracked['mask'][50,20]>0
    assert tracked['mask'][50,110]==0
    assert detect_cable(*args,hint_xy=None)['pixel_xy']==largest['pixel_xy']
    with pytest.raises(PerceptionError,match='hint'): detect_cable(*args,hint_xy=[float('nan'),0.])


def test_single_component_uses_same_center_for_different_hints():
    bgr=np.zeros((100,160,3),np.uint8)
    cv2.line(bgr,(10,50),(150,50),(0,255,0),9)
    bgr[:, :85]=0
    depth=np.full((100,160),1000,np.float32)
    intr={'width':160,'height':100,'fx':400,'fy':400,'cx':80,'cy':50,'model':'none'}
    transform=np.eye(4); transform[:3,3]=[-.3,.2,-.98]
    args=(bgr,depth,intr,transform,[-1,-1,0],[1,1,.45])
    center=detect_cable(*args)
    for hint in ([-.3,.2],[-.15,.2],[-.5,.2]):
        tracked=detect_cable(*args,hint_xy=hint)
        assert tracked['pixel_xy']==center['pixel_xy']
        assert tracked['point_xyz_m']==pytest.approx(center['point_xyz_m'])
        assert abs(np.sin(tracked['tangent_yaw']))<.15
    from panda_cable_grasp.real_nero.config import load_config
    from panda_cable_grasp.real_nero.tracker_dynamic import DynamicCableTracker
    tracker=DynamicCableTracker(load_config(),camera=object())
    for i in range(20):
        hint=tracker._tracking_hint(i*.033)
        state=tracker.update(detect_cable(*args,hint_xy=hint),i*.033)
        assert state['filt_xy']==pytest.approx(center['point_xyz_m'][:2])
        assert state['vel_xy']==pytest.approx([0.,0.])
