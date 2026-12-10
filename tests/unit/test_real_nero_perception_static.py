import cv2
import numpy as np


def test_cached_camera_rays_match_formula_and_are_faster():
    import time
    from panda_cable_grasp.real_nero.perception_static import _camera_rays, _camera_rays_formula
    intr={'width':640,'height':480,'fx':430.,'fy':432.,'cx':320.,'cy':240.,
          'model':'inverse_brown_conrady','coeffs':[.03,-.02,.001,-.002,.005]}
    rng=np.random.default_rng(7); xs=rng.integers(0,640,60000); ys=rng.integers(0,480,60000)
    actual=_camera_rays(xs,ys,intr); expected=_camera_rays_formula(xs,ys,intr)
    assert np.max(np.abs(actual-expected))<1e-4
    start=time.perf_counter(); _camera_rays(xs,ys,intr); fast=time.perf_counter()-start
    start=time.perf_counter(); _camera_rays_formula(xs,ys,intr); slow=time.perf_counter()-start
    assert fast<slow
    assert np.allclose(_camera_rays(xs[:5]+.3,ys[:5]+.2,intr),_camera_rays_formula(xs[:5]+.3,ys[:5]+.2,intr))


def test_stride_two_green_points_preserve_table_geometry():
    from panda_cable_grasp.real_nero.perception_static import extract_green_table_points
    image=np.zeros((80,100,3),np.uint8); cv2.rectangle(image,(20,25),(80,55),(0,255,0),-1)
    depth=np.full((80,100),1000.,np.float32)
    intr={'width':100,'height':80,'fx':400.,'fy':400.,'cx':50.,'cy':40.,'model':'none'}
    transform=np.eye(4); transform[:3,3]=[-.3,.2,-.98]
    args=(image,depth,intr,transform,[-1,-1,0],[1,1,.45])
    full,_,a=extract_green_table_points(*args); sampled,mask,b=extract_green_table_points(*args,stride=2)
    assert len(full)>len(sampled)>100 and np.allclose(sampled[:,2],.006)
    assert np.allclose(a,b,atol=.004) and np.all(mask[1::2]==0) and np.all(mask[:,1::2]==0)
    assert set(map(tuple,np.round(sampled,6))) <= set(map(tuple,np.round(full,6)))


def test_union_grid_removes_view_pixel_density_bias():
    from panda_cable_grasp.real_nero.perception_static import detect_cable_from_views
    lo=[-.5,.1,-.01]; hi=[-.1,.4,.4]
    def points(a,b):
        x,y=np.meshgrid(np.arange(a,b,.002),np.arange(.19,.21,.002))
        return np.column_stack((x.ravel(),y.ravel(),np.full(x.size,.006)))
    top=np.vstack((points(-.4,-.34),points(-.26,-.2)))
    wrist=np.repeat(points(-.34,-.25),20,axis=0)
    result=detect_cable_from_views([{'name':'top','pts':top,'center':np.median(top[:,:2],axis=0).tolist()},
        {'name':'wrist','pts':wrist,'center':np.median(wrist[:,:2],axis=0).tolist()}],lo,hi)
    assert result['detection_source']=='union'
    assert result['point_xyz_m'][0]==pytest.approx(-.30,abs=.006)
    assert result['point_count']>700
import pytest

from panda_cable_grasp.real_nero.perception_static import detect_cable, PerceptionError


def test_foreground_fallback_remains_default_and_can_be_disabled():
    image=np.full((80,100,3),(70,90,160),np.uint8)
    depth=np.full((80,100),1000.,np.float32)
    intr={'width':100,'height':80,'fx':400.,'fy':400.,'cx':50.,'cy':40.,'model':'none'}
    transform=np.eye(4); transform[:3,3]=[-.3,.2,-.98]
    args=(image,depth,intr,transform,[-1,-1,0],[1,1,.45])
    assert detect_cable(*args)['segmentation']=='foreground'
    with pytest.raises(PerceptionError): detect_cable(*args,allow_foreground_fallback=False)


def test_extract_green_points_uses_depth_workspace_and_opening():
    from panda_cable_grasp.real_nero.perception_static import extract_green_table_points
    image=np.zeros((80,100,3),np.uint8)
    cv2.rectangle(image,(25,35),(75,45),(0,255,0),-1)
    image[4,4]=[0,255,0]
    depth=np.full((80,100),1000.,np.float32)
    intr={'fx':400.,'fy':400.,'cx':50.,'cy':40.,'model':'none'}
    transform=np.eye(4); transform[:3,3]=[-.3,.2,-.98]
    args=(image,depth,intr,transform,[-1,-1,0],[1,1,.45])
    points,mask,center=extract_green_table_points(*args)
    assert len(points)>400 and mask[4,4]==0 and np.allclose(points[:,2],.006)
    assert center==pytest.approx([-.3,.2],abs=.004)
    with pytest.raises(PerceptionError,match='point count'): extract_green_table_points(*args,max_points=100)
    depth[:]=200.
    points,mask,center=extract_green_table_points(*args)
    assert len(points)==0 and center is None and not mask.any()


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
