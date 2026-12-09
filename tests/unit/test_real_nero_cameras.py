import dataclasses
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from panda_cable_grasp.real_nero import cameras
from panda_cable_grasp.real_nero.config import load_config


def fake_rs(serial,usb='3.2'):
    calls=[]
    device=SimpleNamespace(get_info=lambda key: serial if key=='serial' else usb)
    intr=SimpleNamespace(fx=392.504,fy=392.003,ppx=317.170,ppy=234.708,coeffs=[0]*5,model='none',width=640,height=480)
    profile=SimpleNamespace(get_device=lambda:SimpleNamespace(first_depth_sensor=lambda:SimpleNamespace(get_depth_scale=lambda:.0001)),
        get_stream=lambda stream:SimpleNamespace(as_video_stream_profile=lambda:SimpleNamespace(get_intrinsics=lambda:intr)))
    color=SimpleNamespace(get_data=lambda:np.zeros((480,640,3),np.uint8),get_timestamp=lambda:123.,get_frame_number=lambda:7)
    depth=SimpleNamespace(get_data=lambda:np.full((480,640),1234,np.uint16),get_timestamp=lambda:122.)
    frames=SimpleNamespace(get_color_frame=lambda:color,get_depth_frame=lambda:depth)
    class Pipeline:
        def start(self,cfg): calls.append(('start',)); return profile
        def wait_for_frames(self,timeout): return frames
        def stop(self): calls.append(('stop',))
    class Config:
        def enable_device(self,device_id): calls.append(('device',device_id))
        def enable_stream(self,*args): calls.append(('stream',*args))
    rs=SimpleNamespace(context=lambda:SimpleNamespace(query_devices=lambda:[device]),
        camera_info=SimpleNamespace(serial_number='serial',usb_type_descriptor='usb'),
        stream=SimpleNamespace(color='color',depth='depth'),format=SimpleNamespace(bgr8='bgr8',z16='z16'),
        pipeline=Pipeline,config=Config,align=lambda stream:SimpleNamespace(process=lambda frame:frame))
    return rs,calls


def test_d405_depth_scale_alignment_and_serial(monkeypatch):
    cfg=load_config(); rs,calls=fake_rs(cfg.wrist_serial); monkeypatch.setitem(sys.modules,'pyrealsense2',rs)
    camera=cameras.WristD405Camera(cfg); camera.start(); frame=camera.read(); camera.close()
    assert ('device',cfg.wrist_serial) in calls
    assert ('stream','color',640,480,'bgr8',cfg.wrist_fps) in calls
    assert ('stream','depth',640,480,'z16',cfg.wrist_fps) in calls
    assert frame.depth_mm[0,0]==pytest.approx(123.4) and frame.intrinsics['fx']==pytest.approx(392.504)
    assert frame.frame_seq==7 and frame.depth_device_ts_ms==122. and frame.usb_type=='3.2'
    assert calls[-1]==('stop',)


def test_wrist_factory_and_usb2_policy(monkeypatch):
    cfg=load_config(); assert isinstance(cameras.create_wrist_camera(cfg),cameras.WristD405Camera)
    rs,calls=fake_rs('RS-abc','2.1'); monkeypatch.setitem(sys.modules,'pyrealsense2',rs)
    nonnumeric=dataclasses.replace(cfg,wrist_serial='RS-abc')
    camera=cameras.create_wrist_camera(nonnumeric); assert isinstance(camera,cameras.WristD405Camera)
    with pytest.raises(RuntimeError,match='USB 2'): camera.start()
    camera=cameras.create_wrist_camera(nonnumeric,True); camera.start(); camera.close()
    assert ('stream','color',640,480,'bgr8',15) in calls
    old=dataclasses.replace(cfg,wrist_serial='ORBBEC-123')
    assert isinstance(cameras.create_wrist_camera(old),cameras.WristDaBaiCamera)
    def unavailable(): raise OSError('RealSense enumeration unavailable')
    monkeypatch.setattr(rs,'context',unavailable)
    assert isinstance(cameras.create_wrist_camera(old),cameras.WristDaBaiCamera)
