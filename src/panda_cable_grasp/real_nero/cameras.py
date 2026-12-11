from dataclasses import dataclass
import threading,time
import numpy as np

@dataclass(frozen=True)
class CameraFrame:
    bgr: np.ndarray
    depth_mm: np.ndarray
    host_mono_ns: int
    host_wall_ns: int
    device_ts_ms: float | None
    frame_seq: int
    intrinsics: dict
    usb_type: str
    degraded_mode: bool
    depth_device_ts_ms: float | None = None

def _lock_constant_fps(rs, device):
    opt = getattr(getattr(rs, 'option', None), 'auto_exposure_priority', None)
    if opt is None or not hasattr(device, 'query_sensors'):
        return
    for sensor in device.query_sensors():
        try:
            if sensor.supports(opt):
                sensor.set_option(opt, 0.0)
        except Exception:
            pass


class TopD436Camera:
    def __init__(self,cfg,allow_usb2_fallback=False): self.cfg=cfg; self.allow=allow_usb2_fallback; self.pipeline=None
    def start(self):
        import pyrealsense2 as rs
        self.rs=rs; dev=next((d for d in rs.context().query_devices() if d.get_info(rs.camera_info.serial_number)==self.cfg.top_serial),None)
        if dev is None: raise RuntimeError('D436 not found')
        self.usb=dev.get_info(rs.camera_info.usb_type_descriptor); self.degraded=self.usb.startswith('2')
        if self.degraded and not self.allow: raise RuntimeError('USB 2 fallback not allowed')
        fps=15 if self.degraded else self.cfg.top_fps
        p=rs.pipeline(); c=rs.config(); c.enable_device(self.cfg.top_serial); c.enable_stream(rs.stream.color,640,480,rs.format.bgr8,fps); c.enable_stream(rs.stream.depth,640,480,rs.format.z16,fps)
        profile=p.start(c); self.pipeline=p; self.align=rs.align(rs.stream.color); _lock_constant_fps(rs,profile.get_device()); self.scale=profile.get_device().first_depth_sensor().get_depth_scale()*1000
        for _ in range(10): p.wait_for_frames(1500)
        i=profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics(); self.intrinsics=dict(fx=i.fx,fy=i.fy,cx=i.ppx,cy=i.ppy,coeffs=list(i.coeffs),model=str(i.model),width=i.width,height=i.height)
    def read(self):
        fs=self.align.process(self.pipeline.wait_for_frames(1500)); mono=time.perf_counter_ns(); wall=time.time_ns(); c=fs.get_color_frame(); d=fs.get_depth_frame()
        if not c or not d: return None
        return CameraFrame(np.asanyarray(c.get_data()).copy(),np.asanyarray(d.get_data()).astype(np.float32)*self.scale,mono,wall,c.get_timestamp(),c.get_frame_number(),self.intrinsics,self.usb,self.degraded,d.get_timestamp())
    def close(self):
        if self.pipeline: self.pipeline.stop(); self.pipeline=None

class WristDaBaiCamera:
    def __init__(self,cfg): self.cfg=cfg; self.pipeline=None
    def start(self):
        import pyorbbecsdk as ob
        self.ob=ob; ctx=ob.Context(); devices=ctx.query_devices(); device=None
        for i in range(devices.get_count()):
            d=devices.get_device_by_index(i)
            if d.get_device_info().get_serial_number()==self.cfg.wrist_serial: device=d; break
        if device is None: raise RuntimeError('DC1 not found')
        self.ctx=ctx; self.usb=device.get_device_info().get_connection_type(); p=ob.Pipeline(device); c=ob.Config()
        color=p.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR).get_video_stream_profile(640,480,ob.OBFormat.MJPG,30)
        depth=p.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR).get_video_stream_profile(640,400,ob.OBFormat.Y11,30)
        i=color.get_intrinsic(); dist=color.get_distortion(); self.intrinsics=dict(fx=i.fx,fy=i.fy,cx=i.cx,cy=i.cy,coeffs=[dist.k1,dist.k2,dist.p1,dist.p2,dist.k3,dist.k4,dist.k5,dist.k6],model='orbbec_sdk',width=i.width,height=i.height)
        c.enable_stream(color); c.enable_stream(depth); p.start(c); self.pipeline=p; self.align=ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)
    def read(self):
        import cv2
        fs=self.pipeline.wait_for_frames(1500); mono=time.perf_counter_ns(); wall=time.time_ns()
        if not fs: return None
        c=fs.get_color_frame(); d=fs.get_depth_frame()
        if not c or not d: return None
        a=self.align.process(fs); ad=a.get_depth_frame() if a else None
        if not ad: return None
        image=cv2.imdecode(np.frombuffer(c.get_data(),dtype=np.uint8),cv2.IMREAD_COLOR)
        if image is None: return None
        depth=np.frombuffer(ad.get_data(),dtype=np.uint16).reshape(ad.get_height(),ad.get_width()).astype(np.float32)*ad.get_depth_scale()
        return CameraFrame(image,depth,mono,wall,c.get_timestamp() or None,c.get_index(),self.intrinsics,self.usb,False,d.get_timestamp())
    def close(self):
        if self.pipeline: self.pipeline.stop(); self.pipeline=None

class WristD405Camera(TopD436Camera):
    def start(self):
        import pyrealsense2 as rs
        self.rs=rs
        dev=next((d for d in rs.context().query_devices() if d.get_info(rs.camera_info.serial_number)==self.cfg.wrist_serial),None)
        if dev is None: raise RuntimeError('D405 not found')
        self.usb=dev.get_info(rs.camera_info.usb_type_descriptor); self.degraded=self.usb.startswith('2')
        if self.degraded and not self.allow: raise RuntimeError('USB 2 fallback not allowed')
        fps=15 if self.degraded else self.cfg.wrist_fps
        p=rs.pipeline(); c=rs.config(); c.enable_device(self.cfg.wrist_serial)
        c.enable_stream(rs.stream.color,640,480,rs.format.bgr8,fps)
        c.enable_stream(rs.stream.depth,640,480,rs.format.z16,fps)
        profile=p.start(c); self.pipeline=p; self.align=rs.align(rs.stream.color)
        _lock_constant_fps(rs,profile.get_device())
        for _ in range(10): p.wait_for_frames(1500)
        self.scale=profile.get_device().first_depth_sensor().get_depth_scale()*1000
        i=profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.intrinsics=dict(fx=i.fx,fy=i.fy,cx=i.ppx,cy=i.ppy,coeffs=list(i.coeffs),model=str(i.model),width=i.width,height=i.height)


def create_wrist_camera(cfg,allow_usb2_fallback=False):
    serial=str(cfg.wrist_serial)
    if serial.isdigit(): return WristD405Camera(cfg,allow_usb2_fallback)
    try:
        import pyrealsense2 as rs
        if any(d.get_info(rs.camera_info.serial_number)==serial for d in rs.context().query_devices()):
            return WristD405Camera(cfg,allow_usb2_fallback)
    except (ImportError,RuntimeError,OSError): pass
    return WristDaBaiCamera(cfg)

class DualCameraRig:
    def __init__(self,top,wrist):
        self.cameras={'top':top,'wrist':wrist}; self.lock=threading.Lock(); self.frames={}; self.counts={'top':0,'wrist':0}; self.first={}; self.last={}; self.errors={}; self.last_seq={}; self.seq_gaps={'top':0,'wrist':0}; self.seq_duplicates={'top':0,'wrist':0}; self.seq_resets={'top':0,'wrist':0}; self.stop_event=threading.Event(); self.threads=[]
    def start(self):
        try:
            for cam in self.cameras.values(): cam.start()
            for name,cam in self.cameras.items():
                t=threading.Thread(target=self._run,args=(name,cam),daemon=True); self.threads.append(t); t.start()
        except BaseException: self.close(); raise
    def _run(self,name,cam):
        try:
            while not self.stop_event.is_set():
                f=cam.read()
                if f is None: continue
                with self.lock:
                    previous=self.last_seq.get(name)
                    if previous is not None:
                        delta=f.frame_seq-previous
                        if delta>1: self.seq_gaps[name]+=delta-1
                        elif delta==0:
                            self.seq_duplicates[name]+=1
                            continue
                        elif delta<0: self.seq_resets[name]+=1
                    self.last_seq[name]=f.frame_seq
                    self.frames[name]=f; self.counts[name]+=1; self.first.setdefault(name,f.host_mono_ns); self.last[name]=f.host_mono_ns
        except Exception as e:
            with self.lock: self.errors[name]=repr(e)
    def get_synced_pair(self,max_skew_ms=100):
        with self.lock:
            a=self.frames.get('top'); b=self.frames.get('wrist')
            if not a or not b or abs(a.host_mono_ns-b.host_mono_ns)>max_skew_ms*1e6: return None
            return a,b
    def stats(self,timeout_s=1.0):
        now=time.perf_counter_ns()
        with self.lock:
            return {n:{'frames':self.counts[n],'seq_gaps':self.seq_gaps[n],'seq_duplicates':self.seq_duplicates[n],'seq_resets':self.seq_resets[n],'fps':(self.counts[n]-1)*1e9/(self.last[n]-self.first[n]) if self.counts[n]>1 and self.last[n]>self.first[n] else 0.,'timeout':n not in self.last or (now-self.last[n])/1e9>timeout_s,'error':self.errors.get(n)} for n in self.cameras}
    def close(self):
        self.stop_event.set()
        for t in self.threads: t.join(timeout=3)
        if any(t.is_alive() for t in self.threads): raise RuntimeError('camera thread did not stop; refusing concurrent pipeline shutdown')
        errors=[]
        for cam in self.cameras.values():
            try: cam.close()
            except Exception as e: errors.append(repr(e))
        if errors: raise RuntimeError('; '.join(errors))
